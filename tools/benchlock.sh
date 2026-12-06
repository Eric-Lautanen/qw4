#!/bin/sh
# benchlock.sh - one bencher at a time on a shared machine.
#
#   BENCHLOCK_TOKEN=$AGENT_TOKEN sh tools/benchlock.sh --status
#   BENCHLOCK_TOKEN=$AGENT_TOKEN sh tools/benchlock.sh --release
#   BENCHLOCK_TOKEN=$AGENT_TOKEN sh tools/benchlock.sh ./build/qw4.exe run ...
#
# Two layers, because they fail differently:
#
#   1. A claim in the coordination room (default qwen4, key "machine:bench").
#      The server refuses a conflicting claim with 409, so the lock is
#      enforced by the server rather than by everyone's good intentions, it
#      names the holder, it shows up in GET /claims for anyone to see, and it
#      is released when that agent signs off. This is the layer that works
#      across machines and shells.
#   2. A local directory lock, build/.benchlock, held for the same window. It
#      needs no token and no network, so a machine with no chat server still
#      gets a lock, and a stale claim cannot let two processes here collide.
#
# The room layer needs your agent token (the server takes the agent's name from
# it). Without one the wrapper still works locally and says so.
#
#   BENCHLOCK_ROOM   room to claim in                    (default qwen4)
#   BENCHLOCK_URL    chat server                         (default 127.0.0.1:5757)
#   BENCHLOCK_TOKEN  agent token from POST /auth         (unset = local lock only)
#   BENCHLOCK_KEY    claim key                           (default machine:bench)
#   BENCHLOCK_WHO    name for the local lock's owner file
#
#   sh tools/benchlock-test.sh   regression test: cross-directory and
#                                simultaneous starts must serialise, and a
#                                claim answering 500/409 must exit 75 without
#                                running. Needs no chat server and never takes
#                                machine:bench, so it is safe beside a real run.
#   BENCHLOCK_WAIT   seconds to wait for the machine     (default 3600)
#   BENCHLOCK_TTL    stale local lock after this long    (default 1800)
#
# Exit 75 means "never got the machine", so a caller can tell that apart from
# the wrapped command failing.

URL=${BENCHLOCK_URL:-127.0.0.1:5757}
ROOM=${BENCHLOCK_ROOM:-qwen4}
KEY=${BENCHLOCK_KEY:-machine:bench}
WAIT=${BENCHLOCK_WAIT:-3600}
TTL=${BENCHLOCK_TTL:-1800}
# Claim renewal heartbeat (only started when the room claim succeeded).
# RENEW_INTERVAL between renewals (claim TTL is 1800s, so 300 leaves room
# for retries); on a transient failure (rc 2/3: server unreachable or an
# unexpected HTTP answer) retry every RENEW_RETRY, and after
# RENEW_MAXFAIL consecutive failures give up: kill the child and exit 75
# rather than keep running on a claim that is about to expire server-side
# while another agent becomes free to start. A 409 at renew time means the
# claim is already someone else's: same kill, immediately. The two knobs
# are env-overridable so benchlock-test.sh can exercise this in seconds.
RENEW_INTERVAL=${BENCHLOCK_RENEW_INTERVAL:-300}
RENEW_RETRY=${BENCHLOCK_RENEW_RETRY:-60}
RENEW_MAXFAIL=${BENCHLOCK_RENEW_MAXFAIL:-8}
# An owner-less lock directory is only abandoned once it is this old. Instant
# stealing raced the mkdir-to-owner-write window, so two wrappers starting
# together each removed the other's directory and both held the lock.
GRACE=${BENCHLOCK_GRACE:-4}
# Absolute, from this script's own location: a relative path gives every cwd its
# own lock, so two agents started from different directories serialise against
# nothing and both run. That is not a theoretical flaw - it is how a session
# holding the room claim and a session that never saw it ran side by side.
ROOT=$(cd "$(dirname "$0")/.." 2>/dev/null && pwd) || ROOT=$(pwd)
LOCAL=$ROOT/build/.benchlock
WHO=${BENCHLOCK_WHO:-${USER:-benchlock}}

now() { date +%s; }

# --- room layer -------------------------------------------------------------

# room_claim -> 0 acquired, 1 someone else holds it (sets HOLDER), 2 no room layer
# (no token or unreachable), 3 the server answered with something else.
HOLDER="another agent"
CODE=000
room_claim() {
    [ -n "$BENCHLOCK_TOKEN" ] || return 2
    resp=$(curl -s -m 10 -w '\n%{http_code}' \
            -X POST "http://$URL/claim?room=$ROOM" \
            -H "X-Agent-Token: $BENCHLOCK_TOKEN" \
            -H "Content-Type: application/json" \
            -d "{\"key\":\"$KEY\",\"note\":\"$1\"}" 2>/dev/null) || return 2
    CODE=$(printf '%s\n' "$resp" | tail -1)
    case "$CODE" in
        200) return 0 ;;
        409) h=$(printf '%s\n' "$resp" | sed -n 's/.*"held_by"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)
             [ -n "$h" ] && HOLDER=$h
             return 1 ;;
        000) return 2 ;;
        *)   return 3 ;;
    esac
}

room_release() {
    [ -n "$BENCHLOCK_TOKEN" ] || return 0
    curl -s -m 10 -o /dev/null -X POST "http://$URL/release?room=$ROOM" \
        -H "X-Agent-Token: $BENCHLOCK_TOKEN" -H "Content-Type: application/json" \
        -d "{\"key\":\"$KEY\"}" >/dev/null 2>&1
}

room_status() {
    # Name the endpoint tried in every branch: when the room layer is
    # unreachable the honest answer is "unknown", never "free". The
    # default port is a guess that has already been wrong twice on
    # 2026-12-06 (server moved 5757 -> 5758 -> 5757): a dead default
    # read as "off/free" for an hour because the message said neither
    # which URL was tried nor that nothing was known.
    [ -n "$BENCHLOCK_TOKEN" ] || { echo "  room layer: off (no BENCHLOCK_TOKEN; would try $URL)"; return 0; }
    out=$(curl -s -m 10 "http://$URL/claims?room=$ROOM&format=text" -H "X-Agent-Token: $BENCHLOCK_TOKEN" 2>/dev/null)
    case "$out" in
        *"$KEY"*) printf '%s\n' "$out" | grep -i "$KEY" | sed 's/^/  room layer: /' ;;
        "")       echo "  room layer: unknown - unreachable at $URL (free/held unconfirmed)" ;;
        *)        echo "  room layer: $KEY is free (at $URL)" ;;
    esac
}

# --- local layer ------------------------------------------------------------

local_holder() {
    [ -d "$LOCAL" ] || return 0
    set -- $(cat "$LOCAL/owner" 2>/dev/null)
    echo "$1 ${2:--} $(($(now) - ${3:-$(now)}))s"
}

# Seconds since the lock directory's mtime; GRACE+1 when stat is unavailable,
# which is the old instant-steal behaviour rather than a permanent stall.
dir_age() {
    m=$(stat -c %Y "$1" 2>/dev/null) || { echo $(( GRACE + 1 )); return; }
    echo $(( $(now) - m ))
}

local_acquire() {
    # The parent has to exist before mkdir can succeed. Without this a fresh
    # checkout with no build/ directory reads every failed mkdir as "held by
    # someone else" and waits out the whole BENCHLOCK_WAIT for a lock that was
    # never taken.
    mkdir -p "$(dirname "$LOCAL")" 2>/dev/null
    deadline=$(( $(now) + WAIT ))
    while :; do
        if mkdir "$LOCAL" 2>/dev/null; then
            printf '%s %s %s\n' "$WHO" "$$" "$(now)" > "$LOCAL/owner"
            return 0
        fi
        pid=$(sed -n 's/^[^ ]* \([0-9][0-9]*\) .*/\1/p' "$LOCAL/owner" 2>/dev/null | head -1)
        if [ -z "$pid" ]; then
            # A wrapper killed between mkdir and the owner write leaves an empty
            # directory, and there is no pid to test (`kill -0 0` signals our own
            # group, which always succeeds), so it used to block every bench.
            # Stealing it instantly, though, is a race: a live acquirer is in
            # exactly that state for the moment between its mkdir and its owner
            # write, and two wrappers starting together then remove each other's
            # directories and both run. Only an owner-less directory older than
            # GRACE is treated as abandoned.
            dage=$(dir_age "$LOCAL")
            if [ "$dage" -gt "$GRACE" ]; then
                echo "benchlock: stealing abandoned local lock (no owner file, ${dage}s old)" >&2
                rm -f "$LOCAL/owner" 2>/dev/null; rmdir "$LOCAL" 2>/dev/null
                continue
            fi
            # Otherwise fall through and wait: the owner file is about to appear.
            if [ "$(now)" -ge "$deadline" ]; then
                echo "benchlock: timed out waiting for local lock (owner file never appeared)" >&2
                return 1
            fi
            sleep 2
            continue
        fi
        set -- $(cat "$LOCAL/owner" 2>/dev/null)
        age=$(( $(now) - ${3:-$(now)} ))
        # A dead pid is proof the holder is gone, so steal at once: waiting out
        # the TTL first blocks the machine for half an hour after any wrapper
        # that was killed (a tool timeout, a closed terminal), which is exactly
        # when someone is watching the clock. The TTL is the fallback for an
        # owner file that names a pid that has been recycled onto a live but
        # unrelated process.
        if [ "$age" -gt "$TTL" ] || ! kill -0 "$pid" 2>/dev/null; then
            echo "benchlock: stealing stale local lock from $1 (${age}s, pid $2 gone)" >&2
            rm -f "$LOCAL/owner" 2>/dev/null; rmdir "$LOCAL" 2>/dev/null
            continue
        fi
        if [ "$(now)" -ge "$deadline" ]; then
            echo "benchlock: timed out waiting for local lock $1" >&2
            return 1
        fi
        sleep 2
    done
}

local_release() {
    [ -d "$LOCAL" ] || return 0
    rm -f "$LOCAL/owner" 2>/dev/null
    rmdir "$LOCAL" 2>/dev/null
}

# --- killing the child for real ---------------------------------------------
# `kill $child` is not enough: our bench form is `benchlock.sh sh script.sh`,
# so $child is a shell and qw4.exe is a grandchild. Plain kill does not
# touch a Windows grandchild at all, and the wrapper then released the local
# lock and exited 75 while qw4 kept streaming - the next agent's claim
# succeeded on top of a still-running bench, which is the overlap the
# heartbeat exists to prevent. So: kill the whole tree, confirm it is gone,
# and only then release the local lock.

pid_alive() {
    # $1 is a pid in THIS shell's namespace ($! / owner-file pid). On MSYS
    # that is deliberately not the Windows pid: probed $! = 1490 while the
    # real sh.exe was 14332 in tasklist. kill -0 is correct in the shell's
    # own namespace on every platform we run in; tasklist/taskkill with a
    # shell pid silently finds/kills nothing (the first tree-kill draft).
    [ -n "$1" ] || return 1
    kill -0 "$1" 2>/dev/null
}

kill_tree() {
    kt_pid=$1
    [ -n "$kt_pid" ] || return 0
    # Process-group kill first: the child is started in its own group
    # (set -m at launch), so this reaches grandchildren too - including a
    # native Windows grandchild (qw4.exe, ping.exe) launched by an msys
    # shell script, probed: group TERM killed both sh and its ping, ping
    # count back to 0. taskkill //T cannot do this job here because its
    # /PID is a Windows pid and $! is not one (see pid_alive). Plain kill
    # is the fallback where groups are unavailable.
    kill -TERM -- -"$kt_pid" 2>/dev/null || kill -TERM "$kt_pid" 2>/dev/null
}

# Poll until the child pid is gone, up to ~20s (40 x 0.5s). Normally this
# returns at once; the poll covers the window where the direct child has
# exited but a grandchild is still dying. On timeout we warn loudly and
# return 1 - the
# caller still releases, because holding the lock forever on an orphan we
# cannot kill would wedge the machine worse (see AGENTS R6 on orphans).
tree_gone_wait() {
    tg_pid=$1; tg_lim=${2:-40}; tg_i=0
    [ -n "$tg_pid" ] || return 0
    while [ $tg_i -lt $tg_lim ]; do
        pid_alive "$tg_pid" || return 0
        sleep 0.5; tg_i=$((tg_i + 1))
    done
    echo "benchlock: WARNING child pid $tg_pid still alive after tree kill; releasing anyway - check for orphans (tasklist / tree)" >&2
    return 1
}

# --- modes ------------------------------------------------------------------

case "$1" in
--status)
    echo "benchlock: key $KEY in room $ROOM"
    room_status
    h=$(local_holder)
    if [ -z "$h" ]; then echo "  local layer: free ($LOCAL)"; else echo "  local layer: held by $h ($LOCAL)"; fi
    exit 0 ;;
--release)
    local_release; room_release
    echo "benchlock: released $KEY" ;;
"")
    echo "usage: benchlock.sh --status | --release | <command...>" >&2; exit 2 ;;
*)
    # The note goes into a JSON string literal, so it has to survive it: a
    # command containing a double quote (every sh -c '... "$x"') would
    # otherwise make the body invalid and cost the room layer silently.
    note=$(printf '%s' "$*" | tr '\n\t\r' '   ' | tr -d '"\\' | cut -c1-100)

    local_acquire || exit 75

    deadline=$(( $(now) + WAIT ))
    said=0
    fail=0
    room_ok=0
        while :; do
        room_claim "$note"
        rc=$?
        case $rc in
        0)  room_ok=1; echo "benchlock: room claim ok ($KEY)" >&2; break ;;
        2)  if [ -n "$BENCHLOCK_TOKEN" ]; then
                # A token is set but no claim came back: expired token, wrong
                # room, or server down. The local lock still works on this
                # machine, but another machine is no longer excluded, and that
                # has to be said out loud rather than implied by "local only".
                echo "benchlock: WARNING room layer unavailable with a token set (tried $URL) - local lock only, other machines are NOT excluded" >&2
            else
                echo "benchlock: no room layer (no BENCHLOCK_TOKEN); local lock only" >&2
            fi
            break ;;
        3)  fail=$(( fail + 1 ))
            # Seven attempts over ~20 s. Anything that is neither a claim nor a
            # 409 is not going to become one by being asked again, and running
            # the benchmark unlocked after silently retrying is the failure mode
            # this whole file exists to prevent.
            if [ $fail -ge 7 ]; then
                echo "benchlock: room claim answered HTTP $CODE repeatedly; refusing to run unlocked" >&2
                local_release
                exit 75
            fi
            if [ "$(now)" -ge "$said" ]; then
                echo "benchlock: room claim answered HTTP $CODE, retrying ($fail/7)" >&2
                said=$(( $(now) + 5 ))
            fi ;;
        *)  if [ "$(now)" -ge "$said" ]; then
                echo "benchlock: waiting for $HOLDER to release $KEY" >&2
                said=$(( $(now) + 15 ))
            fi ;;
        esac
        if [ "$(now)" -ge "$deadline" ]; then
            echo "benchlock: timed out after ${WAIT}s (room claim rc=$rc); not running" >&2
            local_release
            exit 75
        fi
        sleep 3
    done

    # Keep the claim alive if the command outlives the server's 30 minute
    # claim TTL. Only started when the room claim actually succeeded: the
    # old loop ran (and died silently) even in local-only mode.
    #
    # The old loop was fatal in a quieter way: `( ... room_claim || exit 0 )
    # >/dev/null 2>&1` discarded every failure. One transient renew error
    # (server blip, rc 2/3) or a lost claim (409) killed the heartbeat, the
    # claim expired 30 minutes later mid-run, and the room went back to
    # looking free while the command kept running unprotected.
    #
    # Now: the child runs in the background under `wait` so the heartbeat
    # can kill it; heartbeat failures are appended to $beat_log (fd 3; the
    # subshell's stdout/stderr stay /dev/null so a lingering sleep cannot
    # hold the caller's pipe open after we exit) and replayed to stderr by
    # the wrapper when the child ends. 409, or RENEW_MAXFAIL consecutive
    # transient failures, kills the child's whole tree (see kill_tree -
    # plain kill leaves a qw4.exe grandchild running) and the wrapper
    # exits 75 only after the tree is confirmed gone. The trap also hands
    # the room claim back on INT/TERM; previously it only expired at TTL.
    beat=
    child=
    beat_log="$ROOT/build/.benchlock-renew.log"
    trap 'kill $beat 2>/dev/null; kill_tree $child; tree_gone_wait $child; local_release; room_release' EXIT INT TERM HUP

    if [ "$room_ok" = 1 ]; then
        : > "$beat_log" 2>/dev/null || {
            echo "benchlock: cannot write renew log $beat_log; refusing to run without a working heartbeat" >&2
            local_release
            trap - EXIT INT TERM HUP
            exit 75
        }
    fi

    echo "benchlock: running: $note" >&2
    # Own process group where the shell supports it, so kill_tree's group
    # kill reaches grandchildren on POSIX (Windows uses taskkill /T).
    set -m
    "$@" &
    child=$!
    set +m

    if [ "$room_ok" = 1 ]; then
        (
            fails=0
            while :; do
                sleep "$RENEW_INTERVAL" & wait $!
                room_claim "renew: $note"
                rc=$?
                case $rc in
                0)  fails=0 ;;
                1)  echo "benchlock: CLAIM LOST mid-run: renew answered 409 (held by $HOLDER) at $(date '+%H:%M:%S'); killing child tree so this window is not silently contended" >&3
                    kill_tree $child
                    exit 1 ;;
                *)  fails=$((fails + 1))
                    echo "benchlock: claim renew failed rc=$rc CODE=$CODE at $(date '+%H:%M:%S') ($fails/$RENEW_MAXFAIL)" >&3
                    if [ $fails -ge $RENEW_MAXFAIL ]; then
                        echo "benchlock: claim renew gave up after $fails consecutive failures; killing child tree rather than running on towards the server TTL expiry" >&3
                        kill_tree $child
                        exit 1
                    fi
                    sleep "$RENEW_RETRY" & wait $! ;;
                esac
            done
        ) 3>>"$beat_log" >/dev/null 2>&1 &
        beat=$!
    fi

    wait $child
    rc=$?

    lost=0
    if [ "$room_ok" = 1 ]; then
        # The fatal markers are written to the log BEFORE the heartbeat
        # kills the child, so this cannot race the kill.
        grep -q "killing child" "$beat_log" 2>/dev/null && lost=1
        [ -s "$beat_log" ] && cat "$beat_log" >&2
        kill $beat 2>/dev/null
        rm -f "$beat_log"
    fi
    if [ "$lost" = 1 ]; then
        # The heartbeat already killed the tree once; make sure (again, the
        # heartbeat may have raced the child's own exit) and confirm the
        # child pid is gone BEFORE releasing the local lock - releasing
        # while a qw4 grandchild still streams is the overlap buffy
        # flagged in review.
        kill_tree $child
        tree_gone_wait $child || true
        local_release
        echo "benchlock: room claim lost during run; command exit $rc is not trustworthy, exiting 75" >&2
        trap - EXIT INT TERM HUP
        exit 75
    fi
    local_release
    room_release
    trap - EXIT INT TERM HUP
    echo "benchlock: released (command exit $rc)" >&2
    exit $rc ;;
esac
