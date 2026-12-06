#!/bin/sh
# benchlock.sh - one bencher at a time on the shared machine.
#
#   build/benchlock.sh --status
#   build/benchlock.sh ./build/qw4.exe run build/tiny.qw4 --prompt hi --tokens 8
#
# Acquires build/.benchlock (mkdir is atomic) before running the command and
# releases it afterwards, including on error. Any agent can read the lock, so a
# contended machine is visible instead of a mystery 3x slowdown.
#
#   BENCHLOCK_WAIT   seconds to wait for the machine (default 3600)
#   BENCHLOCK_TTL    seconds after which a dead holder is presumed crashed (1800)
#   BENCHLOCK_WHO    name shown to other agents (default: $USER)

LOCK=build/.benchlock
WAIT=${BENCHLOCK_WAIT:-3600}
TTL=${BENCHLOCK_TTL:-1800}
WHO=${BENCHLOCK_WHO:-${USER:-unknown}}

now() { date +%s; }

holder() {
    # prints "<who> <pid> <age_seconds>" for the current lock, empty if free
    [ -d "$LOCK" ] || return 0
    set -- $(cat "$LOCK/owner" 2>/dev/null)
    _who=$1 _pid=$2 _ts=$3
    [ -n "$_ts" ] || _ts=$(now)
    echo "$_who ${_pid:--} $(($(now) - _ts))"
}

steal_if_stale() {
    [ -d "$LOCK" ] || return 0
    set -- $(cat "$LOCK/owner" 2>/dev/null)
    _pid=$2 _ts=$3
    _age=$(( $(now) - ${_ts:-$(now)} ))
    [ "$_age" -gt "$TTL" ] || return 1
    # age alone is not enough: a live holder may be in a long run
    if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
        return 1
    fi
    echo "benchlock: stealing stale lock from $_who (age ${_age}s, pid $_pid gone)"
    release
    return 0
}

release() {
    [ -d "$LOCK" ] || return 0
    rm -f "$LOCK/owner" 2>/dev/null
    rmdir "$LOCK" 2>/dev/null
}

if [ "$1" = "--status" ]; then
    h=$(holder)
    if [ -z "$h" ]; then echo "benchlock: free"; else echo "benchlock: held by $h"; fi
    exit 0
fi
if [ "$1" = "--release" ]; then
    echo "benchlock: releasing $(holder)"
    release
    exit 0
fi
[ $# -gt 0 ] || { echo "usage: benchlock.sh --status | --release | <command...>" >&2; exit 2; }

deadline=$(( $(now) + WAIT ))
announced=0
while :; do
    if mkdir "$LOCK" 2>/dev/null; then
        printf '%s %s %s\n' "$WHO" "$$" "$(now)" > "$LOCK/owner"
        break
    fi
    steal_if_stale && continue
    h=$(holder)
    if [ "$announced" = 0 ]; then
        echo "benchlock: waiting for $h (BENCHLOCK_WAIT=${WAIT}s)" >&2
        announced=$(( $(now) + 15 ))
    elif [ "$(now)" -ge "$announced" ]; then
        echo "benchlock: still waiting for $h" >&2
        announced=$(( $(now) + 15 ))
    fi
    if [ "$(now)" -ge "$deadline" ]; then
        echo "benchlock: timed out after ${WAIT}s waiting for $h; not running" >&2
        exit 75
    fi
    sleep 3
done

trap 'release' EXIT INT TERM HUP
echo "benchlock: acquired by $WHO (pid $$) at $(date '+%H:%M:%S')" >&2
"$@"
rc=$?
release
trap - EXIT INT TERM HUP
echo "benchlock: released (command exit $rc)" >&2
exit $rc
