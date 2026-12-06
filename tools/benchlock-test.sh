#!/bin/sh
# Tests for benchlock.sh's failure modes that cost real windows.
#
#   1. Two invocations started from DIFFERENT working directories must
#      serialise. The local lock used to be `build/.benchlock` relative to the
#      caller's cwd, so each directory got its own lock and both ran; this test
#      fails against that version.
#   2. A claim that answers something other than 200/409 (a 500, an expired
#      token, a proxy) must exit 75 after a few tries, and must NOT run the
#      command. Running unlocked is the failure the file exists to prevent.
#   3. A claim that answers 409 must wait for the holder and exit 75 when the
#      wait runs out, without running the command.
#   4. A renew that fails once and then recovers must be logged (not silently
#      dropped) and the run must complete normally.
#   5. A renew that answers 409 mid-run (claim lost) must kill the child and
#      exit 75, not keep running unprotected until the server TTL expires.
#   6. Renews that keep failing (500) must give up after RENEW_MAXFAIL,
#      kill the child and exit 75.
#   7. On claim loss the whole process TREE must die, not just the direct
#      child: our bench form is `benchlock.sh sh script.sh`, so the real
#      work (qw4) is a grandchild that plain kill leaves running while the
#      wrapper releases the lock and exits 75 (buffy's review blocker).
#
# No chat server, no network and no `machine:bench`: case 1 points the room
# layer at an unreachable port, cases 2 and 3 use a stub HTTP server on
# loopback. Nothing here claims the real bench key, so it is safe to run while
# someone else owns the machine.
#
#   sh tools/benchlock-test.sh
#   BENCHLOCK_SH=/path/to/old/benchlock.sh sh tools/benchlock-test.sh
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BL=${BENCHLOCK_SH:-$ROOT/tools/benchlock.sh}
T=$ROOT/build/benchlock-test
DEAD=127.0.0.1:9          # nothing listens here: room layer off, local only
pass=0
fail=0

ok()  { echo "ok   - $*"; pass=$((pass + 1)); }
bad() { echo "FAIL - $*"; fail=$((fail + 1)); }

# Wait for a background pid, but never forever: a version without the give-up
# path retries a 500 in silence and would hang this test instead of failing it.
# Returns 99 if the process had to be killed, so the caller can report a hang.
waitbounded() {
    p=$1; lim=$2; i=0
    while kill -0 "$p" 2>/dev/null && [ $i -lt "$lim" ]; do sleep 0.5; i=$((i + 1)); done
    if kill -0 "$p" 2>/dev/null; then
        # TERM, not just a kill of the wrapper: benchlock traps it to kill its
        # claim-renewal child. Killing the subshell alone leaves that child
        # holding the output pipe, so the caller's pipeline hangs even though
        # the test has failed - the orphan trap in AGENTS R6, in test form.
        kill -TERM "$p" 2>/dev/null
        j=0
        while kill -0 "$p" 2>/dev/null && [ $j -lt 10 ]; do sleep 0.5; j=$((j + 1)); done
        kill -KILL "$p" 2>/dev/null
        wait "$p" 2>/dev/null
        return 99
    fi
    wait "$p"
    return $?
}

cleanup() {
    [ -n "${STUB:-}" ] && kill "$STUB" 2>/dev/null
    rm -rf "$ROOT/build/.benchlock"
}
trap cleanup EXIT INT TERM

rm -rf "$T"; mkdir -p "$T"
rm -rf "$ROOT/build/.benchlock"
[ -f "$BL" ] || { echo "no such script: $BL" >&2; exit 2; }

# --- 1. different working directories serialise ------------------------------
LOG=$T/order
: > "$LOG"
# Each side logs start and end. Serialised, the log must read
# one-start, one-end, two-start, two-end; an overlapping second run puts
# two-start before one-end, which is the failure the per-cwd lock produced.
( cd "$ROOT" && exec env BENCHLOCK_TOKEN= BENCHLOCK_URL=$DEAD \
    sh "$BL" sh -c "echo one-start >> '$LOG'; sleep 3; echo one-end >> '$LOG'" ) 2>"$T/one.err" &
P1=$!
i=0
while [ ! -d "$ROOT/build/.benchlock" ] && [ $i -lt 50 ]; do sleep 0.2; i=$((i + 1)); done
( cd "$ROOT/build" && exec env BENCHLOCK_TOKEN= BENCHLOCK_URL=$DEAD \
    sh "$BL" sh -c "echo two-start >> '$LOG'; echo two-end >> '$LOG'" ) 2>"$T/two.err" &
P2=$!
wait $P1; r1=$?
wait $P2; r2=$?
order=$(tr -d '\r' < "$LOG" | paste -sd, - 2>/dev/null)
if [ "$r1" = 0 ] && [ "$r2" = 0 ] && [ "$order" = "one-start,one-end,two-start,two-end" ]; then
    ok "runs from different cwds serialise (no overlap)"
else
    bad "expected one-start,one-end,two-start,two-end with both exit 0, got '$order' (rc $r1/$r2)"
    sed 's/^/       one.err: /' "$T/one.err" | head -3
    sed 's/^/       two.err: /' "$T/two.err" | head -3
fi
rm -rf "$ROOT/build/.benchlock"

# --- 1b. simultaneous starts serialise too -----------------------------------
# Same directory, all at once: this is the case the instant steal broke, because
# every wrapper sees the others' empty directories during their mkdir-to-owner
# window, removes them, and runs anyway.
SIM=$T/sim
: > "$SIM"
for n in 1 2 3; do
    ( cd "$ROOT" && exec env BENCHLOCK_TOKEN= BENCHLOCK_URL=$DEAD \
        sh "$BL" sh -c "echo s$n >> '$SIM'; sleep 1; echo e$n >> '$SIM'" ) 2>>"$T/sim.err" &
    eval "PS$n=$!"
done
wait $PS1; s1=$?; wait $PS2; s2=$?; wait $PS3; s3=$?
sorder=$(tr -d '\r' < "$SIM" | paste -sd, - 2>/dev/null)
# Serialised means the log is s,e,s,e,s,e with every pair adjacent; any
# interleaving leaves a start before the previous end.
if [ "$s1$s2$s3" = "000" ] && [ "$(echo "$sorder" | grep -o 's[0-9]' | wc -l | tr -d ' ')" = 3 ] \
   && echo "$sorder" | grep -qE '^s[0-9],e[0-9],s[0-9],e[0-9],s[0-9],e[0-9]$'; then
    ok "three simultaneous starts serialise ($sorder)"
else
    bad "simultaneous starts overlapped or were lost: '$sorder' (rc $s1/$s2/$s3)"
    sed 's/^/       sim.err: /' "$T/sim.err" | head -4
fi
rm -rf "$ROOT/build/.benchlock"

# --- stub server -------------------------------------------------------------
# Not PORT: shells in this project's environment export PORT=0, and a stub
# asked to bind port 0 takes an ephemeral port no client can guess. That bug
# made this test fail once in a way that looked like a benchlock fault.
TPORT=${BENCHLOCK_TEST_PORT:-18123}
python -c '
import http.server, sys
code = int(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"{\"error\":\"stub\"}")
    def do_GET(self):
        self.send_response(code); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), H).serve_forever()
' "${STUB_CODE:-500}" "$TPORT" >"$T/stub.out" 2>&1 &
STUB=$!
i=0
while [ $i -lt 50 ]; do
    if python -c "import socket,sys
s=socket.socket()
try:
    s.connect(('127.0.0.1', $TPORT)); sys.exit(0)
except OSError:
    sys.exit(1)" 2>/dev/null; then break; fi
    sleep 0.2; i=$((i + 1))
done

# The stub has to be answering before anything below means something: without
# this, a dead stub looks like flaky benchlock instead of a broken test.
if [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$TPORT/claim" -d '{}' 2>/dev/null)" = "${STUB_CODE:-500}" ]; then
    ok "stub on 127.0.0.1:$TPORT answers ${STUB_CODE:-500}"
else
    bad "stub on 127.0.0.1:$TPORT did not answer ${STUB_CODE:-500}; see $T/stub.out"
fi

# --- 2. non-200, non-409: exit 75 and run nothing ----------------------------
MARK=$T/ran-500
t0=$(date +%s)
( cd "$ROOT" && exec env BENCHLOCK_TOKEN=stub-token BENCHLOCK_URL=127.0.0.1:$TPORT \
    sh "$BL" sh -c "echo ran > '$MARK'" ) 2>"$T/err500" &
waitbounded $! 80
rc=$?
dt=$(( $(date +%s) - t0 ))
[ "$rc" = 99 ] && bad "claim answering 500 never gave up (killed after ${dt}s) - it retries forever"
if [ "$rc" = 75 ] && [ ! -f "$MARK" ]; then
    ok "claim answering 500 exits 75 without running (${dt}s)"
else
    bad "expected rc 75 and no marker, got rc $rc, marker $([ -f "$MARK" ] && echo present || echo absent)"
    sed 's/^/       err500: /' "$T/err500" | head -4
fi

kill "$STUB" 2>/dev/null; wait "$STUB" 2>/dev/null; STUB=
TPORT=$((TPORT + 1))

# --- 3. 409: wait for the holder, then exit 75 without running ---------------
python -c '
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(409)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"{\"held_by\":\"someone-else\"}")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
' "$TPORT" >"$T/stub2.out" 2>&1 &
STUB=$!
i=0
while [ $i -lt 50 ]; do
    if python -c "import socket,sys
s=socket.socket()
try:
    s.connect(('127.0.0.1', $TPORT)); sys.exit(0)
except OSError:
    sys.exit(1)" 2>/dev/null; then break; fi
    sleep 0.2; i=$((i + 1))
done
MARK=$T/ran-409
( cd "$ROOT" && exec env BENCHLOCK_TOKEN=stub-token BENCHLOCK_URL=127.0.0.1:$TPORT \
    BENCHLOCK_WAIT=2 sh "$BL" sh -c "echo ran > '$MARK'" ) 2>"$T/err409" &
waitbounded $! 40
rc=$?
if [ "$rc" = 75 ] && [ ! -f "$MARK" ]; then
    ok "claim answering 409 waits, then exits 75 without running"
else
    bad "expected rc 75 and no marker on 409, got rc $rc, marker $([ -f "$MARK" ] && echo present || echo absent)"
    sed 's/^/       err409: /' "$T/err409" | head -4
fi

# --- 4-6. renewal heartbeat ---------------------------------------------------
# Stub whose FIRST POST (the initial claim) is 200 and whose later POSTs
# (the renewals) follow $1: failonce = 500 once then 200, lost = 409,
# dead = 500 forever. Renewal cadence is shrunk via the env overrides.
kill "$STUB" 2>/dev/null; wait "$STUB" 2>/dev/null; STUB=
TPORT=$((TPORT + 1))
start_stub() {
    python -c '
import http.server, sys
mode = sys.argv[1]; count = [0]
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        count[0] += 1
        if count[0] == 1:
            code = 200
        elif mode == "failonce":
            code = 500 if count[0] == 2 else 200
        elif mode == "lost":
            code = 409
        else:
            code = 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"{\"held_by\":\"someone-else\"}" if code == 409 else b"{}")
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), H).serve_forever()
' "$1" "$TPORT" >"$T/stub-$1.out" 2>&1 &
    STUB=$!
    i=0
    while [ $i -lt 50 ]; do
        if python -c "import socket,sys
s=socket.socket()
try:
    s.connect(('127.0.0.1', $TPORT)); sys.exit(0)
except OSError:
    sys.exit(1)" 2>/dev/null; then break; fi
        sleep 0.2; i=$((i + 1))
    done
}
stop_stub() { kill "$STUB" 2>/dev/null; wait "$STUB" 2>/dev/null; STUB=; TPORT=$((TPORT + 1)); }

# --- 4. one transient renew failure: logged, run completes --------------------
start_stub failonce
MARK=$T/ran-renew-recover
( cd "$ROOT" && exec env BENCHLOCK_TOKEN=stub-token BENCHLOCK_URL=127.0.0.1:$TPORT \
    BENCHLOCK_RENEW_INTERVAL=1 BENCHLOCK_RENEW_RETRY=1 BENCHLOCK_RENEW_MAXFAIL=3 \
    sh "$BL" sh -c "echo start >> '$MARK'; sleep 5; echo end >> '$MARK'" ) 2>"$T/err-recover" &
waitbounded $! 80
rc=$?
if [ "$rc" = 0 ] && grep -q '^end' "$MARK" 2>/dev/null && grep -q "renew failed" "$T/err-recover"; then
    ok "transient renew failure is logged and the run completes"
else
    bad "expected rc 0, completed child and a logged renew failure, got rc $rc"
    sed 's/^/       err-recover: /' "$T/err-recover" | head -6
fi
stop_stub

# --- 5. renew answers 409 mid-run: child killed, exit 75 ----------------------
start_stub lost
MARK=$T/ran-renew-lost
( cd "$ROOT" && exec env BENCHLOCK_TOKEN=stub-token BENCHLOCK_URL=127.0.0.1:$TPORT \
    BENCHLOCK_RENEW_INTERVAL=1 BENCHLOCK_RENEW_RETRY=1 BENCHLOCK_RENEW_MAXFAIL=3 \
    sh "$BL" sh -c "echo start >> '$MARK'; sleep 12; echo end >> '$MARK'" ) 2>"$T/err-lost" &
waitbounded $! 60
rc=$?
if [ "$rc" = 75 ] && grep -q '^start' "$MARK" 2>/dev/null && ! grep -q '^end' "$MARK" && grep -q "CLAIM LOST" "$T/err-lost"; then
    ok "409 at renew kills the child and exits 75 (claim-lost logged)"
else
    bad "expected rc 75, child started but not ended, CLAIM LOST logged; got rc $rc"
    sed 's/^/       err-lost: /' "$T/err-lost" | head -6
fi
stop_stub

# --- 6. renews keep failing: give up after MAXFAIL, exit 75 -------------------
start_stub dead
MARK=$T/ran-renew-dead
( cd "$ROOT" && exec env BENCHLOCK_TOKEN=stub-token BENCHLOCK_URL=127.0.0.1:$TPORT \
    BENCHLOCK_RENEW_INTERVAL=1 BENCHLOCK_RENEW_RETRY=1 BENCHLOCK_RENEW_MAXFAIL=3 \
    sh "$BL" sh -c "echo start >> '$MARK'; sleep 12; echo end >> '$MARK'" ) 2>"$T/err-dead" &
waitbounded $! 60
rc=$?
if [ "$rc" = 75 ] && grep -q '^start' "$MARK" 2>/dev/null && ! grep -q '^end' "$MARK" && grep -q "gave up" "$T/err-dead"; then
    ok "repeated renew failures give up, kill the child and exit 75"
else
    bad "expected rc 75, child started but not ended, give-up logged; got rc $rc"
    sed 's/^/       err-dead: /' "$T/err-dead" | head -6
fi
stop_stub

# --- 7. claim lost: grandchildren die too, lock released only after -----------
pid_alive_t() {
    # The recorded grandchild pid is in the shell's namespace ($! inside
    # the inner sh), on MSYS deliberately NOT its Windows tasklist pid -
    # a tasklist lookup here would report a live process dead. kill -0.
    kill -0 "$1" 2>/dev/null
}
start_stub lost
GPIDF=$T/grandchild.pid
( cd "$ROOT" && exec env BENCHLOCK_TOKEN=stub-token BENCHLOCK_URL=127.0.0.1:$TPORT \
    BENCHLOCK_RENEW_INTERVAL=1 BENCHLOCK_RENEW_RETRY=1 BENCHLOCK_RENEW_MAXFAIL=3 \
    sh "$BL" sh -c "sleep 30 & echo \$! > '$GPIDF'; wait" ) 2>"$T/err-tree" &
waitbounded $! 60
rc=$?
gpid=$(cat "$GPIDF" 2>/dev/null)
i=0
while [ -n "$gpid" ] && [ $i -lt 20 ] && pid_alive_t "$gpid"; do sleep 0.5; i=$((i + 1)); done
if [ "$rc" = 75 ] && [ -n "$gpid" ] && ! pid_alive_t "$gpid" && [ ! -d "$ROOT/build/.benchlock" ] && grep -q "CLAIM LOST" "$T/err-tree"; then
    ok "claim loss tree-kills grandchildren (pid $gpid dead) before releasing"
else
    bad "expected rc 75, grandchild pid '${gpid:-none}' dead, local lock released; got rc $rc"
    sed 's/^/       err-tree: /' "$T/err-tree" | head -6
    [ -n "$gpid" ] && pid_alive_t "$gpid" && { echo "       grandchild $gpid STILL ALIVE - cleaning up"; kill -9 "$gpid" 2>/dev/null; }
fi
stop_stub

echo "== $pass passed, $fail failed"
[ "$fail" = 0 ] || exit 1
