#!/bin/sh
# sysguard.sh - dynamic throttle for heavy experiment/bench processes.
#
#   sh tools/sysguard.sh check            # exit 0 ok to run, 1 = hold off
#   sh tools/sysguard.sh wait             # poll until ok (SYSGUARD_WAIT s, default 600)
#   sh tools/sysguard.sh run <cmd...>     # wait, then exec nice -n 10 <cmd...>
#
# Chain order with the bench lock: benchlock claim FIRST (so the free-
# memory reading is stable - another agent's bench starting in the gap
# would take it), then sysguard wait with a SHORT bound
# (SYSGUARD_WAIT=120 inside benchlock: if the box cannot free memory
# while you already hold the machine, waiting 10 minutes just holds
# the machine idle), then the run. Release happens on every exit path
# including 75:
#   sh tools/benchlock.sh sh tools/sysguard.sh run <cmd...>
#
# Why: a quality-sim python ate 7.9 GB resident (full-tensor float64
# copies) and locked the 15.6 GB laptop upright on 2026-12-06. Static
# "be careful" does not survive a long session; the check has to be
# dynamic - free RAM and load measured at launch and re-checked
# between chunks by long-running harnesses. Thresholds are env knobs:
#
#   SYSGUARD_MINFREE_GB   minimum free RAM to start/continue
#                         (default: max(2 GB, 20% of total RAM) - a
#                         constant floor is meaningless on a 64 GB box
#                         and too loose on a 15.6 GB one)
#   SYSGUARD_MAXLOAD      max loadavg as a fraction of cores (default 0.75)
#   SYSGUARD_WAIT         seconds `wait`/`run` will poll (default 600;
#                         use 120 when chained inside benchlock)
#
# Exit 75 from wait/run means "never got a safe window", matching
# benchlock's distinction: a 75 is a valid result to report, not a
# failure to retry around. This does not replace benchlock (exclusion
# between agents); it answers the orthogonal question "is the machine
# currently fit to be leaned on". Long harnesses re-check between
# chunks (cooperative early warning); qw4-sysguard-launch is the hard
# per-process ceiling underneath (default 0.5 x RAM) for the one big
# allocation between two checks.

MINFREE_GB=${SYSGUARD_MINFREE_GB:-}
MAXLOAD=${SYSGUARD_MAXLOAD:-0.75}
WAIT=${SYSGUARD_WAIT:-600}

cores() {
    nproc 2>/dev/null || echo 8
}

free_gb() {
    # MemAvailable on Linux; FreePhysicalMemory (KB) via PowerShell on Windows.
    # Capture-then-test-nonempty: msys /proc files exist but are empty and
    # awk exits 0 having printed nothing - an && return there silently
    # swallowed the measurement (found by test, 2026-12-06).
    if [ -r /proc/meminfo ]; then
        v=$(awk '/^MemAvailable:/ { printf "%.2f", $2/1048576 }' /proc/meminfo 2>/dev/null)
        [ -n "$v" ] && { printf '%s' "$v"; return; }
    fi
    powershell.exe -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1048576,2)" 2>/dev/null | tr -d '\r\n '
}

load_frac() {
    # loadavg/cores on Linux; processor LoadPercentage under PowerShell.
    c=$(cores)
    if [ -r /proc/loadavg ]; then
        v=$(awk -v c="$c" '{ printf "%.3f", $1/c }' /proc/loadavg 2>/dev/null)
        [ -n "$v" ] && { printf '%s' "$v"; return; }
    fi
    p=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average" 2>/dev/null | tr -d '\r\n ')
    [ -n "$p" ] && awk -v p="$p" 'BEGIN { printf "%.3f", (p/100) }'
}

total_gb() {
    if [ -r /proc/meminfo ]; then
        v=$(awk '/^MemTotal:/ { printf "%.2f", $2/1048576 }' /proc/meminfo 2>/dev/null)
        [ -n "$v" ] && { printf '%s' "$v"; return; }
    fi
    powershell.exe -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize/1048576,2)" 2>/dev/null | tr -d '\r\n '
}

minfree_gb() {
    if [ -n "$MINFREE_GB" ]; then printf '%s' "$MINFREE_GB"; return; fi
    tg=$(total_gb)
    awk -v t="${tg:-16}" 'BEGIN { m = 0.20*t; if (m < 2) m = 2; printf "%.2f", m }'
}

check() {
    fg=$(free_gb); lf=$(load_frac); mf=$(minfree_gb)
    [ -n "$fg" ] && [ -n "$lf" ] || { echo "sysguard: cannot measure free RAM/load - treating as not-ok" >&2; return 1; }
    ok=$(awk -v f="$fg" -v l="$lf" -v mf="$mf" -v ml="$MAXLOAD" 'BEGIN { print (f >= mf && l <= ml) ? 1 : 0 }')
    echo "sysguard: free ${fg} GB (min ${mf}), load-frac ${lf} (max ${MAXLOAD}) -> $([ "$ok" = 1 ] && echo ok || echo HOLD)"
    [ "$ok" = 1 ]
}

wait_window() {
    deadline=$(( $(date +%s) + WAIT ))
    while :; do
        if check; then return 0; fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
            echo "sysguard: no safe window in ${WAIT}s (free < $(minfree_gb) GB or load > ${MAXLOAD} of cores); refusing" >&2
            return 75
        fi
        sleep 10
    done
}

case "$1" in
    check) check ;;
    wait)  wait_window ;;
    run)
        shift
        [ $# -ge 1 ] || { echo "usage: sysguard.sh run <command...>" >&2; exit 2; }
        wait_window || exit 75
        exec nice -n 10 "$@"
        ;;
    "") echo "usage: sysguard.sh check | wait | run <command...>" >&2; exit 2 ;;
    *)  echo "sysguard.sh: unknown mode '$1' (check|wait|run)" >&2; exit 2 ;;
esac
