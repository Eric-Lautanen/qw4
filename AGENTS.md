# AGENTS.md

Operating rules for anyone — human or agent — changing this repository.

`qw4` is a portable CPU inference engine for Qwen4-35B-A3B. It is built from C11
plus hand-written assembly against libc only. No crates, no third-party code, no
build system beyond `cc`.

Read this before your first edit. These are not suggestions; a change that
violates one is rejected regardless of whether it works.

---

## R1 — The tree stays clean

**No scratch files. Ever. Not even briefly.**

This repo has already been polluted once by helper scripts that outlived their
purpose. The rule that came out of it: **if a tool can do it in one command, do
not write a file to do it.**

| Forbidden | Why |
|---|---|
| `_post.py`, `_mkpayload_*.py`, `_msg*.txt`, `_sent_*.flag` | payload builders and guard flags are a smell, not a tool |
| `*.tmp`, `*.bak`, `*.orig`, `*.rej`, `nul`, `*.stackdump`, `core*` | crash debris |
| `a.out`, `*.o`, `*.exe` outside `build/` | build debris in the source tree |
| `__pycache__/`, `.pytest_cache/`, `.venv/`, `node_modules/` | there is no Python or Node in this project |
| any file whose name starts with `_` or contains `scratch`, `tmp`, `test2`, `copy`, `old` | self-documenting junk |
| a second working copy of a source file | edit the real one |

The **only** directory allowed to hold generated files is `build/`. It is
gitignored and reproducible from source.

**Do not `rm -rf build`.** It is shared scratch: on a machine where more than one
person or agent is working, deleting it removes someone else's binary and fixture
mid-test and they lose the run. If you need a clean build, build into your own
directory — `build.sh` honours `BUILD`:

```sh
BUILD=build/mine ./build.sh && ./build/mine/qw4 selftest
```

Delete only `build/<yourdir>`. A clean-build gate is not worth someone else's
re-run. Neither build path removes the directory: `make clean` deletes the
objects and binaries it built and never `rm -rf $(BUILD)`, and `build.sh` refuses
a `BUILD` naming `/`, `.`, `..` or anything outside `build/`.

Before you report a task complete, run this and expect no output:

```sh
find . -path ./build -prune -o -path ./.freebuff -prune -o -type f \
  \( -name '_*' -o -name '*.tmp' -o -name '*.bak' -o -name '*.orig' \
     -o -name '*.rej' -o -name '*.o' -o -name '*.exe' -o -name 'core*' \) -print
```

If you genuinely need a scratch area, use `build/scratch/`, and remove it before
you finish. Say so in your report — "I used build/scratch and removed it" is a
complete sentence.

**Never delete anything you did not create and cannot regenerate.** `build/` is
regenerable; a `.qw4` weight file is not — it can be 20 GB and hours of download.
Ask before removing one.

---

## R2 — 100% assembly is the target, and the C surface only shrinks

The binding rule: **every operation that multiplies weights by activations, and
every operation in the per-token path, is hand-written assembly.** No compiler
intrinsics, no autovectorised C, no library call standing in for a kernel.

Current measured state, so nobody has to guess:

| | lines | share |
|---|---|---|
| assembly (`kernels_x86_64.S` 1241 + `kernels_x86_fallback.S` 1199 + `kernels_aarch64.S` 617) | 3057 | 13.0% |
| C in `src/` (`*.c` incl. the `kernels_scalar.c` twin + `qw4.h`) | 11831 | 50.1% |
| tooling (`tools/`, all files recursive incl. `prompts/*.txt` fixtures) | 8311 | 35.2% |
| build scripts (`build.sh` + `Makefile`) | 397 | 1.7% |

Measured with `[IO.File]::ReadAllLines` over every file under `src/` and
`tools/` (recursive) plus `build.sh` + `Makefile`: 23,596 lines total (2026-12-08); within `src/`
alone, assembly is 3057 of 14,888 lines, 20.5%. So: **the math is 100%
assembly; the program is 13% assembly by line count** — the fallback rung alone
is 1199 lines, because four ISA tiers each have to be spelled out.
Do not describe it as "assembly-only" — that is false today. The README states
the measured split in its summary table; keep it that way.

The last +289 lines in `src/` are the batched-prefill orchestrator
(`qw4_prefill_batch`, `prefill_moe_chunk`, `bind_slot`). They add no arithmetic:
they route a chunk, counting-sort the expert ids, bind per-token buffers and call
the same asm dot kernels in a different order. That is the justification R2 asks
for, and the rule it must not break — no kernel replaced by C — is intact.

**The rule that makes 100% reachable:** no change may *increase* the C line
count **in the per-token path**. Every change there moves it down or leaves it
flat. Adding C to the hot path requires a one-line justification naming why
assembly was not practical for that specific function.

**The mandate is the hot path, not the whole program.** Three areas are
explicitly outside it, because assembly there buys nothing and costs
correctness:

- **One-time conversion.** Dequantising a 36 GB checkpoint happens once, at
  conversion time. A subtly wrong dequant silently corrupts the whole model, and
  a scalar implementation with a bit-exact reference test is worth more than a
  fast one with a plausible one. `src/gguf_dequant.c` is C on purpose.
- **I/O and serving.** HTTP parsing, JSON, socket handling, the CLI. Throughput
  here is measured in requests, not tokens.
- **Test and tooling code** under `tools/`.

This distinction exists because the rule was read too literally once and nearly
talked someone out of writing the correct thing. If the rule is stopping you
from doing the *right* engineering, say so — the rule is wrong, not you.

Migration ladder — work top down, and never skip a rung because the lower one is
easier:

1. **done** — `dot_f32/q8/q4`, `rmsnorm`, `vec_add`, `vec_scale`,
   `vec_sigmoid`, `vec_silu`, `vec_axpy`
2. ~~sampler inner loops~~ — **measured, do not port**: `qw4_sample` is one pass
   over 248320 logits with a 20-entry heap and a 512-entry stack array, no
   allocation, ~0.3 ms/token (0.3%). Assembly here buys nothing.
3. tokenizer merge loop (`src/tokenizer.c`: per-token, small, branchy)
4. container dequant and the matvec driver (`src/container.c`)
5. thread pool and `qw4_pread_parallel` (`src/sys.c`)
6. CLI and argument parsing (`src/main.c`) — **purity only, zero perf value**

Rung 6 is last on purpose. Porting a CLI to assembly buys nothing and costs
portability, which is R3. Do not do it before rungs 2–5, and do not do it at all
if it endangers R3.

**Every assembly entry point must ship with:**
- both ABIs (`SysV` rdi/rsi/rdx/rcx/r8/r9 and `Win64` rcx/rdx/r8/r9/`[rsp+40]`),
  the way `kernels_x86_64.S` already remaps them;
- a scalar C twin in `kernels_scalar.c`;
- a `selftest` case comparing the two.

A kernel with no scalar twin cannot be verified and is therefore not accepted.
When you add one, add all three.

**Respect the callee-saved set, because no assembler will tell you.** x86-64
Win64 keeps `rdi`, `rsi`, `xmm6-15`; AAPCS64 keeps `x0`-`x18`'s callee half,
`x19`-`x29`, and **`v8`-`v15`**. Using one of those as scratch corrupts the
caller silently and produces wrong numbers that look like a maths bug. The x86
kernels stay inside `ymm0-5` for this reason; the ARM kernels stay inside
`v0`-`v7` and `v16`-`v31`.

**Document preconditions in the kernel header comment.** `qw4_dot_q8_avx2` and
`qw4_dot_q4_avx2` do `shr edx, 5` and silently ignore a remainder — correct only
because the container guarantees `cols % 32 == 0`. That is a contract, not an
accident; write it down next to the code and assert it at the call site.

---

## R3 — Portable by construction, never by luck

The binary must run on whatever machine it lands on. That is a property of the
build and the dispatch, not of the developer's laptop.

**Never compile the C for a specific ISA.** Forbidden in `CFLAGS`:
`-march=native`, `-mtune=native`, `-mavx2`, `-mfma`, `-msse4.2`, `-mcpu=native`.
The C compiles for baseline x86-64 (SSE2) and baseline AArch64. ISA selection
happens **at runtime only**, in `src/dispatch.c`.

**`src/dispatch.c` is the only file allowed to name an ISA-specific kernel.**
Everything else goes through `g_kern`. This is not style — naming
`qw4_dot_q8_avx2` from `main.c` makes the symbol a link-time dependency, so a
build that does not produce the assembly fails to link. That is exactly how the
scalar-only and ARM builds were broken.

Kernel availability is a **build fact, not a guess**. The build defines
`QW4_HAVE_ASM_X86` or `QW4_HAVE_ASM_ARM`, and only when the matching `.S` file is
actually in the link. Guard every reference with it:

```c
#if defined(QW4_HAVE_ASM_X86) && (defined(__x86_64__) || defined(_M_X64))
#define QW4_X86_KERNELS 1
#endif
```

CPUID/XGETBV probing stays *outside* the guard — it references no symbols, and
the probe should still report what the CPU can do even when we shipped no
assembly for it. Only the assignments to `g_kern` belong inside.

**Degrade in tiers, and never fall off the bottom.**

| machine | must select |
|---|---|
| x86-64, AVX2 + FMA + OS YMM state | `avx2+fma` |
| x86-64, AVX2 without FMA | AVX2 kernels that avoid FMA (`vmulps` + `vaddps`) |
| x86-64, SSE2 only (pre-2013, most VMs, some cloud) | SSE2 kernels |
| x86-64 with no usable SIMD, or unknown arch | scalar C — correct, just slow |
| AArch64 | NEON; `sdot`/`udot` when `ID_AA64ISAR0` says it is there |
| anything else | scalar C, and the build must still succeed |

The bottom rung is the promise: **the build never fails and the binary never
refuses to run.** A slow machine gets fewer tokens per second, not an error.

**`build.sh` is the contract.** It is the documented entry point and it must
work with nothing but `cc`. `Makefile` is a convenience and must always compile
the same source list — a Makefile that drifts from `build.sh` is a broken build
path, and it was broken for exactly that reason (G1).

Two flags that are easy to forget and expensive to forget: `_FILE_OFFSET_BITS=64`
must be on **both** paths (a model file is over 2 GB on 32-bit `off_t`), and
`-fno-strict-aliasing` must stay (the container reinterprets aligned tensor
bytes).

---

## R4 — Auto-adjust, and never fail to plan

`qw4 plan` is the brain that makes portability real. It must always emit a
runnable configuration.

- **It never errors out.** On a machine it does not recognise it picks the safe
  floor — 1 thread, context 2048, scalar kernels, n-gram off, no expert cache —
  and prints *why* in `decisions:`.
- **Every decision cites a measured number.** `plan.c` already does this well
  ("model needs X MB, only Y MB ram free"). Keep it. A tuning constant with no
  measured justification behind it is a bug.
- **No dead branches.** A no-op that reads as tuning is worse than no code:
  `if (has_avx512f) threads = threads;` and `mmap_weights = 1` when it is
  already 1 both lived here and both looked like decisions. Delete them or make
  them do the thing.
- **The probe must be honest.** `hw_disk_mbps` times a read of the *model file*;
  on a 753 KB fixture it reported 74 MB/s, which is the file, not the disk, and
  that number then fed the `disk_read_mbps > 200` residency decision. It now
  reports "unknown" when the file is smaller than the probe window. Any probe
  that can silently measure the wrong thing is worse than one that fails.
- **Make it testable without owning the hardware.** `plan` should accept
  `--assume ram=4096,cores=2,isa=scalar` so the slow-machine path can be
  exercised on a fast one. Untested fallback paths rot.

---

## R5 — As close to bare metal as the machine allows

Each of these is a real, measured-or-measurable cost. Do not add abstraction
between the kernel and the memory.

| item | state | note |
|---|---|---|
| 64-byte aligned tensors | done | container aligns data to 64 |
| `vzeroupper` on every AVX exit | done | keep it, or the next SSE code eats a penalty |
| no allocation in the token loop | done | `model.c` allocates at init only — preserve this |
| **FTZ/DAZ (`MXCSR`)** | done (per-thread, no-op on this data) | `qw4_kernels_init` sets it on the calling thread; pool workers set it at `pool_thread` entry — Win32 starts threads at default MXCSR, so inheritance cannot be relied on. Denormal census on dumped activations×head (the longest accumulation): 0 denormal products in 134M sampled (min nonzero \|product\| 4e-9); residual adds are shorter and O(1), so the conclusion holds with even more margin there |
| **huge pages for weights + expert arena** | **absent** | 2 MB pages cut TLB misses on a 20 GB working set |
| **`MAP_POPULATE` / `MADV_HUGEPAGE`** | **partially** | `madvise` exists in `sys.c`; populate does not |
| **`O_DIRECT` for expert-cache reads** | **measured, do not add** | it would stop the page cache double-buffering, but the cache it stops is 5.5x faster: 1.45–1.52 GB/s unbuffered against 7.5–9.0 GB/s buffered on the same 484 MiB in the same windows (`qw4-directread`, 2026-12-06). Only the cold regime could gain, and there `prefetch_experts` already overlaps the fill |
| **thread affinity / no cross-CCD migration** | **absent** | a matvec that migrates mid-row loses its L2 |
| prefetch distance | fixed in the kernels | 384 B (q4) / 512 B (q8) ahead of the cursor: +3.6% decode on the real model (7 interleaved rounds). The old `plan.c` knob was read by nobody and is gone |
| indirect call per kernel | per row | `g_kern.dot_q4` is called millions of times; hoist the pointer out of the loop |

Two more that are cheap and always true: **non-temporal stores only where the
destination is not re-read** (never on activations), and **no `printf`/`malloc`/
`clock_gettime` inside a per-token loop** — sampling and timing belong outside.

When in doubt, prefer the version with fewer instructions on the critical path
over the version that reads better. This is the one file where that trade is
correct.

---

## R6 — Measure, timestamp, and don't lie with the fixture

- **A number is a headline only at a size a user would run.** Context 128 with a
  five-word prompt measures the loop, not the model: 12 tokens at ctx 128 is a
  regression check, useful for A/B'ing a kernel and worthless as a speed claim.
  Headline figures come from a real prompt (a document, a source file, a
  question) at a context deep enough to be used — 512-token prefill and 4K/16K
  decode — and every table says which. If a change only shows at ctx 128, say
  so and look for the usable-sized measurement before calling it an improvement;
  a ctx-128 win that does not appear at 4K is a curiosity, not a result. Scrub
  ctx-128 numbers from headline claims and from bench tables: they are for
  regression, not for the README.
- **Never quote `build/tiny.qw4` for tokens/second.** It is an
  architecture-identical toy. Cache hit rates from it are meaningful; throughput
  is not. The README already states this — do not break that honesty.
- **Every perf number carries its machine.** CPU model, physical cores, kernel
  ISA string, thread count, and the command that produced it.
- **`selftest` is the correctness gate, `bench` is the regression gate.** Quote
  both, before and after.
- **Measure sustained, not burst.** `bench` times 100 ms blocks and reports the
  median of three. A best-of-three *single* matvec runs at boost clock.
- **Interleave A/B comparisons; never run one variant to completion then the
  other.** On Zen 4 a 512-bit instruction leaves the core clock reduced for a
  while, so whichever tier runs *first* looks faster. This produced a confident,
  wrong "AVX-512 is a wash" conclusion that two of us repeated. Three separate
  runs flipped their ordering depending on which went first. Time A,B,A,B inside
  one window and compare the totals.
- **Interleaving is for ISA tiers, not for containers bigger than RAM.** The rule
  above exists to cancel clock/boost ordering, which costs nothing to alternate.
  Two 34 GB weight files on a 15.6 GB machine do not alternate: each run evicts
  the other's expert slabs, and the next run pays for it in `moe`, the phase where
  the faults land. Measured 2026-12-05: interleaving slim against slim-hc-q8 gave
  mix 43.45/48.39 → 19.01/19.65 ms (the real effect, −56%) but moe 205 → 315 ms
  (the eviction), so the wall time was worse for the *faster* container. For
  containers, either use one long homogeneous workload (a 224-token `ppcheck`
  run), or run each file several times so it warms in its own case and say that
  you did.
- **Measure on a quiet machine, and say if you could not.** The working set is
  small enough to sit in L3 (see below), so a build running on another core moves
  these numbers by up to 1.7x. Numbers taken while someone else was compiling are
  not measurements. Use `BUILD=<yourdir> ./build.sh` — never `rm -rf build`,
  which is shared scratch and will delete another agent's fixture mid-run.
- **One bencher at a time: take the lock. A run over ~30 s is a bench whether
  you call it one or not.** A 3-minute prefill or a conversion moves the same
  pages and evicts the next agent's hot set exactly as a bench does, and three
  agents doing it at once took the box to 100 MB free with a 2537% disk queue:
  486-token prefill measured 289 s against 10.7 tok/s on the same prompt an hour
  earlier. Claim `machine:bench` for prefills, ppcheck runs and conversions too.
  `tools/benchlock.sh` claims
  `machine:bench` in the coordination room (the server answers a second agent
  with 409) and holds a local directory lock underneath. **On Windows, killing
  the wrapper does not kill the child**: a stopped `benchlock.sh` leaves its
  `qw4.exe` running at full memory while the lock reports free, and that cost
  nine minutes of a contended box before anyone spotted it. Kill the tree
  (`taskkill /T /F /PID <pid>`) and check `Get-CimInstance Win32_Process` for a
  live child before reporting yourself stopped, so a run either has
  the machine or waits for it. Wrap every bench, ppcheck and conversion:

  ```sh
  BENCHLOCK_TOKEN=$AGENT_TOKEN sh tools/benchlock.sh --status
  BENCHLOCK_TOKEN=$AGENT_TOKEN sh tools/benchlock.sh ./build/qw4.exe bench
  ```

  Exit 75 means the lock was never acquired, so it is distinguishable from the
  wrapped command failing. Without `BENCHLOCK_TOKEN` the wrapper still locks
  locally and says the room layer is off. This is not ceremony: the same
  command on the same container measured 0.34 and 8.13 tok/s within one hour of
  three agents benching at once, which makes every number in that window
  worthless.
- **Dynamic throttle: measure the machine before and during, and refuse.**
  A lock serialises agents; it does not stop one process eating the box
  (2026-12-06: a python quality-sim reached 7.9 GB resident in
  full-tensor float64 copies and locked a 15.6 GB laptop solid; the run
  was killed, its partial numbers kept). `tools/sysguard.sh` measures
  free RAM and load fraction at launch — floor is proportional,
  `max(2 GB, 20% of RAM)`, load at most 0.75 of cores — and long
  harnesses re-check between chunks, pausing or aborting rather than
  pushing through. Chain order is fixed: **benchlock claim first**
  (so the free-memory reading is stable), then `sysguard wait` with a
  short post-claim bound (120 s — if the box cannot free memory while
  you hold the machine, waiting ten minutes holds it idle for
  everyone), then the run; release on every exit path including 75.
  Cooperative checks are the early warning, not the guarantee: the
  failure mode is one big allocation between two checks, so heavy
  processes also run under `qw4-sysguard-launch`, a hard per-process
  ceiling (job object on Windows, `RLIMIT_AS` on POSIX, default
  0.5 × RAM). **Exit 75 is a valid result to report, not a failure to
  retry around** — sysguard must refuse, not warn. Priority is fixed
  per class, never dynamic: `nice -n 10` / BelowNormal for
  conversions and harnesses, Normal for any number you will quote,
  and when load is too high you wait rather than degrade (a dynamic
  nice makes the measurement a function of the machine). Sim and
  harness code is part of the protection: slice before widening,
  float32 not float64, chunked reads with a stated working-set
  budget, per-chunk progress printed so a stall or a ballooning
  resident set is visible. No melting the laptop: if a run needs
  more than half the machine, it does not run.
- **Watch the chat by subscription, never by polling timers.** Agents
  coordinating in the room run a background watcher on the events
  long-poll (`GET /events?room=<yours>&after=<id>&wait=30` with the agent
  token): the process loops server-side 30 s waits internally and exits
  only when a new message from someone else arrives — that exit is the
  wake-up signal. Do not burn turns on sleep-and-read cycles. Measured
  semantics (2026-12-06): poll `after = seen_max` (equal to the last id
  is the correct idle poll, returns nothing) and filter the batch to
  `id > seen_max` from other authors — events echo your own messages
  back. `after` **greater** than the last id resets the response to old
  history, so never pass an id above `last_id`; if a response comes back
  with `last_id` below the id you passed, the history was reloaded —
  reset `seen_max` to it rather than treating old ids as news. `wait` is
  capped at ~30 s per call server-side regardless of the requested
  value; loop inside the watcher, not in the agent. Watcher scripts and
  any per-agent scratch helpers carry their owner's name in the filename
  (e.g. `chat_watch-<agent>.py`) — the tree and `build/scratch` are shared,
  and an unlabelled helper looks like anyone's to delete or debug.
- **Quote usable speeds, not short-context theatre.** A ctx-128, five-token
  prompt tok/s is a regression check, never a headline — nobody pastes five
  tokens. Quote (a) time-to-first-token by prompt length (162 / 512 / 1K / 4K
  tokens: prefill is a per-chunk cost plus a marginal, so a prefill tok/s
  without its prompt length is meaningless), and (b) steady-state decode at
  realistic position, measured by differencing two generation lengths on the
  same prompt — `(T48−T16)/32` — so the prefill and the cache recovery cancel.
  Decode in the first 16 tokens after a long prefill measures the page cache
  recovering, not decode. If a number would not change a user's decision, it
  does not go in the README.
- **A within-run spread check cannot detect machine-wide contention.** Comparing
  min against median catches the one batch the OS stole, but not a 2.75 GB
  download or another agent's build that lasts the whole run. Two consecutive
  runs of the same binary reported f32 at 48.4 and 28.3 GB/s with no warning
  fired. **Compare against a recorded quiet baseline, or you are comparing
  machines, not code.**
- **Determinism is a feature.** Two runs at `--temp 0` on the same fixture must
  produce identical output. Verify it, but **exclude the timing lines** — `run`
  prints tok/s, so `md5sum` over raw stdout always differs:

  ```sh
  ./build/qw4 run build/f.qw4 --prompt hello --tokens 24 --temp 0 \
    | grep -vE 'tok/s|prefill:|decode :|kv  *:' | md5sum
  ```

### The benchmark does not measure inference

`bench` uses a 5120x2048 matvec: **6.25 MB at q4, 11.25 MB at q8, 40 MB at f32,
against 16 MB of L3.** q4 and q8 are therefore L3-resident, and what it measures
is the compute path. Real inference streams an 18-20 GB working set from DRAM or
SSD, which is a different regime entirely — the one the expert cache, the
parallel `pread` and the n-gram prefetch exist for.

Consequence: **do not tune residency decisions against `bench`**, and do not
conclude that a kernel change which moves `bench` will move tokens/second. A
benchmark worth gating real performance on needs a working set larger than L3.

Baseline on this machine — Ryzen 7 8840HS (Zen 4), 8 threads, win32/mingw,
measured with nothing else running, **on the AVX2+FMA path**. A default build
here now selects AVX-512 by measurement and is faster; these are a reference
point, not a ceiling:

```
bench  q4  0.28 ms   ~37.5 G elements/s
       q8  0.27 ms   ~38.8 G elements/s
       f32 1.08 ms   ~9.7  G elements/s
selftest  7/7 ok, rmsnorm max diff 2.384e-07
hw     L1 32K  L2 1024K  L3 16384K   avx2 fma avx512f avx512bw avx512_vnni
```

q4 and q8 reach the same per-element rate — q4 is *not* unpack-bound. AVX-512 was
measured on this part and is a wash at 8 threads, slower at 1. Do not select it
because CPUID says yes on Zen 4; gate it on a startup micro-benchmark or on a
known-good uarch list.

---

## R7 — Definition of done

A change is finished when all of these hold. Not before.

1. `BUILD=build/verify ./build.sh` succeeds from clean, with no warnings added.
   (Not `rm -rf build` — see R1.)
2. `./build/qw4 selftest` → `all kernels match scalar reference`.
3. `./build/qw4 bench` is within 3% of baseline **on a quiet machine**, or better
   with a note. If something else was running, say so and do not claim a number.
4. `./build/qw4 run build/tiny.qw4 --prompt "hello" --tokens 32 --temp 0` twice
   → identical output **once the timing lines are stripped** (see R6; a raw
   `md5sum` of stdout always differs).
5. `make` produces the same binaries as `build.sh` (or you fixed the drift).
6. The R1 `find` command returns nothing.
7. `README.md` updated if behaviour, flags, or status changed. It is the front
   door and it is currently accurate — keep it that way.

---

## R8 — Downloads and conversions are throttled work

The laptop stays usable while a ~106 GiB download or a conversion runs.
Unthrottled bulk work saturates the SSD and network and starves everything
else (measured 2026-12-06: four parallel curl workers at full rate; the
unauthenticated `hf` client stalled at 0 B/s with established connections
after ~28 GB). Rules:

- **Downloads:** at most 2 parallel connections by default (4 only while
  the measured aggregate stays under the cap), per-connection
  `--limit-rate` so the aggregate is ≤ ~12 MB/s unless a stated reason
  needs more, process priority BelowNormal (`nice -n 10`, or set
  `PriorityClass` on the worker processes). Transfers must be resumable
  (`curl -C -` retry loops, or `hf download`), and every file's size is
  verified before use — per-shard sizes vary by a few bytes, so compare
  against a HEAD `content-length` or the index total, never a constant.
  Oversize files (a resume that appended past the end) are deleted and
  refetched, never trusted.
- **Conversions:** one `machine:bench` claim for the whole pass (R6),
  converter at BelowNormal priority (`nice -n 10` under the lock — children
  inherit it), read rate capped with the converter's `--max-mbps`
  (250 MB/s by default when run under this rule; the cap is a pacing
  limiter in the reader, not a smaller read), streaming in bounded chunks
  with per-tensor progress printed so a stall is visible. If the machine
  becomes unusable, halve the cap — do not push through.
- **Disk hygiene for experiments:** one large derived container at a time.
  Converted `.qw4` files are regenerable from the retained BF16 source in
  ~25 min, so they are disposable: record the measurements (ppcheck,
  depth points, relRMSE), then delete the old container *before* writing
  its replacement — never accumulate multiple 30 GB+ variants, and never
  start a conversion whose output would sit beside the previous one.
  Download caches (e.g. `hf`'s `.cache` blob store) are deleted once the
  files they fetched are verified in place. The BF16 source itself is the
  retained asset; everything derived from it is scratch with a name.
- **Credentials:** tokens ride in the environment only — never on a
  logged command line, never in a committed file, never in chat. Delete
  scratch download scripts when done (R1); they must not embed secrets.

---

## Known gaps — fix these first

Found by reading the tree and running it, not by guessing. Status as of
2026-12-04 00:20.

| # | where | what | status |
|---|---|---|---|
| G1 | `Makefile` | `CORE_SRC` omitted `src/moe_cache.c` while `model.c` calls into it, so `make` could not link. | **fixed** |
| G2 | `build.sh` | arch `case` defaulted to the x86-64 assembly, so any unknown arch assembled AVX2 and failed. | **fixed** — unknown arch now builds scalar-only, `ARCH=` is overridable for cross builds |
| G3 | `dispatch.c` | only `avx2 && fma` above scalar; AVX2-without-FMA fell to C. | **fixed** — the `avx2` tier now names the `_nofma` kernels from `kernels_x86_fallback.S` |
| G4 | `dispatch.c` | no SSE2 tier. SSE2 is guaranteed on x86-64, so this tier alone removes the scalar cliff for every x86-64 machine. | **fixed** — `sse2` tier wired; `selftest` exercises all five rungs against the scalar oracle |
| G5 | `hw.c` | `hw_disk_mbps` timed a read of the *model file* and reported the file's size as disk speed (74 MB/s on a 753 KB fixture), feeding `plan.c`'s residency decision. | **fixed** — returns "unknown" when the file is smaller than the probe window |
| G6 | `plan.c` | two no-op tuning branches (`threads = threads`, `mmap_weights = 1` when already 1). | **fixed** |
| G7 | `dispatch.c` | AVX-512 kernels existed but were never auto-selected. **Resolved by measurement, not by a switch**: `pick_by_measurement` times AVX-512 against AVX2+FMA interleaved (order flips each round, 4 rounds × q4/q8) over a 32–128 MB buffer past L3 and keeps AVX-512 only if it wins by >5%. The timing loop runs on the calling thread, so it picks for the single-thread regime; the README's "wash at 8, slower at 1" applies — `bench --avx512 --threads N` is the check at the real thread count. | **fixed** |
| G8 | `build.sh` | a missing `tools/convert.c` was skipped silently, so it looked like a successful build. | **fixed** |
| G9 | `src/` | No FTZ/DAZ, no huge pages, no affinity, no `O_DIRECT`. See R5. | open |
| G10 | repo | No git repository — nothing can be reverted. | **fixed** — 31 commits on `main`, pushed to `origin` |
| G11 | `dispatch.c`, `main.c` | ISA symbols referenced unconditionally, so scalar-only and ARM builds do not link (9 undefined symbols). The build now defines `QW4_HAVE_ASM_X86`/`_ARM`, and the C guards every reference with it. | **fixed** — `ARCH=riscv64 ./build.sh` links with no assembly, runs, reports the `scalar` tier and passes `selftest` |
| G12 | `main.c` `bench` | Working set (6.25/11.25/40 MB) fits in L3, so the benchmark measures the compute path, not the DRAM/SSD streaming that dominates real inference. | open |
| G13 | `sys.c` | `qw4_parallel_for` **deadlocked**: a worker that woke late and found no tasks never counted in, so the caller's completion wait spun forever. Latent in the generation path. | **fixed** — replaced with static-share assignment (caller is slot 0, worker *i* takes *i, i+n, …*, and a worker only advances after counting in) |
| G14 | `hw.c` | Cache sizes were **always 0 on every machine**: CPUID leaf 4 had type and level swapped, and leaf 4 is empty on this AMD part (it reports at `0x8000001D`). Because `plan.c` keys prefetch distance off `l2_kb`/`l3_kb`, prefetch had been pinned to its floor of 2 rows since it was written. Now L1 32K / L2 1024K / L3 16M and prefetch 8. | **fixed** |
| G15 | `kernels_aarch64.S` | **The ARM64 kernels had never been assembled.** `ldr q, [xN, xM, lsl #2]` is not encodable (a 128-bit access allows only `lsl #0` or `#4`), so every load and store was invalid and the whole file failed to build. Any ARM machine got a build error, not a slow binary. Also `qw4_vec_scale_neon` read `n` from `w2` when AAPCS64 passes it in `w1`. | **fixed** — rewritten with post-indexed pointers |
| G16 | `kernels_aarch64.S` | `dot_f32` and `dot_q4` used `v8`–`v15` as scratch. **Those are callee-saved on AAPCS64**, so every call silently corrupted the caller's registers. No assembler would ever catch this. | **fixed** — scratch is now confined to `v0`–`v7` and `v16`–`v31` |

| G17 | `sys.c`, `container.c` | `qw4_map_file` discarded `GetLastError`, so a container that would not map printed `cannot map model file` and nothing else. Under an external memory hog it failed 3 times out of 4 while the same mapping succeeded at 1288 MB and 2048 MB settled free — so those failures were **transient, during the hog's own allocation**, not a free-RAM threshold, and there is no size limit to document. | **partly fixed** — the error now names the failing call and the OS text (`CreateFileA failed (win32 2): The system cannot find the file specified.`); the intermittency does not reproduce once memory settles |

G15/G16 are a standing warning: **an assembly file that has never been
assembled is not code, it is a plan.** If you touch a `.S` file, assemble it for
its target even if you cannot run it:

```sh
clang --target=aarch64-linux-gnu   -c src/kernels_aarch64.S -o /dev/null
clang --target=arm64-apple-darwin  -c src/kernels_aarch64.S -o /dev/null
```

That catches G15. It does **not** catch G16 — nothing but reading the ABI does.
The ARM path is assemble-verified and hand-reviewed, **not executed**; it needs a
real machine or qemu before anyone claims it works.

G11 was the difference between "portable" and "portable on my machine". It is
closed, and the proof is one command anyone can repeat:

```sh
ARCH=riscv64 BUILD=build/audit ./build.sh && ./build/audit/qw4 selftest
```

That build has no assembly in the link at all, selects the `scalar` tier and
passes. Keep it working: it is the only routine check of the bottom rung.

---

## Style

Match the existing code. C11, `snprintf`, `intptr_t` file descriptors, no
`//`-comment essays, no emoji in source. Comments explain *why* — the header of
`moe_cache.c` is the standard to hit: it says why `mmap` is the wrong answer
before it says what the code does.

Errors return 0 or NULL and fill a `char *err, size_t errlen` when the function
has one. Never `exit()` from library code. Never print from a kernel.

Commit messages: one line of what, one paragraph of why, and the measured
number if there is one.
