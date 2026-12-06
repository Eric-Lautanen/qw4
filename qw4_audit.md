# qw4 — Frontier Audit

> Historical handoff (2026-12-06 ~05:40 EST). Numbers below predate the PLE
> gated-term fix and the BF16-container rebuild; the ppcheck figures
> 5.3457 / 5.2789 in this file are void — see the correction in
> docs/experiments.md. Live state is README.md + docs/experiments.md.

Date: 2026-12-06 ~05:40 EST
Tree: `main` @ `ad0c055` (plus `build/` artifacts, gitignored)
Method: full read of the changed surface (`tools/safetensors2qw4.c` 1706 L,
`tools/qw4tok.c` 563 L, `src/tokenizer.c`, `tools/qw4out.{c,h}`, `src/dispatch.c`,
`src/main.c` bench, `build.sh`, `Makefile`, README), greps for the R2/R5 claims,
one clean compile of the converter, `--plan` on the partial source, the R1 `find`,
and the last ~40 room reports. **No new benchmark was run** — the box is mid
download and other agents are active, so every perf number below is quoted from
the recorded, quiet-machine runs and labelled as such.

Line count now: **19,585** (`src/` + `tools/` + `build.sh` + `Makefile`).

---

## Verdict

The frontier is in good shape and closer to the conversion than at any point
today. The three items that were actually broken are fixed and reviewed:

- **Tokenizer** (`8fe1122`): the old merge record could not represent 105,252 of
  247,587 Qwen4 merges; a container built with it would have tokenized most
  words as single bytes. Now a self-delimiting pair record, both converter and
  fixture moved to it, emitters tested against the model-card prompt.
- **Kernel ABIs** (`0fb1e98`, `d305a0b`, `5692c02`): the SysV `vec_scale`
  register mismatch and the NEON callee-saved tail clobbers are real and fixed;
  q-dot tree summation changed the numerics, recorded with the selftest delta.
- **Converter** (`6865f1e`, `b02eac5`, `a98fa1f`): mapping-as-data, coverage
  asserted both ways, PLE ranges derived and asserted, 64-bit I/O, loud refusal.
  Approved; the real `--plan`/`--check` waits on the shards.

**Correction (same day):** the first version of this audit reported F1 as a HIGH
finding — that AVX-512 was selected by CPUID alone. That was wrong, and the
blame is mine: I grepped `tier_ok` and stopped there. `src/dispatch.c:299
pick_by_measurement()` does exactly what README and G7 describe — interleaved,
order flipped each round, 4 rounds × q4/q8 over 32–128 MB, 5% margin. The docs
are true. F1 is retracted below to the much smaller real issue (the gate times on
the calling thread only).

What remains: several mediums. Details below.

---

## Findings

### F1 — RETRACTED (was HIGH) — residual: the AVX-512 gate times one thread, the workload runs many

The gate exists and matches the docs: `pick_by_measurement()` (`dispatch.c:299`)
selects each tier, times `dot_q4`/`dot_q8` over `tune_bytes()` (32–128 MB, past
L3), alternates the order every round, 4 rounds each, and keeps AVX-512 only on a
>5% aggregate win. README "measured, not CPUID" and AGENTS G7 "interleaved,
>5%" are both accurate. My original F1 read `tier_ok` (line 124, the CPUID
capability test) and missed the caller at line 340; no code or doc change is
needed for the claim itself.

Residual (LOW, real): `tune_once` calls the dot kernels directly on the calling
thread — `qw4_kernels_init` runs before the pool exists — so the gate measures
**1 thread** while decode runs 8–12. A 512-bit win single-threaded does not
transfer to 8 threads (the README's own "wash at 8, slower at 1" is the
opposite direction, and it was measured with `bench --avx512`). If the box
measured single-thread AVX-512 as slower, the gate would now correctly pick
AVX2+FMA for all thread counts — including the 8-thread case where AVX-512 was
measured faster. Worth a note in G7 rather than a code change, unless someone
wants to time at `hw.n_physical` after pool init.

### F2 — MEDIUM — R2's measured split is stale, and the README repeats it

`README.md:14` and AGENTS R2 quote **16,287 lines, 14.5% assembly**. The tree is
now **19,585** lines; the delta is ~3.3 k of new converter and tokenizer tooling
(`tools/safetensors2qw4.c` 1706, `tools/qw4tok.c` 563, `qw4out.c/h`, tokenizer
growth). The assembly share and the `src/`-only share both moved. R2 explicitly
says "keep the README measured split in sync" — it is not. Re-run the `wc -l`
split and update both files, or the R2 table becomes the same kind of unbacked
claim as F1.

### F3 — MEDIUM — G9 is still three absences: FTZ/DAZ, huge pages, affinity

`grep -rn 'MXCSR|ldmxcsr|FTZ|HUGE|affinity' src/` → **nothing**. The cheap one is
FTZ/DAZ: a single `ldmxcsr`/`_mm_setcsr` at init, one line, removes the denormal
stall on f32 accumulation in the rmsnorm/residual path. Huge pages and thread
affinity are larger (G9 stays open for those), but FTZ should not still be
sitting in the table when it is the cheapest item in R5.

### F4 — MEDIUM — ARM path is assemble-verified and ABI-reviewed, still never executed

`README.md:253` says so honestly, and G15/G16 are real fixes, but the only
*evidence* is `clang --target=... -c`. G16 (callee-saved clobbers) is invisible
to the assembler, so the hand review is the whole safety net. One qemu run of
`selftest` on `aarch64` would convert "reviewed" into "measured"; until then no
ARM performance or correctness claim is allowed in the README, and none is.

### F5 — MEDIUM — The converter is unproven at scale and the recipe is only group-level

`tools/safetensors2qw4.c` is 1706 lines of plan-time asserts — the right shape —
but the source tree currently has **0 `.safetensors` shards** (metadata only,
`--plan` correctly refuses: "0 shards / missing embed_tokens"). Two gates remain
before any conversion run:

1. **Recipe provenance**: `recipe_default` (L484-506) sets dtypes *per group*.
   The old `slim-hcq8` container was built from gguf2qw4's per-tensor table. Diff
   the `--plan` per-tensor dtype table against the old container's directory
   before writing 34 GB; a group default that drifted by one tensor class will
   pass the plan and only show up as a ppcheck delta.
2. **`--verify` round-trip**: the reopen path must be run against the first
   shard's worth of output, not only the final file, and `ppcheck` 224-token must
   land at 5.3457 (slim) / 5.2789 (hc-q8) within tolerance.

### F6 — LOW — Old `.qw4` containers are format-dead (correctly, but say so in the README)

The tokenizer pair-record change makes every pre-`8fe1122` container misparse its
merge table. Those containers were already deleted, so there is no live casualty,
but the README should state that containers are only valid from this commit
forward, so nobody restores an old one for an A/B. `src/tokenizer.c` documents
the new layout well; the README does not mention the incompatibility.

### F7 — LOW — `bench` default is still L3-resident (G12 partly addressed, not closed)

`src/main.c:397` added `--large` (32,768 rows = streaming past L3), which is the
right tool. But the **default** `bench` still reports the L3 compute-path number,
and the README baseline table still leads with it. Keep the default for
regression, but the headline claim in the README should quote `bench --large` at
least once, with its machine line, or G12 is only half-closed.

### F8 — LOW — `build/buffy-tok/*.bin` are untracked generated blobs

Allowed by R1 (`build/` only), and reproducible with `qw4tok`, but nothing records
the exact invocation that produced them. Put the command (and the HF revision it
was run against) in the converter's `--help` or the README, so the blobs are
regenerable from source and not a blessed binary.

---

## What is genuinely right (and should not be second-guessed)

- **R1 clean.** The required `find` returns nothing. No scratch files, no `_*`,
  no stray objects outside `build/`.
- **R6 discipline.** One bencher via `benchlock.sh`, tree-kill on Windows, 60 s
  room presences, timestamps on every recorded number, explicit "noise, not
  measurement" notes. The depth A/B was killed rather than reported as a result
  when the box was contended — that is the correct call, not a lost data point.
- **Tokenizer fix (`8fe1122`)** is the best kind of change: found by reading the
  vocabulary, proven against exact ids, moved all writers to the new record so
  no tool can emit the old one.
- **Converter plan-time asserts** (`add_seg` row bounds + column match, two-way
  coverage, PLE shard-total assert) fail before gigabytes are written, not
  after. This is the standard the rest of the tree should hit.
- **Determinism gate** (`--temp 0`, timing lines stripped) and **selftest all
  tiers vs scalar oracle** are in place and routinely run.
- **q-dot numerics change** is recorded with its tolerance (`9.2e-05`), not
  hidden. That is exactly what the R6 "record the tolerance" rule asks for.

---

## Numbers on record (quoted, not re-measured)

Machine: Ryzen 7 8840HS (Zen 4), 8 threads, win32/mingw, quiet windows only.

- `bench` (L3 compute path): q4 0.28 ms / ~37.5 G el/s; q8 0.27 / 38.8; f32 1.08 /
  9.7.
- `ppcheck` 224 tokens: slim **5.3457**, hc-q8 **5.2789**.
- Depth hc-q8 (partial, contended window, therefore indicative only): prefill
  10.3/7.7/5.9 tok/s and steady 11.13/5.65/2.73 at 512/1.8K/3.6K.
- Depth A/B (8.2 vs 5.64) is **formally unresolved**; the containers that would
  have settled it were deleted, so it must be re-run on the BF16-built container.

None of these are new; the download and the AVX-512 finding mean the next
number that goes in the README should be a `bench --large` + a depth decode on
the converted BF16 container, both under the lock.

---

## Recommended order

1. ~~**F1**~~ — retracted; the gate exists. Optional residual: note in G7 that
   the gate times one thread.
2. **F2** — recompute the R2 split and update README line 14 + AGENTS table.
   (Done in this pass: 19,585 total, 2,347 asm = 12.0%.)
3. **F5.1** — recipe diff `--plan` vs old container directory the moment shards
   land; then `--check` under the lock.
4. Conversion run; `--verify`; `selftest` all tiers; temp-0 determinism.
5. `ppcheck` 224 against 5.3457 / 5.2789; then the depth point at 1.8K.
6. **F3** — FTZ/DAZ (one line), then huge pages, then affinity, each with a
   before/after on `bench --large` and a depth decode.
7. **F7** — lead the README with `bench --large`; keep the L3 number as regression.
8. **F4** — qemu aarch64 `selftest`; only then claim ARM.
9. **F6/F8** — README container-format note; blob regeneration command.

F1 and F2 are documentation/code alignment and can be done today without touching
the download. F5 is the gate to the conversion. Everything else is post-conversion
work.
