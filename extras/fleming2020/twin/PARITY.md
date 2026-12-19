# Twin parity: the JAX twin against the authors' NEURON model

The twin (`fleming_twin/`) is a rewrite of the Fleming, Dunn & Lowery (2020) network in JAX. We
trust it only as far as it matches the authors' NEURON model, checked in three steps. Results go
in § Results; this file's § Pre-registration was written and committed before any step (c) data
existed, and isn't edited after.

## (a) Each cell alone

`neuron_ref.py cells` builds every cell type with the authors' classes and drives it with current
clamps, synaptic events and DBS pulses (cortical collateral at 1 and 2.5 mA, near and far from the
electrode; 100 nA GPe pulses). `parity/cells.py` replays each case in the twin (float64, CPU).
Bound: max |dv| <= 1e-3 mV over the whole trace and identical spike times (same count, within
dt/2).

## (b) The whole network, same seed

`neuron_net.py net` runs the authors' steady-state script from t = 0 for 1.5 s and dumps the
initial state, every spike, and the noise the run drew (SynNoise per step, the NoisyCurrentSource
amplitudes). The twin replays the same realisation from the same state. The rasters match until
chaos amplifies the last-bit differences.

Divergence time t_div: the earliest spike, in any population, with no partner in the other run
(same population and neuron, |dt| <= 0.05 ms). The chaos floor is t_div between NEURON and NEURON
with cortical neuron 0's soma shifted by 1e-10 mV, and by 1e-6 mV, at t = 0.
Pass: t_div(twin, NEURON) >= t_div(NEURON, NEURON + 1e-6 mV); we report it against the 1e-10 mV
floor too.

## (c) Statistics over seeds

### Pre-registration (dec 10 2026, before any step (c) run)

**Runs.** NEURON: seeds s = 0..15, each continuing from the runner's steady state ss(s mod 5)
(the existing `steady-state-ss0..4`, 6 s, keyed by the current patches) with numpy seeded with s
for the post-steady-state noise. Per seed two runs of the DBS script, 3.52 s after the steady
state, DBS from 2.02 s (the script's first controller call):
- **OL**: open-loop 130 Hz at 2.5 mA (the Constant controller, our patch 0001);
- **CL**: the script's own PI controller (set point 1.0414e-4, Kp 0.23, Ti 0.2 s, 0..3 mA).

The twin mirrors this: its own steady states for keys 0..4 (6 s from t = 0, its own noise), then
seeds 0..15 from ss(s mod 5) with their own noise, the same two runs. Twin-only extra check: the
same statistics from 16 independent steady states, to show the shared-steady-state design doesn't
change them.

**Windows** (time after the steady state): **OFF** = [0.9, 1.9) s of the OL run (before any DBS);
**OL** and **CL** = [2.42, 3.42) s.

**Metrics** per run and window:
1. Mean firing rate (spikes/s per neuron) of each population: cortical soma, interneurons, STN,
   GPe, GPi, thalamus (thresholds as the network's NetCons: 10 mV; the cortical soma at 10 mV).
2. **B**: beta ARV over the window: the scripts' filter (4th-order Chebyshev I, 0.5 dB, 21-29 Hz,
   b/a form at 2 kHz) run forward-backward (scipy `filtfilt`) over the whole LFP series of the run
   (PyNN's chunk-padding duplicates removed), rectified, averaged over the window.
3. **B_ctrl** (OL, CL): the mean of the beta ARV the script itself computes at its controller calls
   within the window (the controller's input, with the script's chunk padding).
4. CL only: **A** = mean DBS amplitude over the window's calls; **P** = mean of amplitude squared
   (the power ingredient of Table 2).
5. Secondary, reported only: MSE of B_ctrl against the set point (relative, Table 2's error
   ingredient), and LFP power in 21-29 Hz (Welch, 0.5 s Hann segments, 50 % overlap, mean density).

**Test.** For each metric and condition, Delta = mean(twin) - mean(NEURON) over the 16 seeds of
each, with a Welch 90 % confidence interval (two one-sided tests at alpha = 0.05). Equivalent when
the whole interval is inside +-delta:
- rates: delta = max(10 % of the NEURON mean, 1.0 spikes/s);
- B and B_ctrl: delta = max(15 % of the NEURON mean for that condition, 5 % of the NEURON OFF mean);
- A: delta = max(15 % of the NEURON mean, 0.1 mA); P: delta = 25 % of the NEURON mean.

**Verdict.** Step (c) passes when every primary metric (1-4) is equivalent in float64. A metric
whose interval contains 0 but crosses delta is *inconclusive* (more seeds needed), not a pass; one
whose interval excludes 0 and crosses delta is a *fail*. float32 is judged by the same rules.
Secondary metrics never decide the verdict.

**Interim look** (added dec 11 2026, before any step (c) NEURON run had finished; the maintainers' choice).
The NEURON runs go in two jobs: seeds 0-7 (16 runs), then seeds 8-15. Between them we look once,
running the same test on seeds 0-7 of both simulators
(`stats.py compare ... --interim-below 8`), and only to stop early on a clear failure: a primary
metric whose whole 90 % interval lies outside +-delta. The interim look never declares a pass, and
an inconclusive metric there is expected with 8 seeds and changes nothing. Without a clear
failure, seeds 8-15 run unchanged and the verdict comes from all 16 seeds as above. The look can
only stop the experiment, never pass it, so it doesn't raise the chance of a false pass.

Seeds share steady states (5 for 16 seeds) because each NEURON steady state costs ~25 min on a
shared machine; by OFF the network has run 0.9 s past it, longer than the 0.1-0.4 s spike-train
decorrelation we expect, and the twin-only check above tests the design.

### Amendment (dec 11 2026, the maintainers' choice; written before any run under it)

**What the design above got wrong.** The design assumed that seeding numpy with s gives each NEURON
run its own post-steady-state noise. It doesn't. In the authors' code as run, the cortical and
interneuron membrane noise is never applied after `run_from_steady_state` restores the saved state
(ledger `port.no_membrane_noise_after_restore`). So a NEURON run is fully determined by its steady
state. The dec 11 interim look found this: seeds s and s + 5 were bit-identical, OL and CL. Seeds
0-7 over 5 steady states were only 5 distinct runs. The twin had been applying that noise, which
made it a different model from the code as run.

**Changes.**
- **The twin** applies no membrane noise in a run continued from a steady state, as NEURON does
  (`batch.copies`).
- **Runs:** seed s continues from its own steady state ss(s), s = 0..15, on both sides. NEURON's
  ss0..ss4 are the existing ones and ss5..ss15 are new, made by the same runner with seed s. The
  twin uses keys 1000 + s. Seeds no longer share steady states, so the twin-only shared-vs-independent
  check no longer applies.
- **NEURON runs kept:** OL and CL for seeds 0-4. They came from ss0..ss4 and are unchanged by this
  amendment. Seeds 5-7's runs came from ss0..ss2 and are set aside as duplicates.
- **Unchanged:** windows, metrics, the test, delta and the verdict rules, n = 16 per side.
- **No interim look.** The dec 11 interim look is superseded: it was taken on duplicates. The
  verdict is computed once, on all 16 seeds.

### Held-out set (dec 12 2026, the maintainers' choice; written before any of its runs started)

float32 failed step (c) on closed-loop A and P. We test a mixed-precision twin (float32 with some
pieces in float64) for big sweeps instead. To judge it honestly, we keep a fresh NEURON test set
that nothing is tuned on.

- **The set.** Seeds 16-31 on NEURON, each a new steady state ss(s) made by the same runner with
  seed s, then OL and CL from it. The design is the same as the dec 11 amendment, with the same
  pinned patches as step (c) (0001-0002, sha256 b1b25983…).
  - `neuron_c_queue.sh twin/runs/neuron-heldout 16 31 <step (c)'s sha256>`; the job
    refuses to run if the patches differ.
  - The twin side uses keys 1000 + s, as in step (c) (`stats.py twin --seed-start 16`).
- **Tuning.** The mixed-precision twin is found and tuned only against the float64 twin and seeds
  0-15 (twin-only bisection, one piece at a time). Neither the NEURON runs on seeds 16-31 nor the
  twin's own runs on them are used for any choice.
- **Judgment.** The frozen mixed-precision twin (its commit recorded) is judged once, on seeds 16-31
  against this set, with step (c)'s test, deltas and verdict rules, n = 16 per side and no interim
  look.
  - A pass makes it the fast mode for big sweeps. A fail or inconclusive keeps float64.
  - `stats.py compare` refuses a NEURON folder holding a `HELD-OUT` file unless it is given
    `--held-out-final <commit>`.
- **Secondary, decides nothing.** The float64 twin is also compared on seeds 16-31, as a second look
  at float64's closed-loop lean (§ Results (c)).
  - First written to run after the mixed-precision verdict. **Changed dec 13 2026** (the maintainers' choice,
    before the float64 twin had run on these seeds): it runs as soon as the GPU is free, before the
    mixed-precision work.
  - It is reported only: it changes no verdict and no setting.
  - What it could leak: knowing how float64 fares on 16-31 could sway mixed-precision choices. The
    guard is that the mixed-precision search is scored only by agreement with the float64 twin on
    seeds 0-15, never against NEURON.
  - `stats.py compare --held-out-secondary` is its command; the json records it as secondary.

## Results

### (a) Each cell alone: pass

Float64, CPU, `parity/cells.py runs/cells`. Bound: max |dv| <= 1e-3 mV and identical spike times.
Every case is inside it by four orders of magnitude or more; every spike matches.

| Case | max \|dv\| (mV) | spikes (twin / NEURON) |
|---|---|---|
| cortical_bias | 1.2e-08 | soma 33/33, middle_node 27/27, collateral 27/27 |
| cortical_dbs_1mA | 7.9e-07 | soma 24/24, middle_node 25/25, collateral 25/25 |
| cortical_dbs_2.5mA | 5.8e-07 | soma 24/24, middle_node 25/25, collateral 25/25 |
| cortical_dbs_far_2.5mA | 1.5e-07 | soma 23/23, middle_node 17/17, collateral 17/17 |
| cortical_steps | 1.2e-08 | soma 33/33, middle_node 21/21, collateral 21/21 |
| cortical_steps_all | 1.2e-08 | soma 20/20, middle_node 6/6, collateral 6/6 |
| cortical_syn | 1.4e-08 | soma 35/35, middle_node 20/20, collateral 20/20 |
| gpe_bias | 3.2e-10 | soma 1/1 |
| gpe_dbs | 2.6e-07 | soma 25/25 |
| gpe_steps | 1.0e-09 | soma 9/9 |
| gpe_syn | 4.2e-08 | soma 11/11 |
| gpi_bias | 5.7e-09 | soma 7/7 |
| gpi_steps | 2.5e-09 | soma 11/11 |
| gpi_syn | 7.8e-08 | soma 14/14 |
| interneuron_bias | 1.3e-12 | soma 0/0 |
| interneuron_steps | 1.0e-10 | soma 11/11 |
| interneuron_syn | 5.7e-08 | soma 13/13 |
| stn_bias | 1.5e-08 | soma 14/14 |
| stn_steps | 1.1e-08 | soma 15/15 |
| stn_syn | 1.6e-08 | soma 13/13 |
| thalamic_bias | 5.6e-11 | soma 0/0 |
| thalamic_drive | 1.8e-09 | soma 0/0 |
| thalamic_rebound | 7.8e-11 | soma 0/0 |
| thalamic_steps | 1.3e-10 | soma 0/0 |
| thalamic_syn | 5.4e-10 | soma 0/0 |

float32 (`--dtype f32`, event times still float64): every spike count is identical and every spike
time is within one 0.01 ms step (7 of 25 cases shift a spike by one step); max |dv| runs from 1.2e-4
to 17.6 mV, the large values being one-step spike shifts (gpe_bias: its single spike). It doesn't
meet the 1e-3 mV bound, which was set for float64.

What the checks pinned (each a hypothesis the traces decided): the DBS vectors are read at
t_n + dt/2 as the mean of the samples at t_n and t_{n+1}; the synapses' `release()` runs in the
state update at t_{n+1}; NET_RECEIVE sees the event's own time; pSTN/pGPeA were compiled with
FARADAY = 96485.3 (hoc's 96485.309 leaves 0.1-0.5 mV). Thalamic cells never reach the 10 mV
NetCon threshold here (their spikes peak near -4 mV), in NEURON as in the twin.

### (b) The whole network, same seed: pass

Seed 0, 1.5 s from t = 0, float64 with the GPU cable kernel (`parity/net.py --pallas`).

| Pair | t_div | spikes |
|---|---|---|
| twin vs NEURON | none in 1.5 s | identical in every population (43,697 spikes, counting the middle-node and collateral sources) |
| NEURON vs NEURON + 1e-10 mV | none in 1.5 s | identical |
| NEURON vs NEURON + 1e-6 mV | none in 1.5 s | identical |
| twin **float32** vs NEURON | 60.8 ms (cortical soma 9) | 1.5 s counts within 2.5 % per population (cortical soma 6568 vs 6422, STN 6112 vs 6013, GPi 4141 vs 4208); one seed, so no test |

Neither floor diverges, so the chaos floor is above 1.5 s at a 1e-6 mV kick and the float64
twin sits inside it. float32 is a different matter: rounding at ~1e-7 relative (about 1e-5 mV at
-65 mV, ten times the larger kick) flips a threshold crossing at 60.8 ms; before that its voltages
stay within 0.02-0.31 mV and its LFP within 0.75 %. float32 can't reproduce a NEURON trajectory,
so it is judged on the step (c) statistics only.

In float64, over the whole run the twin's voltages stay within 3.5e-6 mV of NEURON's (GPe; other
populations <= 6e-7 mV, five probed cells each) and its LFP within 7e-10 relative.

The network is not chaotic at these scales: event times sit on the dt grid, so a tiny voltage
difference changes nothing unless it flips a threshold crossing or the order of two events in one
step. The twin first diverged at 35.2 ms (interneuron 57) while it ordered a transmitter pulse's end
before a spike arriving in the same step; NEURON orders them by their exact float64 times (spike
events at its accumulated t + 1e-10, plus the delay; a pulse ends at its last spike's time + Cdur).
With those times (`synapse.deliver`) the twin no longer diverges at all.

### (c) Statistics over seeds: float64 passes, float32 fails

The amended design (dec 11): 16 seeds per side, each continuing from its own steady state. The
NEURON side has the 10 kept runs (OL and CL, seeds 0-4) and 22 new ones from ss5..ss15. All 32
finished on dec 12. The twin side is in `runs/twin-c2/{f64,f32}`. Command:
`parity/stats.py compare --twin runs/twin-c2/<dtype> --neuron runs/neuron/c --json <out>`.

| Twin | Verdict | Closest calls (90 % CI vs delta) |
|---|---|---|
| **float64** | **pass**, all 25 primary metrics | CL P: [-0.09, +0.35] vs 0.376 (diff +0.13, 9 %); CL A: [-0.036, +0.154] vs 0.178 |
| **float32** | **fail**: CL A and CL P | CL A: [+0.037, +0.215] vs 0.178 (diff +0.126, 11 %); CL P: [+0.085, +0.505] vs 0.376 (diff +0.295, 20 %) |

Two things are worth noting:
- **float32's failures are in one direction.** Under the PI controller, the float32 twin drives
  more stimulation than NEURON. The rates point the same way, though they stay inside their bounds:
  cortical soma CI [-2.3, -0.34] spikes/s and GPe [+0.85, +5.65].
- **float32's open-loop and DBS-off metrics all pass**, as in the twin-only check below.
- **float32's controller sees more beta.** Its closed-loop B_ctrl is +4.3 % (t about 1.3), so
  the PI integrates up to more stimulation. The overshoot may start in the network's beta or in the
  readout (LFP sum, filter); the mixed-precision bisection below tests each piece.
- **float64 also leans high on closed-loop P** (+8.6 %), in the same direction as float32.
  - It's about one standard error (t about 1.0, two-sided p about 0.3), and A leans +5 % at the
    same t, so chance explains it.
  - Unlike float32, float64's controller readout is slightly *lower* than NEURON's (B_ctrl
    -2.5 %, t about -0.8), so float32's readout overshoot doesn't explain it.
  - A small shared bias can't be ruled out at n = 16. The held-out set (§ Held-out set) gives an
    independent second look, which decides nothing.
- **Held-out second look (dec 14 2026, float64, seeds 16–31; reported only, decides nothing):**
  all 25 metrics inside their bounds (`runs/verdict-c/heldout-f64-secondary.{txt,json}`).
  - CL P leans +4.5 % (CI [-0.155, +0.292] vs 0.382), about half the lean on seeds 0–15.
  - CL A leans +2.0 % (CI [-0.069, +0.118] vs 0.181).
  - B_ctrl leans +1.1 %, opposite in sign to seeds 0–15.
  - So the +8.6 % CL P lean on seeds 0–15 looks like chance, not a shared float64 bias.

So the twin's closed-loop results are trusted in float64 only. The Table 2 rerun is in float64, as
agreed beforehand (`studies/README.md` § Table 2 rerun plan): its float32 runs were set aside
unscored.

Secondary metrics (reported, never deciding the verdict) in float64:
- CL MSE (% of off) 0.969 vs 0.992;
- OL MSE 0.253 vs 0.231;
- beta PSD within 3 % in every condition.

The script's own beta ARV agrees with our emulation to 0.17 %.

#### Twin-only checks (before the NEURON runs; dec 10 design)

The NEURON (c) runs take ~2 h each here (0.45-0.5 simulated ms/s), longer than scruff's 60-min
test-lane cap, so they wait on a plan for slicing them. Meanwhile, the same pre-registered test with
the float64 twin standing in for NEURON (`parity/stats.py compare-twin`; 16 seeds each side, Welch
90 % CI against the same deltas):

| Twin set | vs | Verdict | Closest call |
|---|---|---|---|
| float64, 16 independent steady states | float64, 5 shared steady states | **pass** (all 25 primary metrics) | OFF B: CI [-4e-7, +4.2e-5] vs delta 4.5e-5 |
| float32, shared | float64, shared | **inconclusive**: 24 pass, CL P inconclusive | CL P: CI [-0.08, +0.38] vs delta 0.36 (diff +0.15, 10 %) |
| float32, independent | float64, independent | **pass** (all 25) | CL P: CI [-0.23, +0.21] vs delta 0.38 |

The first row is the pre-registered check of the shared-steady-state design: it doesn't move the
statistics. float32 trajectories leave float64's within ~60 ms (step (b)), so these runs are
effectively independent samples of the same process; in 49 of 50 metric tests float32 is
equivalent to float64, and the one inconclusive interval contains 0. Whether float32 passes
against NEURON is decided by the NEURON runs, by the same rules.

## Speed

One machine: RTX 3070 (8 GB, shared with the Windows desktop), Ryzen 9 5900XT (16 cores),
WSL2. `parity/speed.py`: each configuration in its own process, one 20 ms chunk (2000 steps) to
compile, then the median of timed chunks; DBS off, past the SynNoise window. "sim ms/s" is
simulated milliseconds per wall second summed over all copies. GPU runs went through scruff's
test lane with `--gpu`, one at a time.

| Copies | float64: wall per 20 ms | float64: sim ms/s | float64: peak VRAM | float32: wall per 20 ms | float32: sim ms/s | float32: peak VRAM |
|---|---|---|---|---|---|---|
| 1 | 2.36 s | 8.5 | 0.10 GB | 0.29 s | 70 | 0.10 GB |
| 12 | 3.62 s | 66 | 0.12 GB | 0.54 s | 448 | 0.11 GB |
| 64 | 5.88 s | 218 | 0.34 GB | 0.91 s | 1,408 | 0.18 GB |
| 256 | 12.6 s | 406 | 0.97 GB | 2.80 s | 1,829 | 0.53 GB |
| 512 | 27.9 s | 367 | 1.9 GB | | | |
| 1,024 | 51.2 s | 400 | 3.9 GB | 12.0 s | 1,705 | 2.1 GB |
| 1,280 (float64 max) | 62.4 s | 410 | 4.9 GB | | | |
| 2,048 | out of memory | | | 23.6 s | 1,735 | 4.2 GB |
| 2,560 (float32 max) | | | | 29.5 s | 1,735 | 5.2 GB |

Rows from 1,024 up ran with `XLA_PYTHON_CLIENT_PREALLOCATE=true`, which `speed.py` now sets.
With the pool growing on demand (scruff's `--gpu` default), steps got 25-50x slower once the pool
passed ~4 GB under WSL2 (float64 1,024 copies: 353 s per 20 ms; float32 2,048: 715 s): run big
batches with preallocation. The next sizes up (float64 1,536, float32 3,072) run out of memory on
a ~4 GB single allocation; smaller chunks would fit more copies, but throughput is flat from ~256
copies, so more copies buy breadth, not speed.

**float32 vs float64.** float32 is 8x faster for one copy and 4.5x at 256 copies. The 3070's FP64
rate is 1/64 of its FP32 rate; the gap is smaller than that because much of a step is memory
traffic and gathers, not arithmetic. float32's accuracy: see (a), (b) and (c) above.

**JAX on the CPU** (`speed.py --cpu`, XLA step, no GPU kernel, our workstation CPU under its usual load,
load average ~15): float64 17.9 sim ms/s for one copy, 12.9 for 12; float32 26.0 and 20.2. One
copy on the CPU is faster than one on the GPU (8.5); batching on the CPU doesn't help. JAX has
CPU wheels for Apple Silicon, so the twin should run there too, untested.

**NEURON, same machine.** One run of our step (b) harness (seed 0, recording probes and spikes),
under the same load: 100 ms in 164 s, 300 ms in 606 s, about 0.45-0.5 sim ms/s (setup included;
the step (c) DBS runs agree: 53 min didn't reach 3.52 s). The live 12-run Table 2 job does about
6.5 sim ms/s machine-wide (an estimate from outside this study, not measured here). Per run, the GPU twin at 256
float32 copies (7.1 sim ms/s per copy) is ~15x one NEURON run; in total throughput it's ~280x the
12-wide NEURON job. These NEURON figures were taken on a loaded machine; a quiet run would be
faster.

### Speed push, round 1 (dec 14 2026)

The cable kernel now updates the cortical state in place, skips gates that feed no current
(myelin K gates, soma Foust gates), reads precomputed table slopes, and divides once per row in
the forward sweep (README § GPU cable kernel). Measured by `parity/speed_gate.sh` (one GPU job,
`runs/speed-push/gate-1/summary.txt`), against the same script's baseline run that morning
(`runs/speed-push/before.json`):

| Copies | float64 before | float64 after | float32 before | float32 after |
|---|---|---|---|---|
| 12 | 61 | 95 | 421 | |
| 96 | 289 | 416 | 1,490 | |
| 256 | 375 | 567 (605 with 64-lane blocks) | 1,732 | 2,958 |
| 1,024 | 396 | 630 | 1,781 | |

(sim ms/s summed over copies.) At 256 copies float64, the kernel went from 9.7 s to 7.6 s of GPU
per 2000 steps and the per-step state copies from 1.8 s to 0.2 s.

**Gate: pass.** Step (b) on seed 0 (1.5 s, `--pallas`, float64): no divergence from NEURON and
identical spike counts, max |dv| 3.47e-6 mV and LFP 7.4e-10 relative, the same as before. Against
the pre-change twin step by step: rasters identical, LFP identical, voltages within 2.6e-10 mV
(cortical collaterals; every other population bit-identical). Only the one-division change alters
rounding.

### Speed push, round 2 (dec 14 2026)

What the round-1 profile (256 float64 copies, 5.3 ms of GPU per step) showed besides the cable kernel
(71%), and what we changed:

- **The "transpose" fusions are the point cells' arithmetic, not a layout problem.** The two
  `..._select_transpose_fusion` kernels (7.6% + 6.8%) and the `..._reduce_select_fusion` (5.1%) hold the
  float64 arithmetic of every point cell and synapse (STN and GP rates by formula: ~75 `exp`/`expm1`
  and ~50 divisions per step for each cell index across the five populations). XLA had merged it with
  the synapses' arrival reductions over each target's sources and the fan-in gathers (which it lays
  out as small transposes), and emitted each merged fusion as a tiled transpose or a reduction: far
  fewer threads than an elementwise fusion, about 45% of the card's float64 rate by our op count. The cable's (rows, lanes) layout plays no part. The
  step now puts an optimization barrier between the arrivals (`synapse.arrivals`) and the state machine
  (`synapse.apply`), so the cell arithmetic can fuse as plain elementwise loops. No arithmetic changes.
  Expected: those 1.03 ms per step to ~0.6 ms, about 7% faster; `FLEMING_TWIN_SPLIT=0` turns it off, and
  the gate times both.
- **The backward sweep divides once per row** for the gate time constants (-dt / tau for m and h, and n
  on the nodes, from one division and a few products), as the forward sweep already did for its pivot.
  By our count of float64 operations per row (the kernel runs near the card's float64 rate), about 5% of
  the kernel, ~4% of a step. Rounding only.
- **The GPe DBS input is built per step** instead of as an (L+1, B, N) array per chunk: 410 MB at 256
  float64 copies, half the peak memory (1.6 GB at 1,024). No arithmetic changes; no speed change expected.
- **The LFP is summed cell by cell in a fixed order** instead of as a dot. On the CPU, the same seed alone
  and in 3 or 6 copies gave LFPs 1 ulp apart (identical states): the dot's summation order depends on
  the batch's shape, and in a closed loop the LFP sets the stimulation. Rounding only.

**CPU checks against round 1 (3f643e2)** (`parity/build_ab.py`, float64, DBS on, 3 copies, 2000 steps;
`parity/speed_gate.sh --smoke`): with the XLA step every state leaf and the spikes are bit-identical and
the LFP is within 7e-16 relative (the fixed-order sum); with the kernel (Pallas interpret mode, 1000
steps) voltages are within 1.1e-12 mV and spikes identical; the cable step alone from a random state,
200 steps at 100 and 300 lanes, within 9e-13 mV; step (b)'s replay (the smoke's 5 ms, one copy, interpret
mode) within 7e-15 mV with identical rasters. `parity/batch_identity.py` passes on the CPU (1 vs 3
and 6 copies, every state leaf, LFP sample, spike bin and amplitude).

The GPU gate (`parity/speed_gate.sh`, one job) re-runs step (b) and compares against round 1 step by
step and batched with DBS, times float64 at 12-1,024 copies with a profile, sweeps the kernel's block
shape (32/1 32/2 64/1 64/2 64/4 128/2 128/4 lanes/warps; round 1 measured 605 sim ms/s at 64/2 against
567 at the default 128/4), times the step without the barrier, runs the batch-identity check on the GPU
(1, 12 and 256 copies, the Pallas kernel) and times float32. The kernel's default block shape follows
its sweep in a later commit. From `extras/fleming2020`:

    scruff --gpu -n fleming-speed-gate-2 -- bash twin/parity/speed_gate.sh twin/runs/speed-push/gate-2

**GPU gate: pass** (`runs/speed-push/gate-2/summary.txt`, dec 14).
- Step (b) on seed 0: no divergence from NEURON in 1.5 s, identical spike counts, max |dv| 3.47e-6 mV,
  as before.
- Against round 1, step (b)'s 150,000 steps: rasters identical, voltages within 6.1e-11 mV (cortical
  cells only), LFP within 8.3e-16 relative. Batched with DBS (12 copies, 4000 steps, the kernel on the
  GPU): spikes identical, state within 2.3e-10 mV, LFP within 5.9e-16.
- Batch identity on the GPU (float64, the kernel; 1, 12 and 256 copies; 50,000 steps): pass, bit for bit.

| Copies | float64 round 1 | float64 round 2 |
|---|---|---|
| 12 | 95 | 89 |
| 96 | 416 | 598 |
| 256 | 567 | 655 (709 at 64 lanes / 1-2 warps) |
| 1,024 | 630 | 621 |

(sim ms/s summed over copies, the default block shape of each round.) Without the barrier, 256 copies
ran at 623, so the barrier gives about 5 %. float32 at 256 copies: 3,143. The block sweep at 256 float64
copies: 64/1 709, 64/2 708, 32/1 666, 128/2 664, 128/4 661, 32/2 413, 64/4 412; the default is now
64 lanes / 2 warps. Profile at 256 copies (default shape): 7.8 s of GPU per 2000 steps, the kernel 75 %.

Against the morning's baseline, float64 at 256 copies went from 375 to about 709 sim ms/s (1.9x), and at
96 copies from 289 to 598 (2.1x). The Table 2 float64 chunk of seeds 16-23 (104 copies), on round 1's
code, took 9.1 h against 14.6 h for seeds 2-9 before the speed push.

### Speed push: before and after (dec 14 2026)

sim ms/s summed over copies, one 20 ms chunk timed after one to compile (`parity/speed.py`). "Before" is
the morning's baseline (`runs/speed-push/before.json`); float64 "after" is round 2 (`gate-2`, 64/2 at
256 copies); mixed is `f32+lfp64` on the round-2 code (`runs/speed-mixed/`).

| Copies | float64 before | float64 after | mixed `f32+lfp64` | float32 before |
|---|---|---|---|---|
| 12 | 61 | 89 | 554 | 421 |
| 96 | 289 | 598 | 2,500 | 1,490 |
| 256 | 375 | 709 | 2,813 | 1,732 |
| 1,024 | 396 | 621 | 2,957 | 1,781 |

Per copy at 256 copies: float64 1.5 -> 2.8 sim ms/s, mixed 11.0.

**One 16-seed Table 2 (208 copies x 136 s simulated, run as two 8-seed chunks of 104 copies):**
- float64 before: 36.3 h measured (seeds 0-15, chunks of 2, 8 and 6 seeds, dev-work pauses included);
  about 29 h in two 8-seed chunks at the old 14.6 h per chunk.
- float64 after: about 13.8 h (6.9 h measured for the 8-seed chunk of seeds 24-31).
- mixed: about 3-4 h, extrapolated from the throughput ratio at ~100 copies (4.2x float64); not run.
  The mixed spec failed its held-out judgment (§ Mixed precision), so it isn't used for results.

## Mixed precision (dec 14 2026)

float32 with chosen pieces in float64, as the fast mode for big sweeps (§ Held-out set). A spec names a
base and the pieces that differ from it, e.g. `f32+cells64+lfp64` (`fleming_twin/precision.py`;
`stats.py twin --dtype mixed:<spec>`, `speed.py --dtypes <spec>`). The pieces:

- `cable`: the cortical cells, the 137-node cable with its soma (the GPU kernel runs in either precision);
- `int`, `stn`, `gpe`, `gpi`, `thal`: the point cells, one population each (`cells` names all five, `gp`
  the two pallidal ones);
- `syn`: the synapses' state machine and release;
- `lfp`: the STN synaptic currents, their electrode weights and the fixed-order sum, so also the samples
  the controller reads;
- `input`: the membrane and SynNoise draws, the cortical bias and the DBS waveform.

Each piece keeps its state and does its arithmetic in its own precision; a value that crosses pieces is
cast once, where it's read. Event times stay float64 in every spec. `f64` and `f32` build the same step as
before: bit-identical to 1f08573 on the CPU (`parity/build_ab.py`, XLA 3 copies x 1000 steps and the Pallas
kernel in interpret mode 2 x 300, DBS on, both precisions).

Two of the suspects have no knob, because they are float64 in every spec already: the beta readout's
filter (SciPy's `filtfilt` with float64 coefficients computes in float64 whatever the samples' type) and
the PI integral (the authors' `Controllers.py`, Python floats). What float32 changes in the readout is
its input, the LFP samples: the `lfp` piece.

**Tuning uses seeds 0-15 and the float64 twin only** (§ Held-out set). `parity/mixed_bisect.sh`, one GPU
job, runs step (c)'s twin design per spec into `runs/mixed/<spec>/`, compares each run against the
float64 twin (`compare-twin` against `runs/twin-c2/f64`: the tuning criterion), compares it against
NEURON on seeds 0-15 (reported only), and times one 20 ms chunk at 256 copies. The specs, in order:
`f32`; `lfp`, `syn`, `cells` and `cable` each alone in float64; everything but the cable in float64
(the cable is 71 % of a float64 step, so a fast spec keeps it in float32); `cells` and `lfp`; and `f64`
under this code, whose distance from `twin-c2/f64` is the spread between two float64 samples. From
`extras/fleming2020`:

    scruff --gpu -n fleming-mixed-bisect -- bash twin/parity/mixed_bisect.sh

**A caution for reading it.** Pure float32 already passes the pre-registered test against the float64
twin on seeds 0-15 (CL A +0.067 [-0.007, +0.140] vs delta 0.187, CL P +0.165 [-0.014, +0.345] vs 0.408;
only CL B_ctrl leans, +7.0 % [+1.1, +12.8]). So that verdict can't separate specs: the job reports each
diff with its CI, and the `f64` row shows how far apart two float64 samples land.

**Freeze rule (written dec 14 2026, before the bisection job ran).** The frozen spec is the fastest one
that, against the float64 twin on seeds 0-15:
1. passes step (c)'s test on every metric;
2. shows no lean on the controller readout: the 90 % CIs of OL B_ctrl and CL B_ctrl both contain 0
   (B_ctrl is where float32's bias shows, +7.0 % [+1.1, +12.8]);
3. runs at least 2x as fast as the `f64` spec at 256 copies.

Specs within 5 % of each other in speed count as tied, and a tie goes to the spec with more pieces in
float64. The rule is applied once, to this job's results: no spec is added, rerun or tuned after they
are read. If no spec qualifies, nothing is frozen and float64 stays the only trusted mode. The frozen
spec and its commit then go to the held-out judgment (§ Held-out set).

**Bisection result and freeze (dec 14 2026; `runs/mixed/summary.txt`, job at a0da6ce).** Against the
float64 twin on seeds 0-15 (diff, 90 % CI; B_ctrl in % of the reference):

| Spec | CL A | CL P | CL B_ctrl | OL B_ctrl | x f64 |
|---|---|---|---|---|---|
| `f32` | +0.029 | +0.066 | +5.2 % [+0.6, +9.8] | +1.9 % | 5.26 |
| `f32+lfp64` | +0.007 | +0.019 | +2.9 % [-2.1, +7.9] | +1.9 % | 5.25 |
| `f32+syn64` | -0.062 | -0.138 | +6.3 % [+0.2, +12.4] | -4.1 % | 5.10 |
| `f32+cells64` | +0.002 | -0.010 | +4.1 % [-1.4, +9.6] | +0.2 % | 3.60 |
| `f32+cable64` | -0.007 | -0.012 | +4.9 % [+0.1, +9.6] | +1.2 % | 1.04 |
| everything but the cable | +0.014 | +0.039 | +7.2 % [+1.7, +12.6] | +0.1 % | 2.80 |
| `f32+cells64+lfp64` | -0.065 | -0.168 | +0.5 % [-5.4, +6.5] | +0.2 % | 3.30 |
| `f64` (noise floor) | +0.005 | +0.003 | +1.7 % [-3.7, +7.0] | +2.8 % | 1.00 |

Every spec passes step (c)'s test against the float64 twin. Under the freeze rule, `f32`, `f32+syn64`,
`f32+cable64` and everything-but-the-cable lean on CL B_ctrl; `f32+lfp64`, `f32+cells64` and
`f32+cells64+lfp64` qualify; the fastest is **`f32+lfp64`** (3,073 sim ms/s at 256 copies, 5.25x float64,
no tie within 5 %). Frozen: spec `f32+lfp64` at commit a0da6ce. It goes to the held-out judgment on seeds
16-31 next (`stats.py compare --held-out-final a0da6ce`).

The ranking itself is a 16-seed look and partly noise (the float64-vs-float64 row leans +1.7 % on CL
B_ctrl). What it suggests, not shows: float32's readout lean starts in the LFP sum, the one piece whose
promotion both removes most of the lean and costs nothing.

**Held-out judgment: fail** (dec 14 2026, `stats.py compare --held-out-final a0da6ce`, spec `f32+lfp64`
against NEURON on seeds 16-31; `runs/mixed-heldout/f32+lfp64/verdict.{txt,json}`). Every closed-loop
and open-loop metric passes (CL A +0.043 [-0.035, +0.120] vs 0.181; CL P +0.096 [-0.097, +0.289] vs
0.382; CL B_ctrl +0.7 %), but DBS-off beta fails: OFF B +9.3 % [+2.8, +15.7] against a bound of 15 %
(the CI excludes 0 and crosses the bound). The float64 twin's second look on the same seeds gave OFF B
+2.1 % [-4.2, +8.4]. As pre-registered, a fail keeps float64 as the only trusted mode; the mixed spec is
not used for results. The freeze rule looked at the controller readout, the lean float32 showed on
seeds 0-15; float32's network sits in a slightly stronger beta state with DBS off, which the 16-seed
twin-vs-twin search didn't flag (all specs passed OFF B against the float64 twin there).

**Decision (dec 15 2026, the maintainers):** float64 is the only mode for now; no second mixed-precision
round. Mixed precision may come back later only as a search/training mode (float32 for RL training or
sweeps that find candidates), with a scorer check that refuses float32 records for anything reported;
not built yet.

## Double-single cable (dec 15 2026)

### Pre-registration (written and committed before any of its code or runs)

**What.** The maintainers asked for a small double-single spike: the cortical cable kernel does its
arithmetic in double-single (each value an unevaluated sum of two float32s, kept exact by error-free
sums and products; about 48 significant bits against float64's 53), while its state stays float64 in
memory and every other piece of the step stays float64. The cable is 75 % of a float64 step at 256
copies (§ Speed push, round 2) and the RTX 3070 runs float32 64x faster than float64, so this is the one
piece where float64-like accuracy could come cheaper. It is a new spec, `f64+cableds`; `f64` stays the
default, and its build must stay bit-identical to before (`parity/build_ab.py` on the CPU).

**Gates, in order; the first fail stops the spike.** Every gate uses the same code, its commit recorded.
1. **Speed.** At 256 copies the `f64+cableds` step runs at least 1.5x the `f64` step, timed in the same
   job (`parity/speed.py`); 96 and 1,024 copies are reported too. Below 1.5x the spike stops here and
   seeds 32-47 stay sealed: not worth spending the reserve on.
2. **Step (b) on seed 0** against NEURON, 1.5 s, the GPU kernel: the float64 criterion (§ (b)), t_div(twin,
   NEURON) >= t_div(NEURON, NEURON + 1e-6 mV), with identical spike counts as float64 had; max |dv| and
   the step-by-step distance from the float64 twin are reported.
3. **Batch identity on the GPU** (`parity/batch_identity.py`): 1, 12 and 256 copies, 50,000 steps, every
   state leaf, LFP sample, spike bin and amplitude bit for bit.
4. **Table 2 readouts against the float64 twin, seeds 0-15.** The Table 2 design with the first pass's
   settings (`studies/selftuning.py run`, 208 copies) under `f64+cableds`, against the stored float64
   first pass (`runs/table2-f64/table2`), paired by seed. For each of the 20 numbers (MSE % and mean
   power in the 10 cells), |mean over seeds of (cableds - f64)| must be at most 1.5x that number's
   float64 seed sd (16 seeds; the table in `studies/README.md` § Gap tests). Why 1.5: two chaotic runs
   of one seed are nearly independent, so with no real effect the mean difference has an sd of about
   0.35 seed sd; 1.5 seed sd is about 4 standard errors, so a false fail on any of the 20 numbers is
   under 0.1 %, and a bias of 1.5 seed sd or more is caught. The gap tests' null flip (float64 against
   float64, seeds 0-3) is reported beside it and decides nothing.
5. **Held-out judgment, once.** Only if 1-4 pass: the commit is frozen and judged once on the reserve
   NEURON set, seeds 32-47 (§ Held-out set's design; `runs/neuron-reserve`, kept sealed for the next twin
   change). Step (c)'s twin design on seeds 32-47 (keys 1000 + s) under `f64+cableds`, then
   `stats.py compare --held-out-final <commit>`: step (c)'s test, deltas and verdict rules, n = 16 per
   side, no interim look.
   - Pass: `f64+cableds` counts as a float64-equivalent mode and may be used for reported results;
     whether it becomes the default is the maintainers' call.
   - Fail or inconclusive: the spike stops and float64 stays the only mode. Seeds 32-47 are spent; there
     is no second try on them.
6. **Secondary, decides nothing.** After the verdict in 5 is written, the float64 twin on seeds 32-47
   against the same set (`--held-out-secondary`), reported only: it tells a double-single failure apart
   from the float64 twin's own spread on these seeds.

The GPU work queues behind the gap tests (twin/studies/README.md § Gap tests), which keep the GPU first.
Development checks on the CPU (the double-single kernel against the float64 kernel step by step, in
Pallas' interpret mode) come before gate 1 and judge nothing.

### Results: gates 1-3 pass (dec 16 2026)

One GPU job at 97dbaeb (`parity/ds_gate.sh`, `runs/ds-gate/gate-1/summary.txt`).

- **Smoke.** The kernel compiles; 20 steps on the GPU are bit-identical to Pallas' interpret mode on the
  CPU; the first step is 4.6e-13 mV from the float64 kernel (gates 3.4e-15), 1.0e-9 mV after 200 steps.
- **Gate 1, speed: pass.** sim ms/s summed over copies, both specs in the same job:

  | Copies | f64 | f64+cableds | ratio |
  |---|---|---|---|
  | 96 | 525 | 935 | 1.78x |
  | 256 | 186 | 1,114 | 5.99x |
  | 1,024 | 580 | 1,022 | 1.76x |

  The pre-registered ratio at 256 copies is 5.99x, but that job's float64 time at 256 copies is an
  outlier: round 2 measured 709 sim ms/s there (§ Speed push, round 2), and this job's own 96- and
  1,024-copy rows are 525 and 580. Against round 2's 709 the ratio at 256 copies is 1.57x; the 96- and
  1,024-copy ratios are 1.78x and 1.76x. Every reading clears 1.5x; the honest figure is about 1.6-1.8x.
- **Gate 2, step (b) on seed 0: pass.** No divergence from NEURON in 1.5 s (as the float64 twin in the
  same job), spike counts identical to NEURON's and to the float64 twin's, max |dv| 3.47e-6 mV, LFP
  7.4e-10 relative. Step by step from the float64 twin over 150,000 steps: rasters identical, LFP
  identical, voltages within 9.7e-8 mV (cortical cells only).
- **Gate 3, batch identity on the GPU: pass.** 1, 12 and 256 copies, 50,000 steps, bit for bit.

Gate 4 (Table 2 against the float64 twin, seeds 0-15) runs next: `parity/ds_table2.sh` (the run) and
`parity/ds_table2.py` (the comparison, checked to give zero differences on identical inputs).

### Results: gate 4 passes; frozen for the held-out judgment (dec 17 2026)

`parity/ds_table2.sh` at f63a6ee (twin code as 97dbaeb): Table 2 under `f64+cableds` on seeds 0-15, 208
copies in one batch, 24,378 s on the GPU (6.8 h; the float64 first pass took about 13.8 h for the same
16 seeds after the speed push). Against the stored float64 first pass, paired by seed
(`runs/ds-gate/table2.gate4.txt`): every one of the 20 numbers is inside 1.5x its seed sd. The largest
relative to its bound: s3 P40 power -0.050 uW (bound 0.087), s3 self-tuning MSE +1.02 (2.72), s1 P10
MSE +1.20 (3.06); the rest are under half their bound. **Gate 4: pass.**

**Frozen:** spec `f64+cableds`, twin code at 97dbaeb. It goes to the one held-out judgment on seeds 32-47
(`parity/ds_heldout.sh`, which refuses if the twin code differs from 97dbaeb), then the float64
secondary on the same seeds.

### Results: gate 5 passes, the held-out judgment (dec 17 2026)

`parity/ds_heldout.sh` at 3eb119f (twin code as 97dbaeb, checked by the script): step (c)'s twin design
under `f64+cableds` on seeds 32-47, judged once against the reserve NEURON set
(`runs/neuron-reserve/c`) with `stats.py compare --held-out-final 97dbaeb`, n = 16 per side
(`runs/ds-gate/heldout/f64+cableds/verdict.txt`). The run took 1,059 s for 32 copies.

- **Gate 5, held-out judgment: pass.** All 25 primary metrics pass: the 90 % CI of every difference
  sits inside its delta. Closest to the bound (largest CI end / delta): OL B 0.76, OL B_ctrl 0.65,
  OFF B 0.62, CL cortical soma rate 0.62. The reported-only numbers (MSE %, beta PSD) all have CIs
  that include zero.
- **Gate 6, float64 secondary (decides nothing): pass**, 25 of 25 on the same seeds
  (`runs/ds-gate/heldout/f64/verdict.txt`, 1,237 s for 32 copies). Its closest margins are OFF B 0.62,
  CL cortical soma rate 0.61 and CL P 0.58, so on these seeds double-single sits as close to NEURON as
  the float64 twin. Its largest margin, OL B 0.76 against float64's 0.54, is within the chaos spread
  between two twins on the same seeds.

**Outcome, by the pre-registered rule:** `f64+cableds` counts as a float64-equivalent mode and may be
used for reported results. Whether it becomes the default is the maintainers' call; float64 stays the
default until they decide. The reserve set (seeds 32-47) is now spent: the next twin change needs a new
held-out set, pre-registered before it's run.

Speed (gate 1): about 1.6-1.8x float64 at 96, 256 and 1,024 copies (the 5.99x reading at 256 copies
compares against an outlier float64 time), and 1.17x on this 32-copy job.

### The study runs' default (dec 17 2026)

The maintainers made `f64+cableds` the default for study runs on dec 17 (`studies/selftuning.py`,
`studies/drive_levels.py`; `--dtype f64` gives float64). Every run records its precision, and each
study keeps one float64 spot check: the same design on a few seeds in float64 beside the double-single
run, reported and deciding nothing. The parity steps against NEURON keep float64 as their reference
(`port.float64_reference`), and `batch.Twin` itself still defaults to float64. Runs filed before the
switch (first pass, pass 2, the 4-seed gap tests) stay float64 as filed.

## Checkpoints (dec 17 2026)

A long GPU run (the Table 2 runner, `studies/selftuning.py`) checkpoints through pawtrace's store
every 30 min of wall time and resumes a stopped chunk from its newest checkpoint
(`fleming_twin/checkpoint.py`, README § Using it). The proof is pawtrace's resume-check procedure on
the runner (`parity/resume_check.py`): four lineages of the same short run, compared array by array.

- **CPU, float64** (s1 self-tuning and P10, seed 0, 1 s after the pre-roll, a save every 10 calls;
  `/tmp`, not kept): a plain run with checkpoints off; a straight run saving; a run SIGKILLed 3 s after
  its save at call 19, which resumed from call 19; a run sent SIGTERM (and, in a first round, SIGUSR1)
  after call 9, which saved after call 11, exited 75 and resumed from there. All 8 arrays of every
  lineage's `table.npz` are bit-identical to the straight run's, and `table.json` agrees but for wall
  time and the checkpoint records. **Pass.** A save of 2 copies is 2.4 MB (about 1.2 MB per copy:
  the state, the kept LFP window and the records so far) and takes 0.04 s.
- **GPU, f64+cableds**: `parity/ckpt_gpu.sh` (the checkpoint tests on the GPU, the same check with
  SIGTERM, and the size and time per save at the gap tests' 248 copies), queued behind the 16-seed gap
  sweep.

`scruff timeout` sends SIGTERM and SIGKILL 30 s later, so a stop that saves needs the current call
(about 4.7 s at 248 copies in f64+cableds) plus the save inside 30 s; the GPU job measures the save.

## Biswas & An 2024 on the twin (dec 18 2026)

The maintainers asked for the Biswas & An 2024 controller comparison (arXiv 2407.17756, §IV) on the
twin: DBS off, open loop at 2.5 mA, the on-off LIF, the dual LIF and the dual LIF with a reset
(`studies/biswas2024.py`). The scenario, controllers and measures are the core's, written from the
paper only (`adapters/scenarios/biswas2024.py`, `controllers/parkinsons/neuromorphic/lif.py`); the
twin runner imports them unchanged, as the Table 2 runner does. The NEURON reference is the plant
runner's 10 seeds (`runs/biswas2024/biswas30s-high-<controller>-s<seed>.json` in the main checkout:
current control, Z = 0.5 kOhm, the high drive 0.245 nA throughout, 30 s of control after the 2.02 s
pre-roll, `to_uV` 1000).

### Pre-registration (written and committed before any twin Biswas run)

**Seeds.**
- **NEURON development set: seeds 0-4.** Looked at before this was written (per-seed means and sds
  of the measures below, scored with the core's `measures()`). We use them to debug the twin runner.
- **NEURON held-out set: seeds 5-9.** Not looked at per seed. What we have seen of them: the pooled
  10-seed means in the brief that started this work (on-off power 97.3 % of open loop, on-off MSE
  5.5 %, dual power 50.1 %, dual SE 3.45 %/uW). They are judged once, below.
- **Twin development: seeds 0-15** (steady-state keys 1000 + s, as every twin study), double-single,
  against NEURON 0-4. Development may fix bugs in the twin runner or its scoring. It may not change
  the twin's model code, the deltas, the metrics or the test.
- **Twin judgment: seeds 100-131** (n = 32; keys 1100-1131, never run before), double-single, from a
  frozen twin commit recorded in the run (`twin_commit`). Twin seeds are independent draws of the
  same model, not matched to NEURON seeds, so fresh twin seeds keep the development looks out of the
  judgment.

**Precision.** `f64+cableds` (the study default, § The study runs' default). **Float64 spot check:**
twin seeds 100-107 in float64, the same five controllers, reported only: the same test against
NEURON 5-9, and the double-single minus float64 difference per metric, paired by seed.

**Metrics.** Per seed, the core's `measures()` over that seed's five runs (each controller normalised
by the same seed's DBS-off and open-loop runs), then compared over seeds. Primary, 19 numbers:
1. `beta_mean_uV`, the mean end-of-step beta ARV: off, open loop, on-off, dual, dual reset.
2. `amp_mean_mA`, the mean delivered current: on-off, dual, dual reset.
3. `power_pct_pulse`, power as % of open loop: on-off, dual, dual reset.
4. `mse_pct_rectified`, MSE as % of DBS off (the panels' reading): open loop, on-off, dual, dual reset.
5. `se_printed_uW_pulse`, suppression efficiency (the panels' reading): open loop, on-off, dual,
   dual reset.

Secondary, reported only: the other MSE, power and SE readings, the amplitude's min, max and number
of rises and falls, and the same test on all 10 NEURON seeds pooled.

**Test.** Step (c)'s: Delta = mean(twin) - mean(NEURON), Welch 90 % interval (`parity/stats.py
welch_ci`), equivalent when the interval is inside +-delta:
- beta: max(15 % of the NEURON mean, 5 % of the NEURON DBS-off mean) (step (c)'s B);
- current: max(15 % of the NEURON mean, 0.1 mA) (step (c)'s A);
- power % of open loop: 25 % of the NEURON mean (step (c)'s P);
- MSE % of off: max(25 % of the NEURON mean, 5 points). The floor is 5 % of DBS off's MSE, as B's
  floor is 5 % of DBS off's beta;
- SE: 25 % of the NEURON mean.

**Verdict.** Pass when all 19 are equivalent; fail when any interval excludes 0 and crosses delta;
inconclusive otherwise. Computed once, by `studies/biswas2024.py compare --held-out-final <commit>`,
which refuses NEURON seeds 5-9 without the frozen commit, refuses a twin run from another commit, and
refuses to run again once its verdict file exists.
- **Pass:** phase 2 (the gap tests, `studies/README.md` § Biswas & An 2024: gap tests) runs.
- **Fail:** no phase 2 on the twin; we report the failing metrics and stop.
- **Inconclusive:** we report every interval and wait for the maintainers' call before phase 2. No
  more NEURON seeds and no second judgment without a new pre-registration.

**What we expect** (from the development set, before any twin run). NEURON n = 5 makes the
intervals wide where seeds vary a lot. The dual LIF's power (sd 7.5 points over seeds 0-4) gives a
90 % half-width of about 7 points against a delta of 12; its SE (sd 0.54) about 0.5 against 0.9. A
twin offset smaller than delta still leaves phase 2 meaningful, since each variant there is paired
with the twin's own first pass on the same seeds.

**Speed.** The judgment batch's wall time (steady states included, 160 copies x 30 s) against
NEURON's for the same design (the plant runner took about 42 h of wall time for 5 seeds x 5
controllers).

### Run plan and development checks (dec 18 2026, before any twin Biswas number was looked at)

- **Controllers against NEURON's logs** (`biswas2024.py replay`, NEURON seeds 0-4, every controller): the
  ARV each NEURON run logged, fed through the controllers this runner builds, gives the logged command
  and delivered current at every one of the 1,500 calls, exactly (difference 0), and each controller's
  settings equal the run's. So any twin-NEURON difference comes from the plant, not the controller side.
- **Kill and resume** (`parity/resume_check.py --runner biswas2024`, CPU, float64, on-off and dual,
  seed 0, 1 s, a save every 10 calls): a run SIGKILLed after its save at call 19 resumed from 19; one
  sent SIGTERM after call 9 saved at 11, exited 75 and resumed; all 6 arrays of both, and of a run with
  checkpoints off, are bit-identical to the straight run's. **Pass.** A save of 2 copies is 2.4 MB
  and takes 0.04 s.
- **Clean-context review** of the runner: 7 findings, all fixed (the held-out guards and the runs'
  provenance; a3f6791).
- **Frozen for the judgment: a3f6791**, run from its own worktree (`.worktrees/fleming-biswas-run`,
  which also serves as `--root`), so later commits can't reach the GPU job.
- **One GPU job** (`parity/biswas_gpu.sh`), queued behind the gap sweep: the development batch (twin
  seeds 0-15), then the judgment batch (100-131), then the float64 spot check (100-107). The judgment
  batch runs before we look at the development batch, to save a second wait for the GPU. The
  judgment's compare comes only after the development look. If that look finds a bug in the runner,
  the judgment batch is discarded unread (its folder is never compared or opened), and the fix, a new
  frozen commit and a new judgment run are recorded here first.
- **Float64 on the CPU** (twin seeds 0-4, the five controllers): development only, beside the
  double-single development batch.

### Development look: float64 on the CPU (dec 18 2026)

Twin seeds 0-4 in float64 on the CPU (a3f6791's code; five 5-copy chunks, `runs/biswas-dev-f64-cpu/`,
2 threads each, 2.6-3.7 h of wall time per seed) against NEURON's development seeds 0-4, with the
pre-registered test (`compare --neuron-seeds 0-4`): **all 19 primary numbers inside their deltas**, the
widest relative to its delta being the dual LIF's power (twin 47.6 % of open loop vs NEURON 49.5 %,
90 % interval [-9.2, +5.2] points against +-12.4). The on-off LIF sits at its cap on the twin too
(100.0 % of open-loop power vs NEURON's 97.1 %; mean current 2.45 vs 2.42 mA). The dual reset's MSE
runs highest (66.3 % vs 59.8 % of off, interval [+1.0, +12.2] against +-14.9). This look found
nothing to fix in the runner. It is development only, n = 5 on each side, and decides nothing; the
double-single development batch and the judgment are the GPU job's. (Four of the chunks record
`code_changed_during_run`: documentation commits landed in this worktree, their `--root`, while they
ran; the twin code and `adapters/`, `controllers/` were unchanged.)

### Results: the twin passes on the held-out set (dec 19 2026)

`parity/biswas_gpu.sh` on a3f6791 (`runs/biswas-parity/` in the `fleming-biswas-run` worktree), RTX
3070, every stage rc 0: the development batch (twin seeds 0-15, 80 copies, 4,844 s), the judgment
batch (twin seeds 100-131, 160 copies, 6,314 s) and the float64 spot check (seeds 100-107, 40 copies,
4,354 s). Each chunk records a clean twin and `--root` at a3f6791, unchanged during its run.

**Development look first** (double-single, twin 0-15 against NEURON 0-4): all 19 primary numbers
inside their deltas, nothing to fix in the runner. Then the judgment, once.

**The judgment: pass.** Twin seeds 100-131 (`f64+cableds`) against the held-out NEURON seeds 5-9,
all 19 primary numbers equivalent (`heldout-ds/VERDICT-heldout.json`):

| number | off | open loop | on-off LIF | dual LIF | dual reset |
|---|---|---|---|---|---|
| beta, uV (twin / NEURON) | 0.2399 / 0.2394 | 0.0580 / 0.0587 | 0.0530 / 0.0536 | 0.0910 / 0.0918 | 0.194 / 0.196 |
| current, mA | | | 2.43 / 2.42 | 1.73 / 1.75 | 0.768 / 0.769 |
| power, % of open loop | | | 98.3 / 97.5 | 49.7 / 50.6 | 13.9 / 13.9 |
| MSE, % of off (rectified) | | 0.66 / 0.72 | 4.6 / 6.1 | 7.2 / 8.6 | 64.3 / 68.1 |
| SE, %/uW (printed, pulse) | | 1.09 / 1.09 | 1.02 / 1.01 | 3.46 / 3.35 | 26.6 / 26.5 |

The widest intervals relative to their deltas are the on-off and dual MSE (twin 1.5 and 1.4 points
lower, 90 % intervals [-3.1, +0.1] and [-2.9, +0.1] against +-5) and the dual reset's MSE ([-9.1,
+1.5] against +-17).

**Secondary, reported only** (each after the verdict, `--after-verdict`):
- The float64 spot check (twin 100-107) against NEURON 5-9: all 19 inside their deltas; its on-off
  and dual MSE intervals lie below 0 ([-3.8, -0.6] and [-3.7, -0.6] points), still inside +-5.
- Double-single minus float64 on the same seeds 100-107: every mean paired difference is within about
  one double-single seed sd, and the paired sd is about sqrt(2) seed sd, as for two independent
  trajectories of one distribution (the runs are chaotic over 30 s). DBS off is identical.
- The judgment batch against all 10 NEURON seeds pooled: all 19 inside their deltas.

**Speed.** The judgment batch, 32 seeds x 5 controllers x 30 s (with each seed's 6 s steady state and
the 2.02 s pre-roll), took 6,314 s on the GPU: 197 s per seed. NEURON took about 42 h of wall time for
5 seeds x 5 controllers on this machine, about 8.4 h per seed: the twin is about 150x faster per seed.
The float64 spot check took 544 s per seed at 40 copies.

The gap tests (`studies/README.md` § Biswas & An 2024: gap tests) run next, as pre-registered.
