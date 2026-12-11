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

Seeds share steady states (5 for 16 seeds) because each NEURON steady state costs ~25 min on a
shared machine; by OFF the network has run 0.9 s past it, longer than the 0.1-0.4 s spike-train
decorrelation we expect, and the twin-only check above tests the design.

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

### (c) Statistics over seeds: twin-only checks (NEURON side pending)

The NEURON (c) runs take ~2 h each here (0.45-0.5 simulated ms/s), longer than scruff's 60-min
test-lane cap, so they wait on a plan for slicing them. Meanwhile, the same pre-registered test with
the float64 twin standing in for NEURON (`parity/stats.py compare-twin`; 16 seeds each side, Welch
90 % CI against the same deltas):

| Twin set | vs | Verdict | Closest call |
|---|---|---|---|
| float64, 16 independent steady states | float64, 5 shared steady states | **pass** (all 26 primary metrics) | OFF B: CI [-4e-7, +4.2e-5] vs delta 4.5e-5 |
| float32, shared | float64, shared | **inconclusive**: 25 pass, CL P inconclusive | CL P: CI [-0.08, +0.38] vs delta 0.36 (diff +0.15, 10 %) |
| float32, independent | float64, independent | **pass** (all 26) | CL P: CI [-0.23, +0.21] vs delta 0.38 |

The first row is the pre-registered check of the shared-steady-state design: it doesn't move the
statistics. float32 trajectories leave float64's within ~60 ms (step (b)), so these runs are
effectively independent samples of the same process; in 32 of 33 metric tests float32 is
equivalent to float64, and the one inconclusive interval contains 0. Whether float32 passes
against NEURON is decided by the NEURON runs, by the same rules.
