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
