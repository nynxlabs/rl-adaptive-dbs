# The Fleming 2020 twin: the authors' network in JAX, many copies at once on a GPU

A rewrite of the Fleming, Dunn & Lowery (2020) cortico-basal ganglia network (the authors' NEURON
model, fetched into `../.upstream/`) as pure JAX. It runs B copies of the network in lockstep, each
with its own noise, DBS amplitude and cortical drive. The payoff is batches (seed sweeps, plants x
controllers grids, RL training), not a faster single run. We trust it only as far as it matches the
NEURON model: see [PARITY.md](PARITY.md).

GPL-3.0 like the rest of `extras/fleming2020` (it is a port of the authors' GPL-3.0 code). The core
never imports it.

## What's ported

Everything the amplitude-modulation script simulates, at NEURON's fixed step (dt = 0.01 ms) and in
NEURON's order of operations (threshold checks and event delivery at t_n, currents at v_n with
electrode inputs read at t_n + dt/2, backward Euler, `cnexp` gates at v_{n+1}, synaptic `release()`
at t_{n+1}; the cell checks in PARITY.md pin each choice):

| Part | Where | Notes |
|---|---|---|
| Cortical pyramidal cell: Pospischil soma + Foust axon (AIS, 10 myelin/node pairs, collateral) | `cable.py` | 137-node unbranched cable; zero-area junction nodes folded into series resistances; segment areas as NEURON computes them |
| The collateral's `extracellular` mechanism and `xtra` stimulation | `cable.py` | xg = 1e9 makes it an activating-function term: Ve = is * rx * 1e6 mV per collateral segment |
| Interneuron, STN (Otsuka), GPe/GPi (Terman), thalamus (Rubin & Terman) | `cells.py`, `mech.py` | NMODL `TABLE`s emulated (401 points, linear interpolation, end values outside) |
| Destexhe AMPA / GABAa synapses | `synapse.py` | one of each per cell, as a state machine (weights don't add; the first arriving spike sets gmax) |
| The 11 projections, delays, weights | `network.py` | read from the authors' `*_Connections.txt`; spikes arriving in the same step go in NEURON's order |
| Striatal input | `network.py` | the authors' `Striatal_Spike_Times.npy` (read without PyNN) |
| Noise | `batch.py` | NoisyCurrentSource N(0, 0.005^2) nA per ms; SynNoise N(0, 0.2^2) nA per step during 50-250 ms; drawn on the device per copy |
| Bipolar STN LFP | `network.py` | STN AMPA + GABAa currents, the scripts' electrode distances and sigma = 0.27 S/m |
| DBS waveform, GPe entrainment | `dbs.py`, `batch.py` | the script's `generate_DBS_Signal` segments per controller call, `Vector.play(continuous)` |
| The controller loop and beta ARV | `batch.py` (`ClosedLoop`) | the script's Chebyshev filter and its padded LFP stream, so the biomarker is the script's own |

## Using it

```python
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from fleming_twin import batch

tw = batch.Twin(batch.seed_keys(range(64)), jnp.float32)   # 64 copies, t = 0
loop = batch.ClosedLoop(tw, ss_ms=6000.0)                   # the script's 6 s steady state first
obs = loop.start()                                          # runs to the first call (2.02 s after it)
while True:
    obs = loop.step(amplitudes_mA)                          # (64,): 20 ms at these amplitudes per copy
    obs["beta"], obs["lfp"], obs["rates"]                   # (64,), (64, 40), (64, 6)
```

`ClosedLoop` is the batched counterpart of `stepper.py`: one call per 20 ms, the beta ARV the script
computes at that call, the plain LFP since the previous call (2 kHz, PyNN's padding removed), the
population rates (exact NetCon crossings), and a new amplitude per copy (0..3 mA, as the script's
controllers clip). The authors' own `Controllers.py` classes work on it unchanged
(`parity/stats.py` uses them).

- **Copies:** `batch.copies(twin, idx, keys)` clones copies of a running twin (e.g. one steady state
  into several seeds) with new noise keys.
- **Chunks:** a run advances in compiled 20 ms chunks; the noise is drawn by absolute time, so how a
  run is cut doesn't change it (`tests/test_twin.py`).
- **Checkpoints:** `checkpoint.save_twin` / `save_loop` write a Twin's and a ClosedLoop's full state
  into a folder (every state leaf with the step counter, the noise keys, the bias, the host LFP and
  spike bins, the loop's call index, pending DBS segment, pulse train and history), and `load_twin` /
  `load_loop` rebuild them so the run continues bit for bit. The Table 2 runner (`studies/selftuning.py`)
  saves through pawtrace's checkpoint store every 30 min of wall time and resumes a stopped chunk from
  its newest checkpoint; SIGUSR1 or SIGTERM makes it checkpoint after the current call and exit 75
  (`checkpoint.StopRequest`), to free the GPU and resume later. `parity/resume_check.py` is the
  kill-and-resume proof (PARITY.md § Checkpoints). The Biswas & An 2024 runner (below) saves the same way.
- **Biswas & An 2024:** `studies/biswas2024.py` runs that paper's controller comparison (DBS off, open
  loop at 2.5 mA, the on-off LIF, the dual LIF and its reset reading; 30 s, current control at
  0.5 kOhm) with the core's scenario, controllers and measures imported unchanged, and scores each
  seed with the core's `measures()`. `compare` tests it against the plant runner's NEURON runs,
  `gaps` scores the gap-test variants, `replay` checks the controllers against NEURON's logs. Design,
  parity test and results: PARITY.md § Biswas & An 2024 on the twin; gap tests: studies/README.md.
- **Batch size:** a copy's run shouldn't depend on how many copies share its batch, so nothing in a
  step mixes copies, and the LFP is summed cell by cell in a fixed order rather than as a dot (whose
  summation order XLA picks per shape). `parity/batch_identity.py` checks it bit for bit on the Table 2
  path (steady state, copies, DBS off, closed loop); on the CPU it holds, on the GPU it is part of the
  round-2 gate (PARITY.md § Speed push, round 2).
- **Precision:** study runs default to `f64+cableds` (the double-single cable, below; the
  maintainers, dec 17 2026), and every run records its precision (`dtype` in each chunk's
  `table.json` and in the scored outputs). `--dtype f64` gives plain float64, and each study keeps one
  float64 spot check. `float64` stays the reference for the parity steps against NEURON (`parity/`
  tools default to it). `float32` is 4.5-8x faster on our
  RTX 3070, whose float64 rate is 1/64 of its float32 rate. float32 keeps spike counts and the
  seed statistics but not NEURON's exact trajectory (PARITY.md).
- **Kernels:** on a GPU the cortical cable runs as one Pallas (Triton) kernel per step
  (`kernels.py`), updating the state in place; elsewhere as plain JAX (`cable.step`). They agree to
  rounding in float64 (`tests/test_twin.py` checks 1e-9 mV, off a GPU with the kernel in Pallas'
  interpret mode). The kernel skips gates that feed no current (the soma row's Foust gates, the K
  gates on the myelin, where NEURON has no K channels), which keep their values; `kernels.LIVE`
  lists the rows it integrates. Each sweep divides once per row (the forward sweep's pivot; the
  backward sweep's gate time constants together), which moves float64 rounding only. The lanes per
  program and warps (`FLEMING_TWIN_BLK`, `FLEMING_TWIN_WARPS`) are settings for timing; the default
  is 64 lanes and 2 warps, the fastest in the round-2 gate's sweep (PARITY.md § Speed push, round 2). `parity/speed_gate.sh` re-runs step (b), compares against an
  earlier build, times the step, sweeps the block shape and checks batch identity, as one GPU job.
- **Double-single cable (`f64+cableds`, the study runs' default since dec 17 2026):** the same kernel with its arithmetic in
  double-single, each value a pair of float32s (about 48 significant bits), since the RTX 3070 runs
  float32 64 times faster than float64 and the cable is ~75 % of a float64 step. The state stays
  float64 in memory (split on load, rebuilt on store) and the rest of the step stays float64; each row
  does `_kernel`'s operations in the same order (`kernels._kernel_ds`). The primitives (`ds.py`) are
  error-free sums and FMA products, so every float32 operation is written so no compiler can fuse a
  product into a sum: inline PTX with `.rn` on the GPU, products as `fma(a, b, +0)` in interpret mode.
  It runs only as the kernel (`batch.Twin` takes it even off a GPU, in interpret mode, and refuses
  `kernel="xla"`). On the CPU it stays within ~5e-13 mV of the float64 kernel after one step (gates
  ~4e-15), 20-50 times float64's own rounding differences as they grow (`parity/ds_check.py`).
  It passed every pre-registered gate and the one held-out judgment against NEURON (PARITY.md §
  Double-single cable), at about 1.6-1.8x float64's throughput. Off a GPU it runs in interpret mode
  (slow), so the runners print a note there and `--dtype f64` is the faster choice.

## Environment

Its own uv project (Python 3.12, `jax[cuda12]`), separate from the model's Python 3.8 `.venv`:

    cd extras/fleming2020/twin && uv sync
    .venv/bin/python -m pytest -q tests

The long runs' job scripts (`parity/*.sh`, `studies/*_queue.sh`) ran through our job queue (on our
machine, scruff), which pauses research jobs for other work; `parity/limit.sh` uses the queue's
pause-aware timeout when it is installed and coreutils `timeout` otherwise, so the scripts run anywhere.

The parity harnesses (`neuron_ref.py`, `neuron_net.py`) run in the model's `.venv` with the authors'
code; `parity/*.py` run in the twin's environment. Commands and results: [PARITY.md](PARITY.md).

## Speed

See PARITY.md § Speed: on an RTX 3070, about 0.41 simulated s per second in float64 and
1.8 in float32 (summed over 256+ copies). Run big batches with `XLA_PYTHON_CLIENT_PREALLOCATE=true`:
under WSL2 a pool that grows on demand slows steps 25-50x past ~4 GB.
