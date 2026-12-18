# extras/fleming2020: the Fleming 2020 model, from the authors' own code (opt-in, GPL-3.0)

This module runs the cortico-basal ganglia network model of Fleming, Dunn & Lowery (2020),
*Simulation of closed-loop deep brain stimulation control schemes for suppression of
pathological beta oscillations in Parkinson's disease*, Front Neurosci 14:166
([doi:10.3389/fnins.2020.00166](https://doi.org/10.3389/fnins.2020.00166)), using the authors'
own published code.

- **Opt-in.** It's not part of the rl-adaptive-dbs core, which is Apache-2.0 and never imports it
  (`tests/test_extras_isolated.py`).
- **GPL-3.0.** Our glue here is GPL-3.0 ([LICENSE](LICENSE)), matching the authors' code.
- **Never vendored.** The authors' code is not in this repo. `install.sh` fetches it into
  `.upstream/`, which is gitignored.

## Upstream

| | |
|---|---|
| Repository | <https://github.com/John-E-Fleming/Parkinsons_Cortical_Basal_Ganglia_Network_Model> |
| Pinned commit | `ab1d9da88ce88516f57148e9957ff7a6ceb09801` (main, 2024-07-09) |
| License | GPL-3.0. Its `LICENSE` is byte-identical to <https://www.gnu.org/licenses/gpl-3.0.txt> (sha256 `3972dc97…6986`, checked on every fetch). |
| Authors | John E. Fleming, Eleanor Dunn, Madeleine M. Lowery. The code's readme asks you to cite the paper above for academic use. |

**Why this repository.** The paper's data availability statement says the code "will be made
available from the ModelDB". We don't use ModelDB (entry 262046) or any copy without a license.
This repository belongs to the first author's own GitHub account (John Fleming, University of
Oxford). Its readme calls the code the "companion to the paper", and it carries a GPL-3.0
LICENSE.

## Install

```bash
# loads the CPU for a while (solver installs and nrnivmodl); run it at low priority if you share the machine
bash extras/fleming2020/install.sh
```

`install.sh` does five things:

1. `fetch.py` clones the pinned commit into `.upstream/`, checks the commit and the LICENSE hash,
   and applies `patches/`. It records a hash of the patches it applied, so after a patch changes
   it re-applies them to a checkout already at the pin (`runner.py --check` flags the gap until then).
2. `uv sync` builds this folder's own environment, `.venv/`.
3. It copies the authors' `Updated_PyNN_Files` over the installed PyNN, as their readme says
   (step 1 of "Model Setup").
4. It runs `nrnivmodl` for PyNN's mechanisms and then for the model's `.mod` files (their step 2).
5. It runs `runner.py --check`.

This is its own uv project, not a member of the core's workspace. The authors' stack (NEURON 7.x,
PyNN 0.9.4) predates the Python 3.11 the core requires. The pins match the code's era: it was
written in April 2019 and the paper came out in March 2020.

| Package | Version | Why this version |
|---|---|---|
| Python | 3.8.20 | the newest Python with NEURON 7.8 wheels; uv-managed |
| NEURON | 7.8.2 | the oldest NEURON with Linux wheels on PyPI |
| PyNN | 0.9.4 | the release the authors' `Updated_PyNN_Files` overlay is based on. Its `neuron/` files diff the same against 0.9.3 and 0.9.4, and further from 0.9.5+. |
| neo | 0.7.2 | last before 0.8, the version PyNN 0.9.5 moved to |
| quantities, lazyarray, nrnutils | 0.12.3, 0.3.3, 0.2.0 | era releases |
| numpy, scipy | 1.17.5, 1.4.1 | era releases with Python 3.8 wheels |
| setuptools | 49.6.0 | NEURON 7.8's `nrnivmodl` wrapper imports `pkg_resources` |

`nrnutils` 0.2.0's `setup.py` imports `neuron`, so `pyproject.toml` declares it as an extra build
dependency.

## Patches

There are three patches, which `fetch.py` applies in order after the fetch. Every default stays as
the authors wrote it: without our environment variables the scripts run as published.

The first, `patches/0001-runnable-dbs-off.patch`, changes 2 files and about 15 lines:

- **Output folder** (`FLEMING_OUTPUT_DIR`). The script writes results to the absolute path
  `/Simulation_Output_Results/…` at the filesystem root, which a normal user can't write. We only
  changed the live write calls, not the ones inside commented-out blocks.
- **Controller** (`FLEMING_CONTROLLER=constant`, `FLEMING_CONSTANT_AMPLITUDE`). The script hard-codes
  the PI controller. Its own commented-out `Constant_Controller` line is how you choose a fixed
  amplitude: 0 mA gives DBS off, 2.5 mA gives open-loop DBS. That controller clips its output to
  0–3 mA, so the runner and the panel refuse amplitudes outside that range, and every run checks
  the amplitude the controller actually delivered against the one asked for.
- **Runtime** (`FLEMING_RUNTIME_MS`, default 32000) and **modulation files** (`FLEMING_BURST_TIMES`,
  `FLEMING_BURST_LEVELS`, default `burst_*_1.txt`).
- **`np.load(..., allow_pickle=True)`** for `Striatal_Spike_Times.npy`, which is a pickled object
  array. numpy ≥ 1.16.3 refuses to load it otherwise, and numpy < 1.16.3 has no Python 3.8 wheels.
  The other way out, Python 3.7, isn't available as a uv-managed Python here.

Seeding isn't a patch. The scripts never seed numpy's global RNG, but PyNN 0.9.4's
`NoisyCurrentSource` draws the cortical and interneuron membrane noise from it, so unseeded runs
differ every time. `_boot.py` seeds it (`numpy.random.seed(seed)`) and then runs the script
unchanged with `runpy`. This is our seed knob for the paper's "initial random seeds varied". The
script's own `rngseed=3695` and the connectivity files stay fixed.

The second, `patches/0002-pulse-schedule.patch`, changes only the DBS script (about 30 lines), for
protocols other than a constant 130 Hz train (the DLEP panel below):

- **LFP sampling** (`FLEMING_REC_INTERVAL_MS`, default 0.5). The recorders' interval, so the LFP can
  be sampled faster than 2 kHz. The runner only accepts multiples of the 0.01 ms step that divide
  the 20 ms controller period (`runner.check_rec_interval`). Only pulse-schedule runs may change
  it: the script designs its controller's beta filter (4th-order Chebyshev, b/a form) at the
  recording rate, and at 10 kHz that filter is numerically unstable (beta estimates around 1e59).
  Pulse runs ignore the controller, and the runner blanks their beta values.
- **Pulse schedule** (`FLEMING_PULSE_SCHEDULE`, a JSON file: pulse onsets in ms after the steady
  state, amplitude, first phase, interphase gap, second phase and its amplitude ratio). It replaces
  the controller's train with the listed pulses, built the way the script builds its own: a cathodic
  first phase on the cortical collaterals' extracellular signal, and the script's GPe copy of it
  (times -1, positive values set to 100; the second phase left out, since the script drives GPe only at 0 or 100) on the GPe neurons its amplitude table entrains (4 of 100
  at 1 mA). The controller loop still runs but never rewrites the signal. `runner.check_schedule`
  refuses pulses before the DBS grid starts (10 ms), past the run, overlapping, or off the 0.01 ms
  grid.

The third, `patches/0003-external-stepping.patch`, changes only the DBS script (about 40 lines of
hooks; the code they call is ours, in `stepper.py`). It adds two switches, both off unless their
environment variable is set (`tests/test_plant.py` executes the patch's flag lines with no variables
set and checks every new branch is gated):

- **External stepping** (`FLEMING_STEP_FDS=<in>,<out>`, `FLEMING_STEP_DRIVE0`, `FLEMING_GLUE_DIR`).
  The script's controller becomes `stepper.ExternalController`: at each 20 ms controller call it
  reports the observation on one file descriptor and waits for the next amplitude on the other
  (protocol in § Closed-loop plant). Only its interface to the script stands in for the authors'
  controller classes: `update(state_value, current_time)` returning mA, `get_label()` and the four
  history getters the script writes at the end. It can also set the cortical bias current (the
  drive level) at a controller call.
- **Bounded memory** (`FLEMING_BOUNDED_MEMORY=1`). The script builds its DBS vectors at dt
  resolution for the whole run: one for the cortical collaterals and one per GPe neuron, each with
  its own time vector, so 202 vectors of 8 bytes per 0.01 ms, about 21 GB at 130 s. With the flag
  each vector spans a 40 ms window that slides forward at every controller call (the script only
  ever writes the 20 ms segment ahead of the current time), the recordings the script never reads
  (soma voltages of the cortical, interneuron, GPe, GPi and thalamic populations) are cleared at
  every call, and the STN soma voltages it writes to one file per call are cleared without the file.
  Pulse-schedule runs (0002) need the full vectors, so the two can't be combined.

  **Same samples, different reader.** The windows hold the same samples on the dt grid as the full
  vectors, but NEURON reads them differently. `Vector.play(..., continuous=1)` on a dense vector
  advances by one queued event per sample (NEURON 7.8.2, `VecPlayContinuous`) and extrapolates from
  the last sample reached. A sliding window would break that event bookkeeping, so the windows are
  played with an empty discontinuity vector instead (no events; interpolation between the samples
  around `t`). We expected that to show as differences of about 1e-9 of the pulse amplitude at
  pulse edges, since `t` drifts slightly off the grid. In our check it didn't: a bounded run at
  2.5 mA matched the authors' unbounded 2.5 mA run sample for sample, LFP and beta ARV, for all
  360 ms until our plan changed the amplitude (§ Closed-loop plant). We haven't checked longer, so
  we don't promise bit-identity over 130 s.

The fourth, `patches/0004-checkpoints.patch`, adds two hooks to the DBS script's controller loop
(4 lines), both inert unless the run is stepped: at the top of the loop a resumed run skips the
calls it made before its checkpoint (`stepper.skip_call`, which puts the saved loop state back
before the first call after it), and at the bottom of the loop the model saves a checkpoint when
the plant asked for one (`stepper.end_of_call`). § Checkpoints.

## Running

```bash
PY=extras/fleming2020/.venv/bin/python
timeout 1800 $PY -I extras/fleming2020/runner.py steady-state --seed 0 --out runs/fleming2020/ss0
timeout 1800 $PY -I extras/fleming2020/runner.py pair --seed 0 --ss-dir runs/fleming2020/ss0 --out runs/fleming2020/seed0 --runtime-ms 4800
```

`pair` does three things:

1. It runs the authors' steady state: `run_CBG_Model_to_SS.py`, 6 s.
2. From that state it runs `run_CBG_Model_Amplitude_Modulation_Controller.py` twice, side by side:
   with a constant 0 mA controller (DBS off) and with a constant 2.5 mA controller (open-loop DBS at
   130 Hz with 60 µs pulses, both fixed in the script).
3. It writes `result.json`.

DBS starts at the first controller call, 2.02 s after the steady state. Each run gets a work folder
of symlinks to `.upstream/`. Run output goes under the repo's `runs/` (gitignored).

**Cost on our workstation.** The model is slow at the authors' `dt = 0.01 ms`:

- The 6 s steady state took **1371 s** alone, about 0.23 s of wall time per simulated ms.
- In the DBS script two runs side by side go at about 0.29 s/ms each. Four at once went at about
  0.6-0.7 s/ms each, so don't run more than one pair at a time.
- The authors' 32 s runs would take over 2 h each. With our 30 min cap per job, the panel
  default is **4.8 s** from the steady state.
- **Seeds must enter the steady state.** We first shared one steady state (seed 0) across seeds,
  so that each seed varied only the membrane noise after the warm-up. But seed 1's DBS-off and
  DBS-on LFPs came out **bit-identical** to seed 0's, even though the noise amplitudes drawn
  differ by seed. In the DBS script, after loading the steady state, the noise has no effect.
  - Our unverified guess: the overlay's `SaveState.restore(0)` replaces the event queue that
    drives the new noise vectors' discrete `Vector.play`.
  - So the panel default is now one steady state per seed (`ss_seed: null`), which costs about
    23 min extra per seed.
  - Whether the authors' `burst_level` modulation, also a discrete play, is affected the same way
    is untested.
- Memory is about 1 GB per run at 4.8 s. The DBS script builds full-length dt-resolution DBS
  vectors for every GPe cell, so memory grows with runtime.

**Beta drive.** The default, `constant`, holds the cortical bias at its beta level throughout. The
modulation signal is all zeros, as in the authors' steady-state run, which is the panel's
"constant beta drive". `bursts:<k>` uses the authors' beta-burst modulation `burst_*_<k>.txt`,
which is the closed-loop condition.

**Spectrum.** The STN LFP is the scripts' own bipolar LFP (Eq. 4), sampled at 2 kHz and labelled mV
in the code, which we convert to V. We estimate a one-sided Welch PSD with 1 s Hann segments, 50%
overlap and mean detrend. That gives 1 Hz bins from 0 to 200 Hz, in V²/Hz, over the segment from
2.1 s after the steady state (just after DBS onset at 2.02 s) to the end: 2.7 s at the 4.8 s
default, so 4 Welch segments. The same settings apply to every series and are recorded
in `result.json` and in the series metadata. The paper doesn't state its estimator.

## pawtrace panel

Entry: `extras.fleming2020.panels:beta_healthy_pd`, for the panel
`.pawtrace/papers/fleming2020/panels/beta-healthy-pd.yaml` (in our private pawtrace project). It runs in the core env and uses only the
standard library. It calls `runner.py pair --reuse` in `.venv` (run folder
`runs/fleming2020/beta-healthy-pd/seed<k>-ss<s>-<runtime>ms-constant-2.5mA/`, steady state in
`steady-state-ss<s>/`). The runner reuses a saved pair only when its `identity` matches: upstream
commit, patch hashes, `runner.py` and `_boot.py` hashes, seeds, runtime, amplitude and beta drive.
If only the PSD settings differ it re-analyses the saved `raw.npz` instead of simulating. A steady
state is reused when the commit, the boot script's hash, the seed and what the patches changed
outside the DBS scripts all match (`runner._ss_key`): the steady-state run never reads the DBS
scripts, so a patch to them doesn't cost a new 23 min steady state. (Steady states saved before
this key existed are recomputed once.)

`timeout_s` caps each simulation process (the runner passes it down). The runner starts each
simulation in its own process group and kills those groups on a timeout, an error, SIGTERM or
SIGHUP. The panel entry stops the runner (SIGTERM, then SIGKILL) if the whole pair overruns, so
nothing is left running. The runner refuses to simulate while `patches/` differs from what
`install.sh` applied, so a result is never stamped with patches it didn't run.

| Series | What |
|---|---|
| `psd_pd` | published (parkinsonian) network, DBS off, constant beta drive |
| `psd_dbs` | same network, seed, steady state and estimator, open-loop DBS at `config.dbs_on` |

Both series share one grid. `psd_healthy` is never returned: see the next section.

Config keys the entry accepts:

- `network`: must be `parkinsonian`.
- `beta_drive`: `constant` or `bursts:1`…`bursts:10` (checked before anything runs).
- `dbs_on.amplitude_mA`: 0–3 mA (the constant controller's range).
- Fixed by the scripts; any other value is refused: `dbs_on.frequency_Hz` 130,
  `dbs_on.pulse_width_us` 60, `dt_ms` 0.01, `warmup_s` 6.
- Ours: `runtime_ms` (4800), `ss_seed` (`null` = one steady state per seed, seeded with it), `psd` (overrides),
  `timeout_s`, `out`, `reuse`.

## DLEP panel (Opri et al. 2025)

Entry: `extras.fleming2020.dlep_panel:dlep_lf_vs_hf`, for the panel
`.pawtrace/papers/opri2025/panels/dlep-lf-vs-hf.yaml` (private pawtrace project). It asks whether
this circuit produces DBS-evoked local potentials (DLEP) like the ones Opri et al. (2025, J Neural
Eng) recorded in patients: larger and faster after 130 Hz bursts than after single 10 Hz pulses,
ringing at 250-530 Hz, decaying before the next 10 Hz pulse.

- **Protocol** (from the paper only; the authors released no code): a no-stimulation baseline,
  then single pulses at 10 Hz, a pause, then bursts of 11 pulses at 130 Hz with 100 ms gaps. Every
  pulse is 1 mA, 60 µs cathodic, 70 µs gap, 480 µs anodic at 1/8 amplitude (charge-balanced).
  `paper_only` plays the paper's counts (120 pulses, 30 bursts, 3 s pauses; about 23 s of
  simulation); `smoke` shortens them (20 pulses, 10 bursts, 1 s pauses; 5.9 s).
- **Run:** `dlep_panel.py` (core env) builds the schedule and calls `runner.py pulses`, which runs
  a steady state and then one DBS-script run with the schedule, the LFP sampled at 10 kHz. The
  runner writes `lfp.npz` (repeats dropped, sample 0 at the end of the steady state) and
  `result.json`; reuse needs the same identity, schedule and sampling included. Folder:
  `runs/fleming2020/opri2025-dlep/`.
- **Measures:** the core's `adapters/dlep.py` (numpy only): event-averaged LFP, a 6.7 ms
  Savitzky-Golay drift removal, RMS over 4-20 ms, frequency from the first two peaks. Events are
  each 10 Hz pulse, the last pulse of each burst, and sham events every 100 ms in the baseline.
  The circuit's LFP comes from STN synaptic currents only, so there's no stimulation artifact to
  remove. Amplitudes are in µV, reading the scripts' mV label as given; the gates only compare
  them with each other.
- **Memory:** at 10 kHz the script's other recordings (the soma voltages of every population but
  the STN, which it clears at each controller call) build up for the whole run: about 1.1 GB more
  per process for the paper's 23 s protocol. pawtrace runs seeds one after another, so that fits.
- **Speed:** about 0.24 s of wall time per simulated ms on a quiet machine, the same at 2 kHz and
  at 10 kHz (dec 7 2026: 2.1 s of scheduled pulses took 498 s at 10 kHz and 502 s at 2 kHz, load
  about 3). With the machine saturated by another job (load about 25) the same script ran more
  than 7x slower, so give long pulse runs a machine to themselves.

## Closed-loop plant (Fleming, Orłowski, Lowery & Chaillet 2020)

`plant.py` puts the circuit behind the core's `Plant` protocol (`adapters/interface.py`), so a core
controller can set the DBS amplitude every 20 ms and read the script's own biomarker back. Its first
user is the replication of the self-tuning controller paper (Fleming, Orłowski, Lowery & Chaillet
2020, Front Neurosci 14:639): three 130 s scenarios. It runs in the core environment (standard
library, numpy and `adapters.interface`); the model runs in `.venv` as one child process per
`reset`.

```python
from adapters.interface import StimCommand
from extras.fleming2020.plant import FlemingPlant

with FlemingPlant(seed=0, drive_schedule=((0.0, "low"), (10.0, "high"))) as plant:
    obs = plant.reset()                                  # t = 0 is DBS onset
    res = plant.step(0.02, StimCommand(amplitude=1.2))   # one 20 ms controller period
```

- **Construction:** `FlemingPlant(seed=0, drive_schedule=((0.0, "high"),), *, max_duration_s=130.0,
  steady_state=None, ss_root=None, out=None, bounded=True, startup_timeout_s=900.0,
  timeout_s_per_sim_ms=3.0, timeout_slack_s=120.0, ss_timeout_s=14400.0)`.
- **`reset(seed=None) -> Observation`** finds this seed's steady state
  (`runs/fleming2020/steady-states/ss<seed>`, reused when its key matches, else simulated, about
  23 min), starts the DBS script from it, and returns the observation at t = 0: the script's first
  beta ARV (computed from the 2 s before DBS onset, DBS off) and the cortical rate over those 2 s.
  The LFP of that stretch is in `plant.pre_dbs_lfp`. Time zero is the script's first controller
  call, 2.02 s after the steady state: the script fills its 2 s biomarker window first.
- **`step(duration_s, StimCommand(amplitude=…)) -> StepResult`**: `duration_s` is a whole number
  of 20 ms periods (`min_step_s = 0.02`). Each period sends one command and gets one observation
  back. `StepResult.pulses` lists the pulses the script actually wrote (onsets in s from DBS onset,
  amplitude, width measured on the 0.01 ms grid); the plant raises if the delivered amplitude isn't
  the commanded one.
- **Stimulation:** amplitude 0–3 mA (`StimLimits(amplitude=(0.0, 3.0), amplitude_units="mA")`): every
  controller the script defines clips to `MaxValue=3.0`, and its GPe entrainment table reaches all
  100 GPe neurons at 3 mA. Frequency 130 Hz and pulse width 60 µs (cathodic, monophasic) are fixed
  in the script, so commands that set them are refused.
- **Signals:**

| Name | Units | Rate | What |
|---|---|---|---|
| `beta_arv` | mV | 50 Hz | the script's biomarker at each controller call (below) |
| `lfp` | mV | 2 kHz | the bipolar STN LFP, padding samples dropped; a step from t0 holds samples at t0 + i/2000 s |
| `cortical_rate` | spikes/s | 50 Hz | mean firing rate of the 100 cortical neurons over the period (soma voltage crossing -20 mV upward, sampled at 2 kHz) |

**The biomarker** is the script's own, unchanged: at each call it takes the last 2000 ms of its LFP
stream (4000 samples at 2 kHz; the stream still holds one padding sample per 20 ms chunk), filters
it forward and backward (`filtfilt`) with a 4th-order Chebyshev type I band-pass (0.5 dB ripple,
21–29 Hz, b/a form, designed at 2 kHz), rectifies it, and averages samples [-400, -200): a 100 ms
epoch ending 100 ms before the call. Its units are the LFP's, which the script labels mV (synaptic
currents in nA over distances in m, times 1e-6). Times 1e3 it reads in µV: the script's PI
controller set point, 1.0414e-4, is then 0.104 µV, the scale of the self-tuning paper's targets
(0.05–10 µV).

**Protocol** (`stepper.py`, version 1; one JSON object per line over two pipes the plant passes as
`--fds IN,OUT` to `runner.py step`, which `exec`s the model in its place):

| Direction | Message |
|---|---|
| model → plant | `{"type": "hello", "protocol": 1, "pid", "call0_ms": 8020.0, "controller_period_ms": 20.0, "fs_hz": 2000.0, "dt_ms": 0.01, "dbs": {...}, "cortical_bias_nA": {"script", "low", "now"}, "drive", "bounded", "beta": {...}}` once, after the network is built |
| model → plant | `{"type": "obs", "k", "t_s", "sim_t_ms", "beta_arv", "lfp_mV": [...], "cortical_rate_pps", "drive", "bias_nA", "delivered": {"amplitude_mA", "onsets_s", "widths_ms", "gpe_entrained"}}` at call k (`delivered`: the period from call k-1; null at k = 0) |
| plant → model | `{"type": "cmd", "k", "amplitude_mA", "drive": "high" | "low" | null}`: the period from call k to k+1 (null keeps the drive) |
| plant → model | `{"type": "stop"}`: the model exits at once |
| model → plant | `{"type": "error", "message"}`, then exit 2 |

The model exits on its own if the pipe closes (the plant died), and `runner.py step` sets
`PR_SET_PDEATHSIG` so it is killed if the process that started it dies mid-simulation. The plant
starts it in its own process group and kills the group on an error, a timeout, `close()`, garbage
collection or interpreter exit (`weakref.finalize`).

**pawtrace entry:** `extras.fleming2020.selftuning_panel:table2(config, seed)`. It builds a
`plant_factory(drive_schedule) -> FlemingPlant` (settings under the config's `plant` key:
`steady_state_root`, `bounded`, `max_duration_s`, `work_root`, `timeout_s_per_sim_ms`) and hands it to
the core's scenario runner (`adapters.scenarios.fleming2020_selftuning.run_table2`), which owns the
scenarios, the controllers, the impedance model and the metrics.

One run per process: a 130 s run takes 8.5-17 h alone (§ Smoke results, speed and memory), so the twelve
runs of Table 2 go side by side. Side by side they share the machine's memory bandwidth, which bounds
the total: in our 12-way run each step took about 36-50 s of wall time, about 3 days per run.
`selftuning_panel.py` runs (or reuses) one scenario x controller of a panel config; `pawtrace run` then
finds every run saved under `runs/fleming2020selftuning/` and only scores them:

```bash
uv run python -m extras.fleming2020.selftuning_panel \
    --panel .pawtrace/papers/fleming2020selftuning/panels/table2.yaml --config paper_only --seed 0 --only s2:p40
```

Start all twelve as background processes of one job. Each process gets its own model folder (`…-p<pid>-<n>`), and a
per-seed lock lets only one of them check or rebuild the steady state at a time. A saved run is reused
only when its settings and the plant's `identity` match: the patches, our glue on both sides of the pipe
(`stepper.py`, `runner.py`, `_boot.py`, `plant.py`, and `fetch.py` with the upstream pin) and the memory
mode. Runs saved at an earlier version that this one reproduces exactly are accepted too:
`COMPATIBLE_IDENTITIES` in `plant.py` lists them with the evidence. So far that is fbcf3e1, the version before
checkpoints. On this version, 1 s Biswas & An runs (seed 0; off, open loop, on-off LIF) match the first 50
steps of the saved 30 s runs in all 20 per-step series, bit for bit. Checkpoints never carry over between
versions. A stopped run resumes from its newest checkpoint when started again the same way (`--fresh` starts
it over); § Checkpoints.

**Smoke tool:** `plant_smoke.py` drives the plant through a fixed amplitude and drive plan and saves
per-call records and signals:

```bash
timeout 2700 uv run python extras/fleming2020/plant_smoke.py --out runs/fleming2020/plant-smoke/s0 \
    --plan '[[0, 2.5, "high"], [0.36, 0, "high"], [0.62, 0, "low"]]' --duration 0.9
```

### Checkpoints

A 130 s run takes 8.5-17 h alone and days side by side, so it saves its state as it goes and
resumes after a stop (a killed job, a machine restart) instead of starting over. The Biswas & An
2024 runs (`biswas2024_panel.py`, 30 s each) go through the same runner and checkpoint the same
way; their controllers (open loop, the LIF controllers) save their state too. The scenario
runner (`adapters/scenarios/fleming2020_selftuning.py`, `run_scenario(..., checkpoints=…)`) does
this through pawtrace's checkpoint store (`pawtrace.checkpoint`; the pawtrace repo's
`docs/checkpoints.md`): one lane per run (`<scenario>-<controller>-s<seed>`), a checkpoint every
30 min of wall time by default (`checkpoint_every_s`, or `checkpoint_every_steps`), the newest 3
kept (`checkpoint_keep`), each committed atomically. Under `pawtrace run` they live in its store
(`runs/<paper>/<panel>/checkpoints/` in the pawtrace project); from `selftuning_panel.py` in
`<run_dir>/checkpoints/`. A finished run deletes its checkpoints and lists where it resumed in its
result's `meta.checkpoints`.

A checkpoint after step `k` holds:

- **the model process** (`plant/model/`, written by `stepper.py` at the end of controller call
  `k`, after the call's DBS segment is written and its recordings cleared, before it simulates
  on): NEURON's `SaveState` (`neuron.bin`: every section's and mechanism's state, the whole
  parameter array of mechanisms with a NET_RECEIVE block, and the event queue with spikes in
  flight on their synaptic delays), and what NEURON doesn't hold (`model.npz`, `model.json`): the
  script's three LFP streams, `next_DBS_pulse_time` and the other loop variables, the 202 sliding
  DBS window vectors, the cortical bias (an IClamp parameter, outside SaveState), the controller
  histories and the stepper's counters;
- **the plant's side** (`plant/plant.json`, `plant.npz`): call counter, stimulation state, drive
  level, per-call history, the pre-DBS LFP, and the plant identity, seed and drive schedule it
  was made with;
- **the controller** (its gain, step counter, last reading: plain JSON floats, exact) and **the
  scenario** (every logged row, the last observation, `beta` and `mu`).

**Random numbers.** The model draws all of them while it builds the network (numpy's global
RNG, seeded by `_boot.py`: the membrane-noise vectors; fixed seeds for connectivity and
weights), none while stepping; a resumed run rebuilds the network from the same seed, so it holds
the same numbers. The one draw at run time is the cells' `SynNoise` (NMODL `normrand`, NEURON's
own generator, which `SaveState` doesn't hold), and it is switched on only from 50 to 250 ms of
the steady-state build. The plant and the self-tuning controller draw none. (The mock plant's RNG
state is saved in full.)

**Resuming.** `FlemingPlant.load_checkpoint` starts the model with `runner.py step --resume`: it
builds the network as usual, loads `neuron.bin` where the script loads the steady state, skips
the calls already made, and puts the rest back before the next call. The model then re-simulates
the controller period that ended at the checkpoint (it saved before simulating it), and the plant
checks that observation against the saved one, bit for bit (beta ARV, cortical rate, delivered
pulses); a mismatch stops the run. So every resume checks itself on one period.

**Current sources are played once.** NEURON's `SaveState` stores each Vector play and record by
its place in NEURON's list of them, so that list must look the same when a checkpoint loads as
when it was saved. In the authors' PyNN overlay it doesn't: `_update_iclamp` calls `Vector.play`
for every injected noise and step source at every `run_until`, and NEURON 7.8's `Vector.play`
never drops an earlier play of the same vector, so each controller call adds about 300 play
items (the 200 membrane-noise sources and the 100 cortical-modulation IClamps), some 2 million
over a 130 s run. Only plays that exist at `finitialize` are ever started, so the added ones never
fire and the simulation is the same with or without them, but the list grows without end (memory,
and NEURON walks the whole list after every `run_until`), and `SaveState` writes the added items'
play index, which NEURON never set: restoring that is a crash or a read past the vector's end. So
stepped runs play each source once (`stepper.play_current_sources_once`) and still do the rest of
`_update_iclamp` (the amplitude reset to 0, and the `tstop` breakpoint it inserts into the step
source's times). A resume gives the step source the breakpoints the stopped run had added before
the checkpoint loads, and checks the noise sources hold the same numbers. We checked the change
bit for bit in a small PyNN model with the same overlay (noise and step sources, recorders, a
played DBS vector, a spike source; straight runs with and without the change identical, resumes
after calls 0, 1 and 3 identical to the straight run) and in the full model (§ Smoke results,
speed and memory, *Checkpoints*). `FLEMING_PLAY_EVERY_RUN=1` keeps PyNN's re-plays, for that
check; such a run can't save a checkpoint.

**Spike sources are put back in place.** The restore brings back each striatal spike source's
(PyNN's VecStim) place in its spike train, but also its pointer to the spike-time vector, which
belonged to the stopped process; the script re-plays every source right after loading the state
(as it does after the steady state), which fixes the pointer, and PyNN's VecStim takes a play as a
new train: at its next 1 ms ping it restarts at the first spike after now and queues it, next to
the pending one the restore brought back, and the train runs doubled from there. So `install.sh`
adds two accessors to PyNN's `vecstim.mod` (functions only: the mechanism's state and behaviour
are unchanged; written as a new file, since uv hardlinks installed files to its cache), a
checkpoint saves each source's place, and a resume puts it back after the re-play. A model built
without them says so when it starts, and a run that wants checkpoints stops there instead of
running for hours unable to save one. (Without that, a resumed run matched the unbroken one for two controller periods and
then drifted, about 2e-4 relative in beta ARV by the third.)

**Recorders keep their grid.** After a `SaveState` restore mid-run, 0.5 ms recorders sample at
the same times as an unbroken run, with identical values (checked in a small NEURON reproduction
with the same PyNN overlay); the one extra sample `stdinit` puts in each recorder is cleared, as
the script clears every call's recordings.

**Two thalamic values are recomputed.** `SaveState` keeps a mechanism's STATE variables only
(unless it has a NET_RECEIVE block). Two of the authors' mechanisms carry one more value from
step to step in a plain ASSIGNED variable: the thalamic sodium current's `m_inf`
(`Thalamic_I_Na_K.mod`) and the T-type calcium current's `p_inf` (`Thalamic_I_T.mod`). The state
update sets each from the new voltage (`settables(v)`) and the next step's current reads it. After
a restore they hold what `finitialize` gave them, so the first step after a resume used stale
values: the 100 thalamic cells drifted (0.25 mV after one controller period, 0.43 mV after two),
while the STN-side observations still matched bit for bit. So a resume calls each mechanism's own
`settables` with the restored voltage (`stepper.recompute_carried_assigned`), which gives the
values the unbroken run had. A test scans the authors' `.mod` files for this pattern (a value read
directly in BREAKPOINT), so a model change that adds one there fails instead of drifting, and another restores a single thalamic cell with
and without the recompute (identical to the unbroken run with it, different without). The
authors' own steady-state load has the same one-step glitch, at t = 6000 ms; we keep it, as
published, in both unbroken and resumed runs.

**Proof** (seed 0, scenario 2 with the self-tuning controller, shortened): see § Smoke results,
speed and memory, *Checkpoints*.

### Drive levels (scenario 2)

The self-tuning paper's scenario 2 switches the background beta activity between "high" (mean
cortical rate 26 spikes/s, a 26 Hz LFP peak) and "low" (14 spikes/s, a 14 Hz peak) by changing the
cortical neurons' bias current, and doesn't print the currents. The plant's two levels:

- **high:** the script's own bias, 0.245 nA (`Cortical_Neuron_Type(soma_bias_current_amp=0.245)`),
  left untouched. Its LFP peaks at 26 Hz, as in both papers.
- **low: 0.218 nA**, our calibration (`stepper.LOW_BIAS_NA`), set directly on every cortical
  neuron's soma bias `IClamp` at a controller call. It is not something the authors' code offers.

**What the code offers.** The only other cortical level in the pinned code is the beta-burst
modulation's: `burst_level_<k>.txt` holds 0 and -1, scaled by 0.02 nA and added to the bias, so
0.225 nA between bursts. (The only other bias anywhere is the commented-out `ibias=0.2575`, above
the default.) At 0.225 nA the LFP peaks at 20 Hz and our count gives 17-19 spikes/s: not the
paper's low level. We don't drive the switch through the script's `StepCurrentSource` either: it's
a discrete `Vector.play`, which PyNN re-plays at every `run_until` after the steady state is
restored, the mechanism we suspect behind the unseeded-noise quirk (§ Cost).

**Calibration.** Seed 0, per-seed steady state, DBS off, the bias set from the steady state on;
each run gives the LFP of the 2.02 s before DBS onset (Welch, 1 s Hann segments, 50% overlap) and
the cortical rate (`cortical_rate`: upward crossings of -20 mV in the soma voltage at 2 kHz,
averaged over 100 neurons):

| Bias (nA) | LFP peak, 5-40 Hz | Cortical rate (spikes/s) | Beta ARV, DBS off (mV) |
|---|---|---|---|
| 0.205 | none (a 5-8 Hz bump) | 0 (cortex silent) | 4.1e-5 |
| 0.215 | 10-11 Hz | 10.4 | 8.1e-5 |
| **0.218** | **16 Hz (15 Hz next)** | **13.0, then 13.4** | **1.02e-4** |
| 0.220 | 16 Hz (17 Hz next) | 15.1 | 6.0e-5 (0.4 s only; 1.1e-4 over 2.4 s, see below) |
| 0.225 | 20 Hz | 19.2, then 17.3 | 1.06e-4 |
| 0.245 (high) | 26 Hz | 32.7, then 33.1 | 2.58e-4 (the beta-healthy-pd pair's 0 mA run, 140 calls over 2.8 s) |

The rate is the 2 s before onset, then the 0.4 s of 20 ms steps after it. The beta ARV column is
the script's own values at the controller calls in the DBS-off stretch (21 calls over 0.4 s, so
noisy: it swings 2-5x within 0.4 s). Emulating the biomarker over the whole DBS-off stretch (the
same filter over the 2.4 s, |·| averaged away from the edges) gives 5.4e-5, 8.7e-5, 1.00e-4,
1.08e-4, 1.26e-4 and 2.89e-4 mV for the six rows (3.14e-4 for the pair's 4.8 s run, whose script
values average 2.58e-4, so the emulation reads about 20% high).

We picked **0.218 nA**: the bias where our rate count crosses 14 spikes/s (linear between 0.215 and
0.220 gives 0.2188), checked by its own run (13.0-13.4 spikes/s). Two caveats for whoever records
this as a gap fill:

- **Our rate count doesn't match the paper's at the high level.** The script's default gives a
  26 Hz LFP peak, as the paper says, but our count reads 33 spikes/s, not 26: the paper doesn't say
  how it counted (some neurons fire twice in a beta cycle by our threshold). Calibrating on the
  LFP peak instead (14 Hz) would put the low level lower: between 0.215 (10-11 Hz) and 0.218 (16
  Hz), about 0.216-0.217 nA, not simulated. Close to the cortex's threshold (silent at 0.205) the
  peak moves fast with the bias.
- **One seed, 2.4 s per level.** The levels come from seed 0's steady state only.

So the low level's DBS-off beta ARV is about **1.0e-4 mV** (0.10 µV read as µV) against
**2.6e-4 mV** (0.26 µV) at high drive. With 2.5 mA DBS the ARV falls to about 1e-5 to 2e-5 mV within
0.3-0.4 s at either level (high: 1.97e-5 at 0.28 s; low, 0.225 nA: 1.09e-5 at 0.4 s).


### Smoke results, speed and memory

Dec 7 2026, seed 0, bounded, `max_duration_s=130` (so the script allocated everything a 130 s
run needs). To compare against the beta-healthy-pd pair, this run used that pair's own steady state
(Nov 6, seed 0) rather than the per-seed one. Plan: 2.5 mA from 0 to 0.36 s, 0 mA to 0.62 s
(high drive), 0 mA at 0.225 nA (our first guess at the low level) to 0.9 s. Beta ARV in the script's units (mV; times 1e3
for µV):

| | beta ARV |
|---|---|
| DBS off, high drive: first call (2 s before DBS onset) | 2.25e-4 |
| DBS off, high drive: the beta-healthy-pd pair's 0 mA run, 140 calls over 2.8 s | mean 2.58e-4 (1.05e-4 to 3.83e-4) |
| 2.5 mA, high drive, after 0.28 s | 1.97e-5 (falls steadily from 2.45e-4 over 0.28 s) |
| 2.5 mA, high drive: the pair's 2.5 mA run, last 1 s | mean 3.64e-5 |
| DBS off again, high drive | back to 2.44e-4 0.26 s after DBS stops |

- **Delivered = commanded** at every one of the 45 calls (2.5 mA, then 0), checked by the plant on
  the segment the script wrote: 2 or 3 pulses per 20 ms period (130 Hz), 60 µs wide, 82 of 100 GPe
  neurons entrained at 2.5 mA (the script's table), none at 0 mA.
- **Same model as the authors' run:** the LFP before DBS onset and through the 360 ms at 2.5 mA
  matched the pair's unbounded 2.5 mA run sample for sample, and so did every beta ARV over that
  stretch; the first different sample comes 3 ms after our plan dropped the amplitude to 0.
- **LFP spectrum** of the 2 s before DBS onset (high drive): peak at 26 Hz.
- **Cortical rate** at high drive: 32.7 spikes/s over the 2 s before DBS onset, 33.1 over the
  DBS-off stretch (our count; per 20 ms period it swings from 0 to 57, since the cortex fires in
  beta-rhythm volleys). See § Drive levels.

**Speed.** On a shared machine (another model run and other jobs alongside), the model ran at 0.47 s of wall time per simulated ms both before DBS onset and
while stepping (2.02 s took 950 s; 0.9 s of steps took 420 s), about twice the 0.22-0.24 s/ms of
earlier runs on a quieter machine. The protocol adds nothing measurable. A 130 s scenario run is
then 2.02 + 130 s of simulation: about 8.5 h at 0.23 s/ms, about 17 h at 0.47 s/ms, plus a 23 min
steady state per new seed.

**Memory** (resident memory of the model process, `FlemingPlant.model_memory()`):

| | RSS |
|---|---|
| at DBS onset (network built, 2.02 s simulated) | 1018 MB |
| 0.2 s / 0.4 s / 0.6 s / 0.8 s after onset | 1028.1 / 1028.2 / 1028.4 / 1028.4 MB (peak 1030 MB) |

That's about 0.5 MB more per simulated second, so about 1.1 GB at 130 s. Most of the 1 GB is fixed
by the runtime the script is given: PyNN builds each of the 200 cortical and interneuron noise
sources for the whole run up front (1 ms steps, two numpy arrays and two NEURON vectors each, about
0.85 GB at 130 s). Unbounded, the same run would add the DBS vectors (202 vectors of 13 million
samples, about 21 GB, plus the temporary arrays the script builds them from) and the recordings it
keeps (six populations x 100 cells at 2 kHz, about 1.2 GB at 130 s): over 22 GB, which is why the
plant runs bounded by default.

**Checkpoints** (Dec 11 2026, seed 0, bounded; § Checkpoints):

- **Model state, step by step.** Six controller calls run straight through, with checkpoints after
  calls 2, 3 and 4; then a new process resumed from the call-2 checkpoint and saved after calls 3
  and 4. Each resumed checkpoint matched the unbroken one: the saved state of all 2800 sections
  (every node's voltage and mechanism states), `model.npz` and `model.json`, and the observations
  of calls 3, 4 and 5 bit for bit. (`neuron.bin` itself differs only in pointers NEURON writes,
  which differ between two unbroken runs too.) This check found the spike-source and
  thalamic-value problems above; both are fixed.
- **Killed and resumed** (`pawtrace resume-check` on the Table 2 panel: scenario 2, the
  self-tuning controller, `time_scale` 0.03 so 195 steps, a checkpoint every 20 steps): one run
  straight through; a second SIGKILLed (its whole process group) 3 s after its 4th checkpoint
  (step 79), mid-step; a new process resumed it from that checkpoint. The panel's series were
  identical, and so was every per-step series of the run (beta, θ, μ, delivered amplitude, drive
  and the rest, 20 series x 195 steps). The straight run took 74 min, the resumed one 11.5 min for
  its 116 steps, network build included.
- **Size and time.** A checkpoint is about 8.2 MB at step 19 and 8.5 MB at step 179: `neuron.bin`
  1.6 MB, `model.npz` 6.6-6.8 MB (mostly the 202 sliding DBS windows and the LFP streams; the
  controller histories grow it by about 1.5 KB a step), the plant's and scenario's files under
  0.2 MB. So about 18 MB at the end of a 130 s run (6500 steps), three of them kept. The model
  writes its part in 0.2 s; pawtrace's hash, fsync and rename add about 0.02 s. At the
  default of one every 30 min of wall time that is well under 0.1% of a run.

## Healthy condition: what the authors' code offers

Nothing. The pinned code has one network, the parkinsonian one:

- There's no healthy or PD flag or option anywhere.
- There's no alternate weight set, active or commented out. The synaptic weights in both run
  scripts and in the supplementary table are the raised, parkinsonian values.
- The only commented-out alternative value is a cortical bias note,
  `# Better than above (ibias=0.2575)`, which tunes firing rate, not disease state.
- "Healthy" appears in the code's world only as **healthy beta bursts**: the 100 ms bursts, versus
  600–1000 ms pathological bursts, in the `burst_level_*.txt` cortical modulation used by the
  closed-loop runs. That's a property of the drive, not a healthy network.

So `panels.beta_healthy_pd` refuses a `healthy` config.

## Results

These are from our workstation on 2026-11-06, with the panel's `paper_only` config: one steady state
(seed 0, 1371 s), then DBS off and DBS on side by side, 4.8 s each (1680 s per run). The PSDs are in V²/Hz and use the 2.7 s after DBS onset.

| | seed 0 |
|---|---|
| DBS-off beta peak (13-30 Hz max) | **26 Hz**, 9.5e-14 V²/Hz |
| largest feature in 2-150 Hz, DBS off | the 26 Hz peak |
| peak / median 5-100 Hz, DBS off | 52 |
| 22-30 Hz mean PSD, DBS on / off | **0.066** |
| DBS-on high-frequency peak | **130 Hz** |
| 128-132 Hz max, DBS on / off | 15.5 |

Seed 1 from the same seed-0 steady state was bit-identical (see "Seeds must enter the steady
state" above), so we have **one independent seed**. More seeds need their own steady states:
about 23 min plus 28 min each on our workstation.

What the paper reports, for comparison:

- DBS off has "a narrowband peak … at 25 Hz" (Results) or 26 Hz (Fig. 2H caption).
- DBS at 2.5 mA, 130 Hz suppresses that peak, and a peak appears at 130 Hz.
- In Fig. 2C, the normalized 22-30 Hz power at 2.5 mA is about 0.07-0.09 (the panel's by-eye
  reading).

**pawtrace.** `pawtrace run beta-healthy-pd` calls this entry and reads both series. These PSDs
are around 1e-15 to 1e-13 V²/Hz. pawtrace before 77d6621 treated any ratio denominator below
1e-12 as missing, so every ratio gate came out `None`. Since 77d6621, zero is judged
only as exact zero or relative to the values' own size, and the saved seed-0 run passes all
**6/6 required gates**.

**LFP scale.** The code computes the LFP in mV: it sums synaptic currents in nA divided by
distances in m, times 1e-6. Its PSD in **mV²/Hz** (9.5e-8 at the peak) matches the magnitude on
Fig. 2H's axis, which is labelled V²/Hz (about 6.8e-8 by eye). The V²/Hz values we return are
1e6 smaller, so the non-required `pd_peak_level_near_fig2h` gate fails on scale alone.

**Two quirks of the authors' code** that shape these numbers:

- **LFP time stretch** (`runner.drop_boundary_repeats`). The DBS script appends the LFP chunk by
  chunk at each 20 ms controller call, and each chunk repeats the previous one's last sample.
  Read raw at 2 kHz, the spectrum shifts down 2.5%: the beta peak reads 25 Hz instead of 26, and
  DBS reads 127 Hz instead of 130. The recorded DBS pulse train itself is 130.04 Hz. We drop the
  repeats before the PSD.
- **Unseeded membrane noise.** See Patches above; `_boot.py` seeds it.

## Files

| File | |
|---|---|
| `fetch.py` | clone and verify the pinned upstream into `.upstream/`, apply `patches/` |
| `install.sh` | fetch, environment, PyNN overlay, `nrnivmodl` |
| `runner.py` | steady state, DBS off/on runs, PSDs, pulse-schedule runs, `step` (runs in `.venv`) |
| `_boot.py` | seed numpy, then run one of the authors' scripts unchanged |
| `panels.py` | pawtrace entry for beta-healthy-pd (core env, stdlib only) |
| `dlep_panel.py` | pawtrace entry for the Opri 2025 DLEP panel (core env; numpy and `adapters.dlep`) |
| `stepper.py` | runs inside the model: the external controller, drive levels, sliding DBS windows (patch 0003) |
| `plant.py` | `FlemingPlant`, the circuit as a core `Plant` (core env; numpy and `adapters.interface`) |
| `selftuning_panel.py` | pawtrace entry for the self-tuning paper's Table 2 (core env; calls the core scenario runner) |
| `plant_smoke.py` | drive the plant through a fixed plan (wiring checks, calibration) |
| `patches/` | our three patches to the authors' scripts (GPL-3.0) |
| `tests/` | fast checks: imports, pin, patches, core isolation, the plant against a fake model (`fake_driver.py`); upstream-dependent ones skip without a fetch |

## Biswas & An 2024 panels (neuromorphic LIF controllers)

Entry: `extras.fleming2020.biswas2024_panel:comparison`, for the panels
`.pawtrace/papers/biswas2024/panels/onoff-lif.yaml` and `dual-lif.yaml` (private pawtrace
project). The paper (arXiv 2407.17756) runs an on-off and a dual LIF amplitude controller on this
circuit for 30 s and compares them with DBS off and open-loop DBS at 2.5 mA.

- **Thin glue:** the controllers (`controllers/parkinsons/neuromorphic/lif.py`), the runs and the
  measures (`adapters/scenarios/biswas2024.py`) are the core's, written from the paper only. This
  module hands the core runner the self-tuning entry's `FlemingPlant` factory with a 30 s run
  length and its own model folders (`runs/fleming2020/biswas2024/model/`). Runs are saved in
  `runs/biswas2024/` and reused by both panels.
- **Drive:** the constant beta level ("high", 0.245 nA). The paper doesn't say how beta varies;
  the authors' burst modulation isn't available on the stepping plant (see § Drive levels).
- **Biomarker:** the script's own beta ARV, read as uV with `to_uV = 1000`. The core's readout
  (`adapters/beta_arv.py`) computes the same biomarker from an LFP stream and reproduces the
  PESD dataset, which the paper's lab generated from this model, to about 1e-4.
- **One run per process:** each 30 s run takes hours on this model, so run the controllers side by
  side, one process each, from one background job, then let `pawtrace run` score the saved runs:

```bash
uv run python -m extras.fleming2020.biswas2024_panel \
    --panel .pawtrace/papers/biswas2024/panels/dual-lif.yaml --config paper_only --seed 0 --only onoff_lif
```

Labels: `off`, `open_loop`, `onoff_lif`, `dual_lif`, `dual_lif_reset` (the dual panel's second
reading of the decrease).
