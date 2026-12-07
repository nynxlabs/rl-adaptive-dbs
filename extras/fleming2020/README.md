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

There are two patches, which `fetch.py` applies in order after the fetch. Every default stays as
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
- **Speed:** about 0.24 s of wall time per simulated ms on a quiet nynxbox, the same at 2 kHz and
  at 10 kHz (dec 7 2026: 2.1 s of scheduled pulses took 498 s at 10 kHz and 502 s at 2 kHz, load
  about 3). On a saturated machine (load about 25, `heavy --no-queue` beside another job) the
  same script ran more than 7x slower, so pulse runs go through the normal `heavy` queue.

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
1e-12 as missing, so every ratio gate came out `None`. Since 77d6621 (our pin), zero is judged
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
| `runner.py` | steady state, DBS off/on runs, PSDs, pulse-schedule runs (runs in `.venv`) |
| `_boot.py` | seed numpy, then run one of the authors' scripts unchanged |
| `panels.py` | pawtrace entry for beta-healthy-pd (core env, stdlib only) |
| `dlep_panel.py` | pawtrace entry for the Opri 2025 DLEP panel (core env; numpy and `adapters.dlep`) |
| `patches/` | our two patches to the authors' scripts (GPL-3.0) |
| `tests/` | fast checks: imports, pin, patch, core isolation; upstream-dependent ones skip without a fetch |
