# Tracker

What's done, what's next, and the open questions we check as we go. Paper facts live in each
paper's pawtrace spec (`.pawtrace/papers/<paper>/spec.yaml`, private), never here.

## Status

| Piece | State |
| --- | --- |
| Repo scaffold, pawtrace project, paper rights | done |
| Ravivarapu intake (arXiv 2507.06326) | spec done: 101 items (33 missing, 13 ambiguous, 3 contradicted), 7 open questions |
| Nguyen intake | 75 candidate items from the group's code and follow-up paper (9 where they disagree); waiting on a maintainer's review against ISCAS |
| Mehregan intake | waiting on a maintainer's answers to a short interview |
| Kumaravelu 2016 plant (clean-room, from the manuscript) | parked: the printed synapse strengths leave cortex and striatum silent; questions wait for the authors |
| Kumaravelu 2016 model, run privately (the authors' model through a private port we never publish; numbers only, see `LICENSES.md`) | runs: the baselines and SEA-DBS pair with it and run end to end (smoke, Dec 7 2026); open gaps below. Next on it: Zhu et al. 2021's supervisory RBF controller (not started) |
| Fleming 2020 circuit (the authors' GPL-3.0 code, linked, `extras/fleming2020/`) | in progress |
| Fleming 2020 circuit as a closed-loop `Plant` (`extras/fleming2020/plant.py`, patch 0003) | done: amplitude control every 20 ms over a pipe to the authors' script, bounded memory (~1.1 GB at 130 s), cortical drive high/low; smoke on the real model passed (seed 0) |
| Fleming, Orłowski, Lowery & Chaillet 2020 self-tuning controller (Table 2) | spec, ledger and audit done (clean room, 69 items, 8 questions for the maintainers); controller `controllers/parkinsons/baselines/self_tuning.py` and scenario runner `adapters/scenarios/fleming2020_selftuning.py` done with mock-plant tests; closed-loop plant `extras/fleming2020/plant.py` done; Table 2 runs (12 x 130 s, seed 0) running, results in a follow-up |
| Biswas & An 2024 neuromorphic LIF controllers (arXiv 2407.17756) | spec, ledger and audit done (42 items, 9 questions: 7 for the authors, 2 for the maintainers); on-off and dual LIF controllers `controllers/parkinsons/neuromorphic/lif.py`, comparison runner `adapters/scenarios/biswas2024.py`, beta ARV readout `adapters/beta_arv.py` (reproduces the PESD dataset's ARV to about 1e-4), PESD loader `adapters/datasets/pesd.py`; panels `onoff-lif`, `dual-lif` (30 s runs, seed 0: on-off 7/8 and dual 6/7 required gates; both misses are one fact, on-off isn't more efficient than open loop, because it ramps to 2.56 mA and holds there, 94% of open-loop power against the printed 81%) and `pesd-beta-arv` (passes) |
| Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 model-free iP controller on the Holgado STN-GPe rate model (HAL hal-05551494, CC BY) | paper-only stage frozen (tag `join2026-paper-only-first-pass`): plant `plants/parkinsons/holgado2010/`, controller `controllers/parkinsons/baselines/model_free_ip.py`, readout `adapters/beta_p2p.py`, panels `adapters/join2026_panels.py`; 24 of 29 text gates (seed 0; Scenario 3, the only noisy one, also on seed 1; the paper prints no result numbers). Beta suppressed and the 50 Hz gamma kept in all three scenarios; our closed loop doesn't reach the setpoint within 5 s (the F-estimator's form isn't printed: reading Eq. 2 as an 800 ms window instead gives 28/29). Figure comparisons wait for a maintainer review; questions wait for the authors |
| Other controllers on the Fleming circuit | not started: baselines and SEA-DBS can now pair with `FlemingPlant` |
| Adapter interfaces, mock plant (a test double), baselines, SEA-DBS skeleton | done: `adapters/`, `plants/mock/`, `controllers/parkinsons/baselines/`, `controllers/parkinsons/rl/sea_dbs/` (skeleton, no training) |
| Detorakis 2015 delayed neural field STN-GPe plant + proportional controller (`plants/parkinsons/detorakis2015/`, `FieldProportional`) | paper-only stage frozen (tag `pawtrace/detorakis2015/paper-only/best-effort` in .pawtrace): 25 of 31 text/table gates on two seeds; beta rhythm at ~17 Hz vs the paper's ~19; protocols B, C, D pass. Code stage, opened from the first paper-only pass (tag `pawtrace/detorakis2015/paper-only/first-pass`, 19/31 on seed 0) and frozen as `pawtrace/detorakis2015/code/informed` and `code/as-run`, same gates and seeds: code_informed (paper + gap-fills from the authors' code, commit 178b784) 21/31 on seed 0, 21/31 on seed 1; code_as_run (also the code's contradictions of the print) 27/31 and 26/31. The code's sigma-as-std Gaussian is the main difference. Author questions open: q.gaussian_form, q.code_contradictions, q.amplitude (narrowed) |
| van Albada 2009 mean-field plant (clean-room, from the arXiv postings) | built: fixed points and gains match Paper I/II; spectra match in part (`plants/parkinsons/vanalbada2009/README.md`); 16 derived Table 2 values wait on a maintainer's check against the journal table |
| Grado 2018 Bayesian adaptive dual controller | built: inner loop, GP-LCB, Nelder-Mead and DIRECT (`controllers/parkinsons/adc/`). First full runs (dec 8): sweep 5/5 after a post-hoc thermostat gate fix, regret table 7/8 (BO has the lowest asymptote, as printed; DIRECT's short time constant comes from our search bounds), spectra 2/4 (the 18 Hz plant state). The plant state waits on a maintainer review |
| Baseline paper presets, Mehregan and Nguyen controllers, RL training | not started (presets come from each paper's spec; training waits on a real plant) |

## Rules carried forward

- **A clean-room Fleming 2020 rebuild, if we ever do one,** must be written by an agent that has
  never read Fleming's code: a fresh agent whose brief lists the code (and `extras/fleming2020/`)
  as off-limits, working only from the papers and `.pawtrace/papers/fleming2020/`. That's why notes about
  the code stay out of the paper-side spec and ledger.

- **The private Kumaravelu port and the clean-room rebuild stay apart.** Any agent that has
  worked on or read the private port (its code, its adapter, its run scripts) never writes
  clean-room plant code (`plants/parkinsons/kumaravelu2016/`) or the `kumaravelu2016` spec and
  ledger, the same as for the authors' code. Results from the private route are published as
  numbers only, credited to Kumaravelu, Brocker & Grill 2016 (ModelDB 206232).

## Kumaravelu 2016, private route: open gaps

- **MATLAB parity not re-run.** The port's comparisons against the authors' MATLAB model need a
  MATLAB bridge we don't have here yet. Its DBS current still matches a MATLAB export, and its
  initial-condition draws still load, but spike-train parity hasn't been re-checked since the
  port's config and result types were rebuilt inside it.
- **Signal readout is a testbed convention.** The plant reports GPi beta power (13-35 Hz,
  multitaper over a trailing 1 s window, sampled every 2 ms) and GPi rate. Each paper's own
  readout (window, estimator, scale) comes from its spec before any run that counts, e.g.
  SEA-DBS's `obs.psd_method`, still missing. With the 1 s default window, a 60 ms SEA-DBS
  episode barely moves the signal (smoke: on throughout the evaluation episode, GPi beta power
  within 3% of a no-stimulation run on another seed), so SEA-DBS needs its own readout before any training that counts.
- **Drives that restart each step:** the model's SMC drive (thalamic Error Index) and its
  one-off cortical pulse are rebuilt from t = 0 on every integrate call, so the testbed refuses
  them until they keep their phase across steps.
- **DBS units:** amplitude is in the model's own current units (300 at 0.3 ms by default);
  no conversion to physical units yet.
- **Cost.** Stepped running takes about 8 s of wall time per simulated second on one core
  with the machine quiet and about 24 s with it loaded (Dec 7 smoke); the 1 s no-stimulation
  warmup at each reset is one long segment and costs about 3 s. How the stepped time splits
  between per-step integrator overhead and the 500 Hz signal readout isn't profiled yet;
  long trainings (SEA-DBS's 150 episodes per seed) need that first.
- **First published numbers need a maintainer's ok**, like any push of substantive results here.

## Open questions and hypotheses

Hypotheses to check against the specs, not findings. Each one is settled by a spec item, a
test, or a run, and then moved to the paper's ledger.

- **Plant settings per paper.** Each RL paper may run the 2016 plant with its own settings
  (step length, signal, spectral readout). Check each paper's reported plant behaviour from its
  spec against our plant before training anything on it.
- **Action heads.** For each controller, confirm from the spec exactly what the network outputs
  and how that becomes pulses before building it; whether the stated head trains as written is
  an open question to test early, on small runs.
- **Reward optima.** For each reward, work out on our plant which constant policy (e.g. always
  on, always off) it rewards most. A learner that only finds that policy may still be doing what
  the reward asks.
- **Seeds.** Report pass rates across seeds rather than one seed, and reserve held-out seeds
  for final runs (pawtrace preregistration).
- **One energy measure for every controller.** Sum of I²·PW per second over the pulses actually
  delivered, so baselines and RL controllers compare on the same scale.
- **Calibrated bands.** Thresholds calibrated from no-stimulation percentiles may sit where the
  stimulated biomarker never returns: on the mock plant, a 25th-75th percentile dual-threshold
  band lies above every stimulated level, so amplitude mode only ramps down. Check each plant
  before using the default percentiles, and prefer a paper's own preset when its spec has one.
- **Detorakis 2015 loop delay.** With the kernel widths read on each population's own length our
  neural field oscillates at ~17 Hz at the printed velocities, not ~19. The gap is one Euler step of
  loop delay: rounding delays down or reading the delayed term at t + dt - d gives 17.5 or 18.6 Hz.
  Hypothesis to check with the authors: how delays were turned into steps on the 60-node grid.
  In the code stage (built on the first paper-only pass, which oscillates at 15 Hz) the authors'
  grid and delay discretization (floor, read one step early) give 17 Hz; their Gaussian (sigma as a
  standard deviation, against the printed variance) gives 19 Hz and on its own makes k_c = 2
  disrupt the rhythm almost completely. Open for the authors: which Gaussian they meant
  (q.gaussian_form). The earlier delay-scaling idea (every delay x 0.65, dev.delay_scale) is no
  longer proposed; it stays a side check in the code stage (the maintainers' call, dec 9).
- **SEA-DBS gaps outside the spec.** Building the skeleton turned up three details the spec
  doesn't list yet: the order of the three gradient steps in an update, the form of a_t the
  predictive model takes, and where the action enters the critic
  (`controllers/parkinsons/rl/sea_dbs/README.md` § Gaps found). Candidates for spec items or ledger
  questions.
- **Join 2026 striatal sign.** Eq. 8b prints `+ b2 u2`; with it the Holgado model has no beta at the
  cortical input the paper says oscillates. Fleming et al. 2020 print the same model with `- b2 u2`, which
  reproduces the paper's regimes. Hypothesis to check with the authors: the plus sign is a slip.

## Exploratory seed sweeps

Pass rates across seeds, run to see how much a single-seed verdict says. These seeds are burned:
**never reserve them for a preregistration or use them to judge an adoption.** Each sweep reran
the frozen code (which reproduces the frozen records exactly), so it adds run records, not a new
snapshot. Wilson 95% intervals.

| Paper, panels | Seeds | Config | Result |
| --- | --- | --- | --- |
| Join 2026, `join-s3` | 1000-1199 | `adopted` (= `paper_only`) | all 10 gates on 1/200 seeds. `suppressed` 11/200 (6%, [3%, 10%]; beta ratio median 0.33, 5-95% 0.24-0.42, gate ≤ 0.25), `tracks_setpoint` 1/200 (median 0.21, gate ≤ 0.1), `u_not_growing` 197/200, the other 7 gates 200/200 |
| Join 2026, `join-s3` | 1000-1199 | `alt_estimator_algebraic` (Eq. 2 as an 800 ms window; a labelled sensitivity, not adopted) | all 10 gates on 89/200 (45%, [38%, 51%]). `suppressed` 159/200 (80%), `tracks_setpoint` 89/200 (45%; median 0.105, right at the 0.1 gate), the other 8 gates 200/200 |
| Detorakis 2015 paper-only best effort, `nominal`, `protB`-`protE` | 1000-1199 | `adopted` (= `paper_only`) | every gate gives the same verdict on all 200 seeds as on seeds 0 and 1 (24 of the 28 gates in these panels on every seed). Its 10 noise realizations per condition leave nothing seed-dependent at these tolerances. `detorakis-sweep` not rerun |

What it changes: Scenario 3's two misses on seed 0 are the typical outcome, not bad luck. Under the
adopted reading, Scenario 3 essentially never tracks the setpoint within 5 s. The 800 ms reading's
28/29 on seed 0 was a lucky draw for Scenario 3: across seeds it passes every gate on about half of
them, and `tracks_setpoint` sits on its threshold. Report both readings as pass rates, not as one
seed's count.

### Join 2026 Scenario 3: every reading across seeds

Each reading changes one ambiguity from `paper_only` (the `alt_*` configs in `join-s3`; the stage
note lists them). All are labelled sensitivities, never adopted, scored on seeds 1000-1199 (burned,
as above). Cells are passes out of 200 seeds with Wilson 95% intervals; `open_beta`,
`low_setpoint_drives_u_up` and `finite` pass on every seed under every reading, so they're left out.

| Reading | All 10 gates | `suppressed` | `tracks_setpoint` | `activity_kept` | `gamma_kept` | `selective` | `low_setpoint_unattainable` | `u_not_growing` | beta ratio, tracking error (medians) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `adopted` | 1 [0-3%] | 11 [3-10%] | 1 [0-3%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 197 [96-99%] | 0.33, 0.215 |
| `alt_estimator_algebraic` | 89 [38-51%] | 159 [73-85%] | 89 [38-51%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 0.22, 0.105 |
| `alt_u2_printed` | 0 [0-2%] | 0 [0-2%] | 81 [34-47%] | 200 [98-100%] | 200 [98-100%] | 199 [97-100%] | 200 [98-100%] | 138 [62-75%] | 0.95, 0.126 |
| `alt_estimator_difference` | 0 [0-2%] | 200 [98-100%] | 200 [98-100%] | 0 [0-2%] | 0 [0-2%] | 19 [6-14%] | 0 [0-2%] | 148 [68-80%] | 0.13, 0.021 |
| `alt_time_ms` | 2 [0-4%] | 15 [5-12%] | 2 [0-4%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 197 [96-99%] | 0.32, 0.212 |
| `alt_gain_center` | 1 [0-3%] | 11 [3-10%] | 1 [0-3%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 197 [96-99%] | 0.33, 0.215 |
| `alt_gain_none` | 1 [0-3%] | 11 [3-10%] | 1 [0-3%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 197 [96-99%] | 0.33, 0.215 |
| `alt_fir_1001` | 0 [0-2%] | 21 [7-16%] | 0 [0-2%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 196 [95-99%] | 0.32, 0.210 |
| `alt_fir_4001` | 2 [0-4%] | 20 [7-15%] | 2 [0-4%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 194 [94-99%] | 0.32, 0.212 |
| `alt_delay_hold` | 1 [0-3%] | 16 [5-13%] | 1 [0-3%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 199 [97-100%] | 0.33, 0.215 |
| `alt_history_fixed_point` | 1 [0-3%] | 11 [3-10%] | 1 [0-3%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 200 [98-100%] | 197 [96-99%] | 0.33, 0.214 |

- Only the 800 ms window (`alt_estimator_algebraic`) lifts Scenario 3 off the floor. Every other
  reading of the filter, solver, history or time unit stays at the adopted 0-2 of 200: those
  ambiguities don't decide this panel.
- `alt_gain_center` gives the same runs as `adopted` to the last bit: for this filter the band peak
  is the band centre (21.5 Hz is on the peak search's grid), so the two factors coincide.
- `alt_estimator_difference` (the one-sample estimate) tracks y* = 5 and cuts beta on every seed,
  but by silencing the STN: activity and the 50 Hz gamma are lost on every seed, and even the
  y* = 0.1 setpoint becomes reachable, against the paper's claim.
- `alt_u2_printed` (Eq. 8b's `+ b2 u2`) never suppresses beta (median ratio 0.95), consistent with
  the striatal-sign question already open with the authors.
