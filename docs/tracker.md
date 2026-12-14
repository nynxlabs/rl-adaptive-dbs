# Tracker

What's done, what's next, and the open questions we check as we go. Paper facts live in each
paper's pawtrace spec (`.pawtrace/papers/<paper>/spec.yaml`, private), never here.

## Status

| Piece | State |
| --- | --- |
| Repo scaffold, pawtrace project, paper rights | done |
| Ravivarapu intake (arXiv 2507.06326) | spec done: 101 items (33 missing, 13 ambiguous, 3 contradicted), 7 open questions |
| Nguyen intake | 75 candidate items from the group's code and follow-up paper (9 where they disagree); waiting on Devin's review against ISCAS |
| Mehregan intake | waiting on Devin's answers to a short interview |
| Kumaravelu 2016 plant (clean-room, from the manuscript) | parked: the printed synapse strengths leave cortex and striatum silent; questions wait for the authors |
| Fleming 2020 circuit (the authors' GPL-3.0 code, linked, `extras/fleming2020/`) | in progress |
| Fleming 2020 circuit as a closed-loop `Plant` (`extras/fleming2020/plant.py`, patch 0003) | done: amplitude control every 20 ms over a pipe to the authors' script, bounded memory (~1.1 GB at 130 s), cortical drive high/low; smoke on the real model passed (seed 0) |
| Fleming, Orłowski, Lowery & Chaillet 2020 self-tuning controller (Table 2) | spec, ledger and audit done (clean room, 69 items, 8 questions for Devin); controller `controllers/parkinsons/baselines/self_tuning.py` and scenario runner `adapters/scenarios/fleming2020_selftuning.py` done with mock-plant tests; closed-loop plant `extras/fleming2020/plant.py` done; Table 2 runs (12 x 130 s, seed 0) running, results in a follow-up |
| Biswas & An 2024 neuromorphic LIF controllers (arXiv 2407.17756) | spec, ledger and audit done (42 items, 9 questions: 7 for the authors, 2 for Devin); on-off and dual LIF controllers `controllers/parkinsons/neuromorphic/lif.py`, comparison runner `adapters/scenarios/biswas2024.py`, beta ARV readout `adapters/beta_arv.py` (reproduces the PESD dataset's ARV to about 1e-4), PESD loader `adapters/datasets/pesd.py`; panels `onoff-lif`, `dual-lif` (30 s runs, seed 0: on-off 7/8 and dual 6/7 required gates; both misses are one fact, on-off isn't more efficient than open loop, because it ramps to 2.56 mA and holds there, 94% of open-loop power against the printed 81%) and `pesd-beta-arv` (passes) |
| Join, Orłowski, Chaillet, Lowery, Mounier & Fliess 2026 model-free iP controller on the Holgado STN-GPe rate model (HAL hal-05551494, CC BY) | paper-only stage frozen (tag `join2026-paper-only-first-pass`): plant `plants/parkinsons/holgado2010/`, controller `controllers/parkinsons/baselines/model_free_ip.py`, readout `adapters/beta_p2p.py`, panels `adapters/join2026_panels.py`; 24 of 29 text gates (seed 0; Scenario 3, the only noisy one, also on seed 1; the paper prints no result numbers). Beta suppressed and the 50 Hz gamma kept in all three scenarios; our closed loop doesn't reach the setpoint within 5 s (the F-estimator's form isn't printed: reading Eq. 2 as an 800 ms window instead gives 28/29). Figure comparisons wait for Devin's review; questions wait for the authors |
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
