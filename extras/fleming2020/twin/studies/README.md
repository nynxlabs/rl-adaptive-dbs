# Studies on the twin

Questions answered on the twin rather than on NEURON. Until step (c) against NEURON passes
(PARITY.md), each result is provisional; where NEURON numbers exist we put them side by side.

**Precision.** Since dec 17 2026 the study runners default to `f64+cableds` (the double-single
cable, `PARITY.md` § Double-single cable); `--dtype f64` gives float64. Every run records its
precision, and each study keeps one float64 spot check (a few seeds in float64 beside the run,
reported only). Everything below dated before dec 17 ran in float64 (or float32 where it says so),
except the 16-seed gap sweep, which ran in `f64+cableds` by its pre-registration.

Both studies below ran before the dec 11 fix (ledger `port.no_membrane_noise_after_restore`): the
twin still applied membrane noise after the steady state, which the authors' code as run doesn't.
Their numbers are kept as run; the Table 2 rerun uses the fixed twin.

## Drive levels (scenario 2's low drive), dec 11 2026

`drive_levels.py`, float64: 8 seeds (steady states with keys 1000-1007, 6 s at the script's 0.245 nA),
then the bias set from the steady state on, DBS off, 5 s. LFP spectrum: Welch, 1 s Hann segments,
50 % overlap (the plant side's method). Rate: cortical soma spikes at the NetCon threshold (10 mV),
mean over the 5 s. NEURON column: the plant side's calibration (`extras/fleming2020/README.md`
§ Drive levels on the selftuning branch; seed 0, 2.02 s, rate counted as -20 mV crossings of the
2 kHz samples).

| Bias (nA) | Twin: peak of the seed-mean spectrum, 8-40 Hz | Seeds peaking at 13-15 Hz | Twin rate (spikes/s) | NEURON peak | NEURON rate |
|---|---|---|---|---|---|
| 0.204 | 8 Hz (5-6 Hz overall) | 0/8 | 0.7 | silent at 0.205 | 0 at 0.205 |
| 0.209 | 8 Hz (5 Hz overall) | 0/8 | 4.9 | | |
| 0.210 | 13 Hz | 2/8 | 6.1 | | |
| 0.211 | 14 Hz (7 Hz overall) | 3/8 | 7.1 | | |
| 0.212 | 14 Hz (5 Hz overall) | 2/8 | 8.0 | | |
| 0.213 | 15 Hz | 5/8 | 8.9 | | |
| 0.215 | 15 Hz | 8/8 | 10.5 | 10-11 Hz | 10.4 |
| 0.216 | 16 Hz | 1/8 | 11.4 | | |
| 0.217 | 16 Hz | 0/8 | 12.3 | | |
| 0.218 | 16 Hz | 0/8 | 13.2 | 16 Hz | 13.0-13.4 |
| 0.220 | 17 Hz | 0/8 | 14.9 | 16-17 Hz | 15.1 |
| 0.225 | 20 Hz | 0/8 | 19.0 | 20 Hz | 17.3-19.2 |
| 0.245 | 26 Hz | 0/8 | 32.1 | 26 Hz | 32.7-33.1 |

- **The twin agrees with NEURON's calibration** on the rate at every shared bias (within 0.3 spikes/s
  at 0.215-0.220, inside NEURON's own two readings at 0.225 and 0.245) and on the peak at 0.218,
  0.220, 0.225 and 0.245. At 0.215 NEURON's single 2 s spectrum read 10-11 Hz where all 8 twin seeds
  read 15 Hz; one seed over 2 s is noisy near the cortex's threshold, so this needs NEURON seeds to
  settle.
- **A 14 Hz peak needs about 0.211-0.212 nA on the twin, not 0.216-0.217.** The beta-band peak
  slides from 26 Hz down to 15 Hz between 0.245 and 0.213 nA and stays consistent across seeds down
  to there; below, the rhythm breaks up (cortex at 7-8 spikes/s, low-frequency power dominates the
  spectrum, and only 2-3 of 8 seeds peak at 13-15 Hz). So the paper's two descriptions of the low
  level, 14 spikes/s and a 14 Hz peak, fall at about 0.2195 and 0.212 nA on this model, and the
  peak-calibrated level sits where the beta rhythm is barely there.
- Interpolated, not simulated: 14 spikes/s between 0.218 (13.2) and 0.220 (14.9) is about 0.2195 nA.

## Scenario 2 against NEURON's Table 2 logs, dec 11 2026

`selftuning.py run --scenarios s2 --low 0.218 --seeds 8 --duration-s 64.3` (float32, 8 seeds, low
drive 0.218 nA as Table 2 ran it, the selftuning branch's own controllers and scenario; first run as `selftuning_s2.py`, which `selftuning.py` replaced with
bitwise the same traces), scored by `compare_table2.py --scenarios s2` against the NEURON Table 2 run's
partial logs (seed 0, read-only, stopped by the maintainers' call at ~70 s) over the window both cover,
0-64.3 s. NEURON gives one value; the twin gives one per seed.

| Controller | Measure | NEURON (seed 0) | Twin, 8 seeds: mean [min, max] |
|---|---|---|---|
| off | mean ARV, low 0-10 s (uV) | 0.080 | 0.071 [0.067, 0.077] |
| off | mean ARV, high 10-40 s | 0.229 | 0.233 [0.228, 0.242] |
| off | mean ARV, low 40-64.3 s | 0.075 | 0.076 [0.073, 0.079] |
| self-tuning | MSE % of off | 31.7 | 29.8 [27.4, 32.7] |
| self-tuning | power (uW) | 10.3 | 9.8 [9.3, 10.3] |
| self-tuning | mean amplitude, high 10-40 s (mA) | 1.85 | 1.82 [1.79, 1.88] |
| P10 | MSE % of off | 47.2 | 40.8 [37.3, 48.3] |
| P10 | power (uW) | 6.05 | 5.81 [5.63, 5.99] |
| P40 | MSE % of off | 34.1 | 29.1 [26.3, 31.8] |
| P40 | power (uW) | 19.2 | 19.4 [19.1, 19.7] |

Full per-segment rows: `compare_table2.py` output (`runs/s2-vs-table2/compare.json`).

- The closed loop behaves alike: amplitudes, powers and the controlled ARV in each segment sit
  inside or at the edge of the twin's seed range, for all three controllers.
- NEURON's DBS-off run reads higher in the first 10 s (0.080 uV, above all 8 twin seeds). That
  run is the denominator of every MSE %, so it alone lifts NEURON's P10 and P40 MSE % above the
  twin's (a smaller off error makes the same controlled error a bigger percentage). One NEURON
  seed can't say whether that's chance or systematic; step (c) will.
- Not a pre-registered test, and float32; the window is half of Table 2's 130 s.

## Table 2 rerun plan (agreed dec 11 2026; sealed until step (c) has a verdict)

The paper-only score of the self-tuning paper's Table 2, frozen first pass
(`pawtrace/fleming2020selftuning/paper-only/first-pass`). The controllers and scenarios come from
the paper-only `feature/fleming2020-selftuning` checkout, and its commit is recorded in every
chunk's `table.json`. `selftuning.py` refuses a code-stage checkout.

**Runs.** `table2_queue.sh` runs float32 in one GPU job, in 2-seed chunks.
- Seeds 0-15. Each seed has its own steady state (key 1000 + s) and no membrane noise after it.
- Scenarios 1-3 with Table 2's controllers, 130 s, scenario 2's low drive 0.218 nA (the ledger
  default).
- The scenario 2 low-drive study: 0.212 and 0.2195 nA on seeds 0-3, all four controllers.

**Sealed** (the maintainers' rule, dec 11). The runs are stored, but nothing is scored until step (c)
(PARITY.md) has its verdict: no MSE or power tables, and no comparison with the paper or the NEURON
logs. The output folders carry a `SEALED` file. `selftuning.py summary` and `compare_table2.py`
refuse a sealed folder unless `--unseal` is given a `stats.py compare --json` verdict that is a
16-seed pass at the precision the chunks ran in.
- **(c) passes in float32:** unseal and score.
- **float32 fails but float64 passes:** discard these runs and rerun in float64.
- **(c) fails outright:** discard, fix the twin, rerun.

**Dec 12: float64.** Step (c) passed in float64 and failed in float32 (CL A and CL P;
PARITY.md § Results). The float32 job had finished seeds 0-9 when it was stopped. Those runs were
never scored and are set aside in `runs/table2-f32-discarded-dec12`. The same plan now runs in
float64. A 2-seed chunk took ~78 min in float32 and ~8 h in float64 (measured: 10 simulated s per
~2,140 s wall at 24 copies, 112 simulated ms/s). float64 gains throughput with batch size (PARITY.md
§ Speed), so after the first 2-seed chunk it runs seeds 2-9 and 10-15 as 8-seed chunks, and the
scenario 2 low-drive study as one 4-seed chunk (the maintainers' pick, dec 12).

**Scoring after unsealing.** Table 2's own scoring:
- every 20 ms step of 130 s;
- relative signed MSE as % of the same seed's DBS-off run (scenario 3 against scenario 1's);
- pulse power Z(t) I^2 f PW.

We report the mean, sd and range over the 16 seeds next to the paper's printed Table 2. Against
NEURON's partial Table 2 logs (seed 0) the windows are 0-52.6 s (scenarios 1 and 3) and 0-70.4 s
(scenario 2).

## Table 2 rerun results (float64, scored dec 14 2026)

Unsealed with the float64 step (c) verdict (`runs/verdict-c/f64.json`: pass, 16 seeds). 16 seeds,
130 s, Table 2's own scoring, paper-only checkout 85ccf33. Commands:
`selftuning.py summary --unseal ...` and `compare_table2.py --unseal ...`. Outputs are in
`runs/table2-f64/scores/`.

**Against the paper's printed Table 2.** Twin values are mean [min, max] over 16 seeds; the paper
prints one number per cell.

| Scenario | Controller | MSE % of off: paper | MSE % of off: twin | Power uW: paper | Power uW: twin |
|---|---|---|---|---|---|
| 1 target | self-tuning | 7.9 | 18.3 [16.6, 20.0] | 11.0 | 11.8 [11.4, 12.2] |
| 1 target | P7 | 20.6 | 50.9 [47.3, 53.4] | 6.9 | 6.2 [5.9, 6.4] |
| 1 target | P10 | 14.9 | 41.5 [37.7, 44.3] | 9.3 | 9.6 [9.4, 9.7] |
| 1 target | P26 | 18.9 | 25.2 [21.7, 28.6] | 28.2 | 17.7 [17.3, 18.0] |
| 2 beta | self-tuning | 8.6 | 29.1 [26.2, 30.7] | 17.9 | 10.3 [9.8, 10.8] |
| 2 beta | P10 | 26.6 | 40.6 [35.7, 43.7] | 6.6 | 5.9 [5.7, 6.1] |
| 2 beta | P40 | 5.0 | 28.2 [26.7, 30.6] | 34.8 | 19.4 [19.1, 19.6] |
| 3 impedance | self-tuning | 6.5 | 43.8 [39.2, 46.1] | 11.2 | 13.0 [12.6, 13.3] |
| 3 impedance | P10 | 23.0 | 62.5 [58.4, 65.1] | 6.2 | 7.2 [7.1, 7.4] |
| 3 impedance | P40 | 4.0 | 42.6 [39.6, 44.9] | 27.7 | 14.3 [14.2, 14.4] |

What carries over and what doesn't:
- **The orderings hold in every scenario, as means.**
  - Scenario 1: self-tuning has the lowest MSE.
  - Scenarios 2 and 3: P40 < self-tuning < P10 in MSE.
  - Power: low gain < self-tuning < high gain.
  - Self-tuning and P40 are close in scenarios 2 and 3, though: 29.1 vs 28.2 and 43.8 vs 42.6, with
    overlapping seed ranges.
- **The MSE values don't.** The twin's MSE is 1.3-10x the paper's, worst for the high-gain and
  self-tuning controllers in scenarios 2-3, which the paper puts at 4-9 %.
- **Power differs at high gain.** It is close at low and middle gain, but the twin's P26 and P40 use
  ~40-50 % less power than printed. Self-tuning in scenario 2 uses 10.3 uW against the printed 17.9.
- **The gap is upstream of the twin.** Over the windows NEURON's partial Table 2 logs cover (seed 0,
  below), NEURON scores like the twin. So the gap to the paper is in the paper-only reproduction
  (scenario, controller and scoring choices made from the paper's text), not the GPU port.

**Against NEURON's partial Table 2 logs** (seed 0, read-only; windows 0-52.6 s for scenarios 1 and
3, 0-70.4 s for scenario 2; `scores/vs-neuron.txt`).
- MSE and power: NEURON falls inside the twin's 16-seed range for 17 of 20 numbers. The 3
  outside, plus one near the edge:
  - Scenario 1 self-tuning power: NEURON 7.99 uW is below the twin's minimum, 8.32. The twin drives
    a little harder, in line with float64's closed-loop A lean in step (c), +5 % at t about 1.
  - Scenario 2 MSE: NEURON is above the twin's top for P10 (48.5 vs max 47.3) and P40 (36.5 vs max
    34.4), and near it for self-tuning (34.2 vs 30.4 [27.3, 35.2]).
    - The twin's DBS-off beta in 40-70 s, 0.0812 [0.0758, 0.0860], sits above NEURON's 0.0757.
    - A larger DBS-off reference lowers MSE as a % of off, which accounts for part of this.
- This is one NEURON seed against 16 and wasn't pre-registered. It's a consistency check, not a test.

**Scenario 2 low-drive study** (4 seeds). The level barely moves anything:

| Low drive | self-tuning MSE % | P10 MSE % | P40 MSE % |
|---|---|---|---|
| 0.212 nA | 29.9 | 41.6 | 28.2 |
| 0.2195 nA | 28.7 | 39.1 | 27.2 |
| 0.218 nA (16 seeds) | 29.1 | 40.6 | 28.2 |

So the drive level is not what separates scenario 2 from the paper.

**Wall time** (dev-work pauses included):
- Seeds 0-1: 9.1 h.
- Seeds 2-9: 14.6 h.
- Seeds 10-15: 12.6 h.
- Low-drive chunk: 8.6 h.
- 44.9 h in all; about 41 h unpaused.


**Seeds 16-31** (dec 14, run to keep the GPU busy; `runs/table2-f64-more/table2-s16-31.txt`). Seeds
16-23 ran on round 1 of the speed push and 24-31 on round 2 (both gated against NEURON's step (b);
`table2.seeds*.tree` records each chunk's commit). They repeat seeds 0-15 within about one seed sd:

| | ST | P7 | P10 | P26 / P40 |
|---|---|---|---|---|
| s1, seeds 0-15 / 16-31 | 18.3 / 18.0 | 50.9 / 51.3 | 41.5 / 42.8 | 25.2 / 25.7 |
| s2 | 29.1 / 28.8 | | 40.6 / 40.9 | 28.2 / 28.1 |
| s3 | 43.8 / 45.5 | | 62.5 / 63.9 | 42.6 / 43.6 |

Power agrees within 2 %. Wall time per 8-seed chunk: 14.6 h before the speed push, 9.1 h on round 1,
6.9 h on round 2.

Seeds 48-63 (dec 15, round 2 and the merged branch, which a GPU check found bit-identical to round 2 on
step (b)) change nothing: over all 32 extra seeds (`table2-s16-63.txt`) every MSE mean is within 1.1
points of seeds 0-15's and every power within 2 %. 6.7 h per 8-seed chunk.

## Reading the gap: exploratory re-scores (dec 14 2026)

These re-score the stored float64 runs (`studies/rescore.py`, output `scores/rescore.txt`). They
change none of the first-pass numbers above. Each tests one paper-only reading that could explain
the gap, ranked by a read-only review of the paper against our choices.

**Half-wave rectified error.** Eq. 10 calls its error "as used in (9)", and (9) half-wave rectifies
it. Scoring MSE on max(e, 0) instead of the signed e brings most entries much closer to the paper:

| | ST | P7 | P10 | P26 / P40 |
|---|---|---|---|---|
| s1 paper | 7.9 | 20.6 | 14.9 | 18.9 |
| s1 signed / rectified | 18.3 / 8.7 | 50.9 / 45.6 | 41.5 / 34.5 | 25.2 / 15.0 |
| s2 paper | 8.6 | | 26.6 | 5.0 |
| s2 signed / rectified | 29.1 / 15.0 | | 40.6 / 31.6 | 28.2 / 6.5 |
| s3 paper | 6.5 | | 23.0 | 4.0 |
| s3 signed / rectified | 43.8 / 40.9 | | 62.5 / 61.3 | 42.6 / 38.9 |

Low-gain P7 and P10 in scenario 1 stay 2-3x high either way. For a fixed-gain controller the power
pins its beta level, and P7's and P10's power match the paper within 3-11 %. So their numerator
matches, and the paper's DBS-off MSE would have to be about 2.5x ours (off beta about 0.37 uV
against our 0.24-0.25 uV in every segment).

**Scenario 3's amplitude bound.** We bound the commanded amplitude mu at 3 mA. Under voltage
control that is a 1.5 V cap, so the delivered current falls as the impedance rises. Self-tuning and
P40 sit at that bound in 72 % and 75 % of periods, which explains their near-equal MSE (43.8 and
42.6). The paper's P40 at 27.7 uW is above what this cap allows (18.9 uW over the scenario). The
paper gives no bound and says self-tuning "maintained the LFP beta ARV at the target level" up to
2.5 kOhm. Bounding the delivered current instead needs a rerun of scenario 3 only.

Both are second-pass candidates. Whether they enter the paper-only pass or a later one is the
maintainers' call (the freeze decision).

## Paper-only pass 2 (filed dec 15 2026)

The maintainers froze the first pass exactly as scored (tag
`pawtrace/fleming2020selftuning/paper-only/first-pass-scored`) and asked for the two readings above to
be filed together as a labelled second paper-only pass. Both are sensitivity readings: neither is
adopted, and no first-pass number or record changes. Numbers are the mean (sd) over seeds 0-15, the
headline of this pass (the frozen snapshot's headline was seed 0's; see its errata in the pawtrace
store, `stages/paper-only--first-pass-scored.errata.md`).

- **Reading 1, half-wave rectified error in the MSE**: a re-score of the first-pass runs
  (`runs/table2-f64-reading2/rectified-rescore.{txt,json}`); the table is in § Reading the gap above.
- **Reading 2, scenario 3 bounded on the delivered current**: scenario 3 rerun with the commanded mu
  bounded at 15 mA (`--mu-max-mA 15`, so it never binds) and the tissue current clipped to 0-3 mA,
  seeds 0-15 with scenario 1's DBS-off run in the same batch (64 copies, float64, 25,417 s on the GPU;
  `runs/table2-f64-reading2/s3-current-bound/`, scored by `studies/rescore.py` into
  `s3-current-bound-rescore.{txt,json}`, every copy matching `selftuning.score()` exactly).

| scenario 3 | self-tuning MSE % | power uW | P10 MSE % | power uW | P40 MSE % | power uW |
|---|---|---|---|---|---|---|
| paper | 6.5 | 11.2 | 23.0 | 6.2 | 4.0 | 27.7 |
| pass 1, signed | 43.8 (1.8) | 13.00 (0.16) | 62.5 (2.2) | 7.21 (0.11) | 42.6 (1.9) | 14.30 (0.06) |
| pass 1, rectified | 40.9 (1.7) | | 61.3 (2.2) | | 38.9 (1.9) | |
| reading 2, signed | 25.6 (1.0) | 33.37 (0.60) | 61.4 (1.7) | 7.37 (0.11) | 25.4 (1.0) | 31.36 (0.34) |
| reading 2, rectified | 19.7 (0.8) | | 60.1 (1.7) | | 19.0 (0.9) | |

With the delivered current bounded, self-tuning and P40 sit at 3 mA in 54 % and 57 % of periods (72 %
and 75 % in pass 1) and their MSE falls from about 43 % to about 25 % (19-20 % rectified), still 3-5x
the paper. P40's power, 31.4 uW, comes within 13 % of the paper's 27.7; self-tuning's rises to 33.4 uW
against the paper's 11.2, 3x. P10 rarely reaches the bound (9 %) and barely moves. So reading 2 fits
P40's power, not self-tuning's: the paper's self-tuning holds beta near target on far less current than
the twin needs at high impedance.

**Reported-only outputs** (errata item 4): each copy's four MSE forms (relative and absolute, signed and
rectified) and the envelope power reading are in the rescore json files. Envelope power is pulse power
divided by the duty cycle (130 Hz x 60 us), about 128x; G1 ruled it out against the paper's values.

**Scenario 2's low-drive sensitivity** (0.212 and 0.2195 nA, seeds 0-3, `runs/table2-f64/scores/s2-low.txt`):
§ Table 2 rerun results above; labelled sensitivity, not the headline.

## Gap tests (pre-registered dec 15 2026)

Written and committed before any number below was computed. Each test flips one paper-only reading
and records how Table 2 moves. Every variant is a labelled sensitivity record: none is adopted, and
none changes a first-pass number or file (the freeze stays the maintainers' call).

**Questions.** Free re-scores of the stored float64 runs (seeds 0-15, `studies/gaptests.py`, output
`runs/table2-f64-gaptests/`):
- G1 power formula: pulse train (first pass) vs envelope, biphasic pulses (x2), the mean current
  squared, and in scenario 3 Z held at 0.5 kOhm or the commanded mu as I_DBS.
- G2 error form in the MSE: relative/absolute x signed/half-wave rectified, and the ARV sampled at
  the step's start instead of its end. Scenario 1 self-tuning is compared with both 7.9 (Table 2)
  and 17.9 (the text's 82.1 % reduction, ledger `audit.s1_selftuning_mse`).
- G3 DBS-off reference: same-seed whole run (first pass) vs the seed-pooled off MSE, per-segment
  ratios, dropping the first segment (from both runs, or from the off run only), and scenario 3
  divided by scenario 1's off MSE on scenario 1's own targets.

Reruns, seeds 0-3, only the scenarios a flip affects (`studies/gaptests_queue.sh`):
- G4 rectification in (9b): half-wave (first pass) vs full-wave |e| as printed.
- G5 theta(0): 0 vs 10 vs 40.
- G6 theta integrator: exact vs Euler.
- G7 the controller's error: relative vs absolute (uV).
- G8 controller timing: a call every 20 ms vs every 100 ms (reading the newest ARV, or the mean of
  the period's five).
- G9 scenario 3 impedance: voltage control vs current control.
- G10 high drive: the authors' default bias (26 Hz peak, about 33 spikes/s) vs a bias at about 26
  spikes/s (0.2357 nA, interpolated from the drive-level sweep above, not simulated at that value).

**Compared.** Each variant against the first-pass reading on the same seeds, paired by seed: the
mean over seeds of (variant - first pass) for every Table 2 MSE % and power. Reruns are scored
against the first-pass DBS-off runs of the same seeds, except G10, which brings its own.

**Matters:** a variant moves a Table 2 mean by more than that number's seed sd in the first pass
(16 seeds, `scores/table2.json`):

| sd | s1 ST | P7 | P10 | P26 | s2 ST | P10 | P40 | s3 ST | P10 | P40 |
|---|---|---|---|---|---|---|---|---|---|---|
| MSE % | 0.89 | 2.02 | 2.04 | 2.04 | 1.19 | 2.30 | 1.03 | 1.81 | 2.23 | 1.93 |
| power uW | 0.227 | 0.123 | 0.105 | 0.191 | 0.279 | 0.125 | 0.135 | 0.160 | 0.108 | 0.058 |

**Closer to the paper:** a smaller |log(twin mean / paper value)|.

**Verdict per question:**
- *settled by test*: no reading matters (the choice can't explain the gap), or one reading is
  closer to the paper on every number that matters. It says what the twin shows, not what we adopt.
- *narrowed*: readings matter, and one is closer on most but not all of those numbers, or a reading
  is ruled out (farther on every number that matters).
- *authors only*: readings matter but the twin can't rank them (none is closer on more than half of
  the numbers that matter), or the question can't be tested on the twin.

**Amendment, dec 15 2026 (written before any rerun had started or any rerun number existed).** The
stored first pass ran on the twin before the speed push (rounding-level changes and the fixed-order
LFP sum, `PARITY.md` § Speed push), and a 130 s run is chaotic, so the same seed on today's code is
not the same trajectory. Pairing reruns with the stored runs would mix that drift into every flip.
So each rerun batch now carries an in-batch first-pass control: every scenario and controller a
flip touches, DBS-off runs included (12 copies per seed; 62 per seed in all, 248 for seeds 0-3).
Every variant is paired by seed with that control (same code, same batch) instead of the stored run,
and scored against the control's DBS-off runs, except where a flip changes the drive (G10), which
brings its own and is refused without them. The matters threshold, closer rule and verdicts are
unchanged. The control against the stored first pass is printed apart as a *null flip* (chaos and
code drift alone, the noise any flip sits in); it enters no verdict. The scorer also refuses a chunk
run with a variants file other than the current one, and the batch script exits with the scorer's
status.

**Second amendment, dec 15 2026 (also before any rerun had started): G11 added.** A clean-context
review of the frozen first pass noted that scenario 2's 6 s steady state runs at high drive, so the
network has only 2.02 s at low drive before t = 0 and the first low period may not have settled.
- G11 scenario 2 settling: 2.02 s at low drive before t = 0 (first pass) vs 6 s more at low drive, DBS
  off, between the steady state and the pre-roll (`settle_s`, `gaptests_settle.json`). Seeds 0-3,
  scenario 2's DBS-off run and three controllers (16 copies).
- A batch has one time axis, so G11 runs as its own batch after the main ones, with its own DBS-off
  runs, and is paired with the main batches' in-batch first-pass control (same code, same seeds;
  batch identity makes the batch it ran in irrelevant). Same matters threshold, closer rule and
  verdicts. About 5 h more GPU (extrapolated), so the job's limit goes from 20 h to 26 h.
- The runner's default path is unchanged: with no `settle_s` the pre-roll starts at 6 s as before.

### Gap tests: re-score results (G1-G3, dec 15 2026)

`gaptests.py rescore` on the float64 first pass, seeds 0-15 (`runs/table2-f64-gaptests/rescore.txt`,
`.json`; its first-pass numbers match `selftuning.score()` to 4e-15). Mean over seeds; **bold** =
matters; ↓ closer to the paper, ↑ farther.

G1, power (uW). Verdict *narrowed*: envelope, Z held at 0.5 kOhm and the commanded mu are ruled
out; the first pass is closest on 6 of 10.

| | paper | pulse (first pass) | envelope | biphasic (x2) | mean current, squared | s3: Z 0.5 | s3: commanded mu |
|---|---|---|---|---|---|---|---|
| s1 ST | 11.0 | 11.8 | **1512** ↑ | **23.6** ↑ | **7.8** ↑ | | |
| s1 P7 | 6.9 | 6.2 | **791** ↑ | **12.3** ↑ | **4.9** ↑ | | |
| s1 P10 | 9.3 | 9.6 | **1232** ↑ | **19.2** ↑ | **7.2** ↑ | | |
| s1 P26 | 28.2 | 17.7 | **2265** ↑ | **35.3** ↓ | **14.3** ↑ | | |
| s2 ST | 17.9 | 10.3 | **1319** ↑ | **20.6** ↓ | **7.0** ↑ | | |
| s2 P10 | 6.6 | 5.9 | **760** ↑ | **11.9** ↑ | **4.1** ↑ | | |
| s2 P40 | 34.8 | 19.4 | **2486** ↑ | **38.8** ↓ | **16.5** ↑ | | |
| s3 ST | 11.2 | 13.0 | **1666** ↑ | **26.0** ↑ | **15.5** ↑ | **8.0** ↑ | **81.2** ↑ |
| s3 P10 | 6.2 | 7.2 | **924** ↑ | **14.4** ↑ | **8.0** ↑ | **4.4** ↑ | **46.7** ↑ |
| s3 P40 | 27.7 | 14.3 | **1833** ↑ | **28.6** ↓ | **17.9** ↓ | **9.2** ↑ | **82.3** ↑ |

No single formula fits: the pulse reading matches the low and middle gains, and doubling it
(biphasic) matches only the high gains. Every formula scales all controllers alike, so the twin's
missing power at high gain comes from the amplitudes the closed loop sets, not from (11).

G2, the MSE's error form (MSE %). Verdict *narrowed*: the relative half-wave rectified error is
closest on 7 of 9 numbers that matter; the absolute signed error is ruled out; sampling the ARV at
the step's start moves nothing.

| | paper | relative signed (first pass) | relative rectified | absolute signed | absolute rectified |
|---|---|---|---|---|---|
| s1 ST | 7.9 | 18.3 | **8.7** ↓ | **100.8** ↑ | **11.1** ↓ |
| s1 P7 | 20.6 | 50.9 | **45.6** ↓ | **101.7** ↑ | **42.6** ↓ |
| s1 P10 | 14.9 | 41.5 | **34.5** ↓ | **102.1** ↑ | **31.8** ↓ |
| s1 P26 | 18.9 | 25.2 | **15.0** ↓ | **103.0** ↑ | **12.8** ↑ |
| s2 ST | 8.6 | 29.1 | **15.0** ↓ | 29.1 | **15.0** ↓ |
| s2 P10 | 26.6 | 40.6 | **31.6** ↓ | 40.6 | **31.6** ↓ |
| s2 P40 | 5.0 | 28.2 | **6.5** ↓ | 28.2 | **6.5** ↓ |
| s3 ST | 6.5 | 43.8 | **40.9** ↓ | 43.8 | **40.9** ↓ |
| s3 P10 | 23.0 | 62.5 | 61.3 | 62.5 | 61.3 |
| s3 P40 | 4.0 | 42.6 | **38.9** ↓ | 42.6 | **38.9** ↓ |

Scenario 1 self-tuning's first-pass 18.3 sits on the text's 17.9 (82.1 % reduction), not on Table 2's
7.9; every reading that moves it moves it toward 7.9.

G3, the DBS-off reference (MSE %, signed relative). Verdict *narrowed*: per-segment ratios are ruled
out; dropping 0-10 s from the off run only is "closest" on 6 of 10 by moves of 1-3 points. **No
reading closes scenario 1's P7/P10 gap**, which needs an off MSE 2.5x (P7) and 2.8x (P10) ours.
The pooled off reference changes nothing (the off MSE varies 3 % across seeds).

| | paper | first pass | pooled off | per segment | drop 0-10 s, both | drop 0-10 s, off only | s3 / s1's off on s1's targets |
|---|---|---|---|---|---|---|---|
| s1 ST | 7.9 | 18.3 | 18.3 | **82.3** ↑ | **16.9** ↓ | **17.2** ↓ | |
| s1 P7 | 20.6 | 50.9 | 50.9 | **86.7** ↑ | 50.0 | **47.9** ↓ | |
| s1 P10 | 14.9 | 41.5 | 41.4 | **93.1** ↑ | 40.4 | **38.9** ↓ | |
| s1 P26 | 18.9 | 25.2 | 25.2 | **112.2** ↑ | 23.8 | 23.7 | |
| s2 ST | 8.6 | 29.1 | 29.1 | **66.5** ↑ | 28.2 | **27.2** ↓ | |
| s2 P10 | 26.6 | 40.6 | 40.5 | **70.8** ↑ | 39.8 | **37.9** ↓ | |
| s2 P40 | 5.0 | 28.2 | 28.2 | **85.5** ↑ | **26.7** ↓ | **26.4** ↓ | |
| s3 ST | 6.5 | 43.8 | 43.8 | 43.7 | 45.0 | 43.8 | **25.2** ↓ |
| s3 P10 | 23.0 | 62.5 | 62.5 | 62.4 | **65.0** ↑ | 62.5 | **36.0** ↓ |
| s3 P40 | 4.0 | 42.6 | 42.6 | 42.5 | **44.7** ↑ | 42.6 | **24.5** ↓ |

Scenario 3 divided by scenario 1's off MSE on scenario 1's own targets (4.2 instead of 2.4) moves
scenario 3 18-27 points toward the paper. The text ("in each respective scenario") argues for our
reading. And on the twin, scenario 3's own DBS-off run equals scenario 1's by construction (no
stimulation, same drive, seed and steady state).

### Gap tests: rerun results (G4-G11, dec 16 2026)

`gaptests_queue.sh`, float64, seeds 0-3: two 124-copy batches (30,671 s and 30,602 s on the GPU) and
G11's 16-copy batch (19,676 s), 22.5 GPU h in all, every rc 0 (`runs/table2-f64-gaptests/reruns.txt`,
`reruns.json` with every copy's MSE % and power). Each variant is paired by seed with the in-batch
first-pass control. The verdicts are the pre-registered ones.

**The null flip.** The in-batch control against the stored first pass (the same seeds and settings,
the pre-speed-push code) lands beyond one first-pass seed sd on 4 of the 20 numbers (s1 self-tuning
power -0.30, s1 P10 power +0.11, s2 P10 power -0.15, s3 P40 MSE +2.40). With 4 seeds the "matters"
rule therefore flags about one number in five from chaos alone: a flip that moves a number by under
about 2 seed sd is within noise. That is reported only; the verdicts below are as pre-registered.

| question | verdict | what moved (variant - control, mean of 4 seeds) |
|---|---|---|
| G4 rectification in (9b) | narrowed: first pass closest on 3 of 5 | full-wave doubles self-tuning's power in s1 and s2 (11.5 -> 24.6, 10.2 -> 21.4 uW; paper 11.0, 17.9); MSE within about 2 sd |
| G5 theta(0) | narrowed: first pass closest on 2 of 3; theta(0) = 10 ruled out | power only, up to +2.1 uW (theta(0) = 40, s1); MSE within noise |
| G6 theta integrator | settled: no reading matters | Euler moves nothing |
| G7 the controller's error | settled: first pass closest on all 6; absolute (uV) ruled out | MSE +21 to +27, power -6 to -8 uW |
| G8 controller timing | narrowed: first pass closest on 10 of 13; 100 ms newest-ARV ruled out | reading the mean ARV per 100 ms raises MSE by 2-7 points; the newest-ARV variant moves MSE by up to 3.7 |
| G9 scenario 3 impedance | narrowed: current control closest on 4 of 6 | current control roughly halves s3 MSE (self-tuning 44.9 -> 20.3, P10 62.3 -> 34.3, P40 43.9 -> 16.2; paper 6.5, 23.0, 4.0) and multiplies power by 3-4 (45.7, 24.4, 52.2 uW; paper 11.2, 6.2, 27.7) |
| G10 high drive | narrowed: first pass closest on 16 of 18 | the 26 spikes/s bias raises every MSE by 8-18 points and lowers power by 1-2 uW |
| G11 scenario 2 settling | settled: first pass closest on the one number that matters; 6 s more ruled out | only s2 P40 MSE moves (+1.75, inside the null flip's range); settling explains none of the gap |

**Readings that move Table 2 by more than its seed spread, beyond the null flip:** the error the
controller uses (G7, ruled out), the impedance mode (G9) and the amplitude bound (pass 2's reading 2)
in scenario 3, the high drive level (G10), the rectification in (9b) (G4, self-tuning's power), the
ARV read per period (G8), and from the re-scores the MSE's error form (G2), the power formula (G1) and
the DBS-off reference (G3). Within noise: the theta integrator (G6), theta(0) on MSE (G5), scenario 2's
settling (G11) and its low drive level (0.212 / 0.2195 nA).

**Sizing a full sweep.** The 124-copy batches ran 124 x 138 s simulated in about 30,650 s (0.56
copy-s per s); at 256 copies the float64 step is about 25 % faster per copy. G4-G10 on all 16 seeds
(62 copies a seed, 992 copies) would take about 55 GPU h in 248-copy chunks, plus about 6 h for G11 on
16 seeds: about 60 GPU h at today's float64 speed (extrapolated).

### Gap tests: the 16-seed sweep (pre-registered dec 17 2026)

Written and committed before the sweep started and before any of its numbers existed. With 4 seeds
the mean of a paired difference has an sd of about 0.71 first-pass seed sd, so the "matters" rule
flags about one number in six from chaos alone (the null flip above flagged 4 of 20). With 16 seeds
that sd is about 0.35 seed sd, and a number moves past one seed sd from chaos alone about 0.5 % of
the time. The sweep repeats G4-G11 on 16 seeds so the verdicts stand clear of that noise.

- **What runs.** The same flips: `gaptests_variants.json` (G4-G10, with the in-batch first-pass
  control, 62 copies a seed) and `gaptests_settle.json` (G11, 4 copies a seed), unchanged, on seeds
  0-15 (the first pass's steady-state and noise keys).
- **Precision: `f64+cableds`**, the double-single cable, which passed its pre-registered gates and
  the held-out judgment on dec 17 and may be used for reported results (`PARITY.md` § Double-single
  cable). Twin code as judged (97dbaeb), from the `feature/fleming-gap-sweep` worktree. Seeds 0-3
  rerun too, so the 16-seed reading is one precision. The scorer refuses chunks of mixed precision.
  Float64 stays the twin's default; this choice is for this sweep only.
- **Batches.** Four 248-copy batches of 4 seeds, in the order 4-7, 8-11, 12-15, 0-3, then G11 on all
  16 seeds in one 64-copy batch (one time axis per batch). At gate 4's measured double-single rate
  (208 copies x 138 s simulated in 24,378 s), a 248-copy batch takes about 8 h of GPU and G11 about
  3 h: about 36 GPU h in all (extrapolated). A lost batch costs at most about 8 h. Each batch is
  scored as it finishes (`GAPTESTS_SCORE_EACH=1`), so the job can be stopped at any batch boundary
  and leaves a reading of the seeds done so far; a stopped sweep is reported with its seed count.
  Output: `runs/table2-ds-gapsweep/` in the `feature/fleming-jax-twin` worktree (beside the 4-seed
  pass).
- **Rule, unchanged from the 4-seed pass.** Each variant paired by seed with its in-batch control;
  *matters* = |mean paired diff| > that number's first-pass seed sd (the table above); *closer* = a
  smaller |log(twin mean / paper value)|; the same three verdicts. The null flip (the in-batch
  double-single control against the stored float64 first pass) is printed and decides nothing.
- **Reported only.** Every reading is a labelled sensitivity record. Nothing is adopted, and no
  frozen pass (first pass, pass 2) changes. The 4-seed verdicts stay as filed; the report sets the
  16-seed verdict beside the 4-seed one for each question, with the GPU hours measured. Seeds 0-3
  in double-single against the 4-seed float64 pass is reported as a replicate and decides nothing.

### Gap tests: the 16-seed sweep results (dec 18 2026)

As pre-registered above: G4-G10 on seeds 0-15 (four 248-copy batches) and G11 on seeds 0-15 (one
64-copy batch), `f64+cableds`, every run rc 0 (`runs/table2-ds-gapsweep/reruns.txt`, `reruns.json`
in the `feature/fleming-jax-twin` worktree; 1,056 variant copies). The batches took 31,556, 37,732,
31,538 and 31,874 s, and G11 20,949 s: 42.7 h of wall time on the GPU, about 2 h of it paused by dev
work, so about 40.5 GPU h (36 h extrapolated beforehand). The job's own scores after seeds 0-3 and
after G11 timed out (a scorer that read each chunk array once per copy, quadratic in the batch size;
fixed in 4ce3f30, which reproduces the 12-seed reading exactly); the reading here is that fixed
scorer's, run once after the job ended.

**The null flip** (in-batch double-single control vs the stored float64 first pass, seeds 0-15):
within one first-pass seed sd on all 20 numbers (4 of 20 beyond it at 4 seeds). So at 16 seeds a
reading that "matters" stands clear of chaos and code drift, and the double-single control reproduces
the float64 first pass at this resolution.

| question | 4 seeds (float64, dec 16) | 16 seeds (double-single) | what moved at 16 seeds (variant - control) |
|---|---|---|---|
| G4 rectification in (9b) | narrowed: first pass closest on 3 of 5 | **authors only**: full wave closest on 2 of 4 | full wave doubles self-tuning's power in s1 (11.7 -> 24.6 uW; paper 11.0) and s2 (10.2 -> 21.4; paper 17.9, closer), raises it in s3 (+1.7), lowers s3 MSE by 2.8; s1/s2 MSE within noise |
| G5 theta(0) | narrowed: first pass closest on 2 of 3; 10 ruled out | narrowed: first pass closest on 2 of 3; 10 ruled out (same) | power only, +0.5 to +2.1 uW |
| G6 theta integrator | settled: no reading matters | settled: no reading matters (same) | nothing |
| G7 the controller's error | settled: first pass closest on all 6; absolute ruled out | settled: the same (same) | absolute error: MSE up, power down, every cell |
| G8 controller timing | narrowed: first pass closest on 10 of 13; 100 ms newest ARV ruled out | narrowed: first pass closest on 8 of 10; none ruled out | the 100 ms mean ARV raises MSE by 2-6 points in five cells; the newest-ARV variant by 2-3.5 in three |
| G9 scenario 3 impedance | narrowed: current control closest on 4 of 6 | narrowed: current control closest on 4 of 6 (same) | current control: s3 MSE 44.9 -> 19.9, 62.3 -> 33.9, 42.9 -> 16.4 (paper 6.5, 23.0, 4.0); power x3-4 (45.3, 24.6, 52.2 uW; paper 11.2, 6.2, 27.7) |
| G10 high drive | narrowed: first pass closest on 16 of 18 | narrowed: first pass closest on 18 of 20 (same) | the 26 spikes/s bias raises every MSE (+2 to +18 points) and lowers power (-0.2 to -2.2 uW) |
| G11 scenario 2 settling | settled: first pass closest on the one number that matters | **settled: no reading matters** | 6 s more at low drive moves nothing |

**What changed with 16 seeds.** G4 went from narrowed to authors only: at 4 seeds the first pass won
on scenario 1-2 MSE moves that were noise; at 16 seeds those don't matter, and on the four numbers
that do, full wave is closer on two (s2 power, s3 MSE) and farther on two (s1 and s3 power). G8 kept
its verdict but no reading is ruled out any more. G11's one mover at 4 seeds (s2 P40 MSE +1.75) was
noise. The other five verdicts stand as filed. Every reading is a labelled sensitivity record:
nothing is adopted, and no frozen pass changes.

**Readings that move Table 2 beyond its seed spread, at 16 seeds:** the controller's error (G7, ruled
out), scenario 3's impedance mode (G9), the high drive level (G10), the rectification in (9b) (G4,
self-tuning's power), the ARV read per controller period (G8), and theta(0) on self-tuning's power
(G5). Within noise: the theta integrator (G6) and scenario 2's settling (G11).

### Gap tests: the paper-only readings and how each is tested

The adopted entries of the frozen paper-only ledger (`pawtrace/fleming2020selftuning/paper-only/first-pass-scored`).
"Re-score" needs no simulation; "rerun" is in `gaptests_variants.json` (seeds 0-3, one GPU batch,
`gaptests_queue.sh`, run dec 15-16: § rerun results above) unless marked otherwise.

| ledger id | first-pass reading | alternative the text allows | test | scenarios |
|---|---|---|---|---|
| gap.update_period | a call every 20 ms, newest 100 ms ARV | a call per 100 ms epoch | rerun G8 | all |
| gap.arv_read | newest ARV | mean of the period's ARVs (differs only with a period > 20 ms) | rerun G8 | all |
| gap.theta_discretization | exact zero-order hold, output then update | Euler | rerun G6 | all, ST |
| gap.theta0 | 0 | 10, 40 (the fixed gains) | rerun G5 | all, ST |
| gap.error_normalization | relative error in (9b) and (10) | error in uV | (9b) rerun G7, ST; (10) re-score G2 | all |
| gap.rectification | half-wave in (9b) | full-wave \|e\| as printed | rerun G4 | all, ST |
| gap.mu_units | mu (mA) = theta (mA/uV) x1 (uV) | other unit scales | arithmetic: a scale on theta is another fixed gain, as to_uV | all |
| gap.uV_scale | to_uV 1000 (mV) | 1 or 1e6 | arithmetic: the off ARV lands 1000x from every target (no stimulation, or all at 3 mA); not rerun | all |
| gap.amplitude_bounds | mu clipped to 0-3 mA | bound the delivered current | rerun, paper-only reading 2 (done: § Paper-only pass 2) | s3 (s1, s2: same at Z0) |
| gap.stim_waveform | 130 Hz, 60 us (cited work) | none in the text | power: re-score G1 (biphasic); stimulation: not tested | all |
| gap.p_law | Eq. 9a with theta fixed | the cited paper's P on the normalized error | rerun, needs new controller code: not in this batch | all, P |
| gap.s2_bias | low 0.218 nA | 0.212, 0.2195 nA | rerun, done (low-drive study): no move | s2 |
| dev.s2_drive_levels | high = authors' default bias (26 Hz peak, ~33 spikes/s) | high at ~26 spikes/s (0.2357 nA) | rerun G10 | all |
| gap.impedance | voltage control | current control | rerun G9 | s3 |
| gap.timeline | t = 0 at the first call, 2.02 s DBS off before | times from the simulation's start | rerun, needs a runner change: not in this batch | all |
| gap.repeats | 16 seeds, paired by seed | pooled | re-score G3 | all |
| gap.mse_error | signed relative error | rectified, absolute | re-score G2 | all |
| gap.mse_reference | same-seed off; s3 uses s1's off on s3's target | pooled, per segment, windows, s1's targets | re-score G3 | all |
| gap.pc_idbs | pulse train | envelope, biphasic, mean current, commanded mu | re-score G1 | all |
| gap.discretization | end-of-step ARV, power held per step | start-of-step ARV | re-score G2 | all |
| audit.s1_selftuning_mse | Table 2's 7.9 | the text's 17.9 | re-score (paper value), G2 note | s1 |
| audit.theta_sign | mu = +theta x1 | -theta x1 as in (7a) | not run: with the 0 mA floor it is DBS off | all |
| audit.table1 | Table 1 as printed | | firing-rate model only, not Table 2 | none |

**Rerun batch** (`gaptests_variants.json`): 51 copies per seed (control 1, G4 3, G5 6, G6 3, G7 3,
G9 3, G8 20, G10 12 with its own DBS-off runs), 204 for seeds 0-3, in one batch. At the measured
float64 throughput (0.57 copy-s/s at 104 copies, ~0.7 at 256; interpolated 0.655 at 204) that is
about 204 x 136 s / 0.655 = 11.8 GPU h. `GAPTESTS_CHUNKS="0:2 2:2"` splits it into two 102-copy
chunks, about 6.9 h each (13.8 h in all). The control copies rerun scenario 1's first-pass
self-tuning, and `gaptests.py reruns` reports their difference from the stored runs.

## Biswas & An 2024: gap tests (pre-registered dec 18 2026)

Written and committed with the parity pre-registration (`PARITY.md` § Biswas & An 2024 on the twin),
before any twin Biswas run. **Runs only after that parity verdict is a pass.** Each test flips one
paper-only reading of the Biswas ledger (`.pawtrace/papers/biswas2024/ledger.yaml`) and records how
the comparison moves. Every variant is a labelled sensitivity record: none is adopted, and no ledger
value or panel changes (that stays the maintainers' call).

**Main question.** The on-off LIF sits near its cap: on NEURON's seeds 0-4 it uses 97 % of open-loop
power, where the paper prints 81 %. Which readings move it?

**Reruns** (`studies/biswas2024.py run --variants studies/biswas2024_variants.json`, twin seeds
0-15, double-single, one batch with the in-batch first-pass control: all five controllers):
- B1 `tau_m` unit (gap.lif_tau_unit): 5 s (first pass, a 1 mA/s ramp) vs 0.1 s (five 20 ms controller
  periods, 1 mA a call) vs 5 ms (the ledger rules it out by the printed power; run as a bracket) vs
  25 s (a probe of the ramp rate, not a reading of the paper). On-off, dual and dual reset.
- B2 Eq. (2)'s law (gap.lif_law): the rate reading (first pass) vs the literal level reading.
- B3 starting current (gap.lif_initial): 0 mA (first pass) vs 2.5 mA, the open-loop level.
- B4 cortical drive (gap.beta_drive): the script's 0.245 nA (first pass) vs constant 0.240, 0.235
  and 0.230 nA, each with all five controllers (its own DBS-off and open-loop runs score it). The
  PESD-matched level is the one whose DBS-off mean ARV is nearest PESD's parkinsonian 0.18 uV
  (gap.pesd), picked from the DBS-off copies by that rule alone; the other two levels are reported
  too. The beta-burst modulation the ledger mentions needs a plant change, so it is not tested here.

**Re-scores** of the first pass (no new runs): B5 the dual controller's decrease, ramp (first pass)
vs reset (gap.lif_decrease, the dual reset copies); B6 the MSE error, rectified vs signed
(gap.mse_error); B7 SE's eight readings, numerator x denominator (gap.se_reading, gap.power_reading;
the power % of open loop is the same in both power readings).

**Not tested:** gap.lif_units (in any consistent units the ARV term is about 1e-4 of R I, so the
rate stays I / tau_m); gap.seeds (16 seeds here); the control period (adopted, 20 ms).

**Numbers compared** (each per seed, then the mean over seeds): MSE % of off (rectified), power %
of open loop, and SE (printed, %/uW pulse) for on-off, dual and dual reset; for B4 also open loop's
SE. The paper's printed values: MSE 11 % (on-off) and 30 % (dual); power 81 % and 44 %; SE 1.8
(open loop), 6.5 and 8.57 %/uW (§IV text; open loop's 0.13 % MSE is a bar label only and isn't
used). Dual reset is compared with the dual's printed values.

**Rule** (as the Fleming gap tests). Each variant paired by seed with the in-batch first pass.
*Matters*: |mean paired difference| > that number's seed sd in the in-batch first pass (16 seeds).
*Closer*: a smaller |log(twin mean / printed value)|. Verdicts per question:
- *settled by test*: no reading matters, or one reading is closer on every number that matters;
- *narrowed*: readings matter and one is closer on most but not all of them, or a reading is ruled
  out (farther on every number that matters);
- *authors only*: readings matter but the twin can't rank them, or the question can't be tested on
  the twin.

These say what the twin shows, not what we adopt. Every reading matching a printed number is
reported as a candidate for the authors, with the evidence, in the author-question list that
follows the run.

**Budget.** 35 copies a seed (5 first pass, 15 for B1-B3, 15 for B4), 560 copies for 16 seeds, run as
two 8-seed batches of 280 (checkpointed). A float64 spot check: the first pass and B1 on seeds
0-3, reported only.

### Biswas & An 2024: gap-test results (dec 19 2026)

Run after the parity pass (`PARITY.md` § Biswas & An 2024 on the twin), as pre-registered above:
`parity/biswas_gaps_gpu.sh` on 54e815f (the judged twin code, unchanged), twin seeds 0-15 in two
280-copy batches (8,377 s and 8,389 s on the GPU), then the float64 spot check (first pass and B1,
seeds 0-3, 4,433 s); every stage rc 0 (`runs/biswas-gaps/` in the `fleming-biswas-run` worktree).

**The in-batch first pass** (16 seeds, mean +- sd; printed in parentheses): on-off power 98.2 +- 4.0 %
of open loop (81), dual 49.1 +- 3.0 (44); MSE on-off 5.2 +- 0.9 % of off (11), dual 7.7 +- 1.3 (30);
SE open loop 1.08 (1.8), on-off 1.03 (6.5), dual 3.51 (8.57) %/uW.

| question | verdict (pre-registered rule) | what moved (variant - first pass, 16 seeds) |
|---|---|---|
| B1 tau_m unit | authors only (best: 0.1 s, closest on 4 of 9) | 5 ms and 0.1 s make the ramp near bang-bang: on-off power 144 %, dual 69-74 %, MSE of on-off near 0. The 25 s probe slows it: on-off 49.6 %, dual 35.7 %, MSE up to 21 and 22, SE 4.2 and 6.3. The printed 81 % lies between the 5 s and 25 s ramps |
| B2 Eq. (2) law | narrowed: first pass closest on 4 of 6 | the literal level reading holds about 1 mA: power 15 %, MSE about 60 % for both |
| B3 starting current | settled: first pass closest on all 6; 2.5 mA ruled out | starting at 2.5 mA only raises power (on-off 115 %) |
| B4 cortical drive | narrowed: 0.230 nA closest on 6 of 10 | see below |
| B5 dual decrease (re-score) | narrowed: ramp closest on 2 of 3 | reset: power 13.9 % (44), SE 26.4 (8.57) farther; MSE 65 % (30) closer |
| B6 MSE error (re-score) | settled: signed closest on both numbers that matter | signed: on-off 23.3 % (11), dual 14.9 % (30); both closer in ratio, neither near |
| B7 SE reading (re-score) | narrowed: suppression over uW (pulse) closest on 2 of 4; the envelope, % and fraction-of-open-loop forms with the suppression numerator, and the printed numerator over uW (envelope), ruled out | suppression / uW: open loop 3.0, on-off 3.2, dual 4.9: the paper's order (open loop < on-off < dual), which the printed numerator misses (1.08, 1.03, 3.51), but not its 3.6x ratio |

**The main question: why the on-off LIF sits near its cap.** Two readings move on-off power to the
paper's 81 %, and nothing else does:
- **A lower cortical drive (B4).** At 0.230 nA (DBS-off ARV 0.136 uV against 0.240 at the script's
  0.245 nA) the on-off LIF uses 83.3 % of open-loop power, and several printed numbers come close at
  once: open loop's SE 1.82 %/uW (1.8), the dual's SE 9.2 (8.57) and MSE 23.8 % (30), the on-off's MSE
  7.1 % (11). The dual's power falls to 34 % (44), and the on-off's SE stays low (2.3; 6.5). The
  pre-registered PESD-matched level is 0.235 nA (DBS-off ARV 0.186 uV, nearest PESD's 0.18): there the
  on-off still uses 95 % (within its seed sd) and the dual 40.8 %. So the response is steep between
  0.235 and 0.230 nA, and PESD's 0.18 uV alone doesn't bring on-off down.
- **A slower ramp (B1).** On-off power falls from 98 % at the 5 s reading (1 mA/s) to 50 % at the 25 s
  probe (0.2 mA/s); 81 % lies between. That rate isn't a reading of the printed tau_m = 5, so it is a
  question, not a candidate.

Everything here is a labelled sensitivity record on the twin, which passed parity at the first pass's
settings only; nothing is adopted and no ledger value or panel changes. The float64 spot check (seeds
0-3) agrees on B1 (on-off power 144, 144 and 49 % against a 99.6 % first pass) and gives the same B1,
B5 and B7 verdicts; on B6 it reads "authors only" (one of two numbers matters at 4 seeds).

### Biswas & An 2024: questions for the authors (from the gap tests)

Each comes with what the twin shows; ledger question ids in brackets.
1. **What beta level drove the network during the controller runs?** [q.beta_drive] The script's
   default bias puts DBS-off beta at about 0.24 uV, and there the on-off LIF ramps to its cap (98 % of
   open-loop power). A constant drive of 0.230 nA (DBS-off 0.136 uV) gives 83 % and brings the open
   loop's and the dual's SE and the dual's MSE close to the printed values at once. Was the drive lower,
   burst-modulated (PESD's "Beta Burst Modulation Scale"), or something else?
2. **How fast does the LIF current change while beta is above target?** [q.lif_law, gap.lif_tau_unit]
   With tau_m = 5 read in seconds, the current climbs 1 mA/s (20 uA a 20 ms call). Milliseconds or
   controller periods give 144 % power; a 5x slower ramp gives 50 %. What unit, and what step per call?
3. **Is the MSE error rectified?** [q.mse] Rectified: on-off 5.2 %, dual 7.7 %; signed: 23 % and 15 %
   (printed 11 % and 30 %). Open loop's 0.13 % fits a rectified error (0.6 %), not a signed one (13 %).
4. **Which form is Eq. (6)?** [q.se] As printed (remaining beta over power) open loop comes out above
   the on-off LIF (1.08 vs 1.03 %/uW), against the text's ranking; with the suppressed fraction on top
   the ranking holds (3.0, 3.2, 4.9) but not the 3.6x ratio. Which numerator, and power in uW of the
   pulse train or of the amplitude?
5. **Below the lower target, does the dual LIF's current ramp down or reset?** [q.decrease] Ramp:
   power 49 % (44 printed); reset: 14 %. The ramp fits the printed power and SE, the reset the MSE.

## Biswas & An 2024: drive x ramp sensitivity map (pre-registered dec 19 2026)

Written and committed before any run of it. The gap tests left two readings that move the on-off
LIF's power toward the printed 81 %: a lower cortical drive (B4) and a slower LIF ramp (B1). This
map crosses the two on a finer grid to show **how the printed numbers move together across both**,
for the author questions 1 and 2 above. It is a sensitivity map on the twin, not a fit: **every cell
is reported, no cell is picked as "best", nothing is adopted**, and no ledger value or panel
changes. The twin passed parity at the first pass's settings only, so each cell is a labelled twin
reading.

**Grid** (`studies/biswas2024_grid.json`): constant drive 0.225, 0.2275, 0.230, 0.2325 and 0.235 nA
x tau_m 5 s (the first pass's reading, a 1 mA/s ramp), 7.5, 10 and 15 s (0.67, 0.5 and 0.33 mA/s):
20 cells. Each cell runs on-off, dual and dual reset; each drive level also runs DBS off and open
loop once, which score every cell at that level (same seed). The in-batch first pass (0.245 nA, 5 s,
all five controllers) rides along. 75 copies a seed.

**Seeds:** twin seeds 0-15, the gap tests' seeds, double-single. The map reuses them on purpose:
the cells at 0.230 and 0.235 nA with tau_m 5 s, and the first pass, repeat runs of the gap tests,
so they check the run (reported: the largest difference from the gap tests' numbers; identical is
expected, and a difference beyond one seed sd is a bug to explain before the map is reported).

**Numbers per cell** (per seed, then mean and seed sd over the 16 seeds): power % of open loop
(pulse) and MSE % of off (rectified, the first pass's reading) for on-off and dual: the **four
headline numbers**, printed 81, 44, 11 and 30. Also reported, outside the headline: SE (printed
numerator, %/uW pulse) for open loop, on-off and dual (printed 1.8, 6.5, 8.57); the signed MSE (the
B6 reading); dual reset against the dual's printed numbers (the B5 reading); the DBS-off mean ARV
and the LIF mean amplitude.

**Hit rule.** A printed number is *hit* by a cell when |cell mean - printed| <= that number's seed
sd in that cell (one typical single run could print it; the paper reports one run), and *near* when
within two seed sd. A cell *hits all four* when it hits all four headline numbers. The output lists
every cell in grid order with its hits; it has no ranking and no best-cell line. If no cell hits all
four, that is the result.

**Budget and safety.** 1,200 copies in four 4-seed batches of 300 (about 2.5 h each from the gap
tests' rate of 280 copies in 8,380 s), checkpoints every 30 min with only the newest kept, each run
stopping cleanly (checkpoint, exit 75) if free disk falls under 10 GB, and refusing to start under
it. A float64 spot check, reported only: the first pass and the 0.230 nA row (all four ramps), seeds
0-3.
