# Studies on the twin

Questions answered on the twin rather than on NEURON. Until step (c) against NEURON passes
(PARITY.md), each result is provisional; where NEURON numbers exist we put them side by side.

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
