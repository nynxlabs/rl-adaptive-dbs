# controllers/parkinsons/baselines

Conventional DBS controllers on the shared interfaces (`adapters/`). Each one declares the
signal and stimulation parameters it needs, so the adapter only pairs it with plants that have
them.

| Controller | Does | Source (cited by name; no values taken yet) | licenses.yaml |
| --- | --- | --- | --- |
| `NoStim` | stimulation off; the reference for suppression | general practice | `core` |
| `ContinuousDBS` | on all the time at a set frequency (optional amplitude, pulse width) | conventional open-loop DBS, e.g. Bronte-Stewart et al. 2020 | `core`, `paper.bronte-stewart2020` |
| `SingleThreshold` | on above a threshold, off below | Bronte-Stewart et al. 2020 | `core`, `paper.bronte-stewart2020` |
| `DualThreshold` | hold band: ramp amplitude up above it, down below it, hold inside (or on/off with hysteresis) | Bronte-Stewart et al. 2020 (in place of Velisar 2019, which is subscription-only) | `core`, `paper.bronte-stewart2020` |
| `ProportionalController`, `PIController` | P / PI on amplitude, frequency or pulse width, with output clamps, a rate limit and conditional-integration anti-windup | Su et al. 2019, Zhu et al. 2021; control law from textbook control theory | `core`, `paper.su2019`, `paper.zhu2021` |

We cite only CC BY papers and general control theory here.

## Parameters

- **Calibration:** `calibrate(plant, biomarker, seed=..., duration_s=...)` runs `NoStim` on the
  same plant and seed and returns one biomarker value per control period (the mean of that
  period's samples). Each threshold or setpoint baseline has a `.calibrated(cal, ...)`
  constructor that takes its level as a percentile of those values.
- **Defaults are testbed conventions, not paper values:** control period 10 ms; single
  threshold at the 50th percentile; dual-threshold band at the 25th and 75th; PI setpoint at the
  25th. Gains, limits, ramp rates and the continuous-DBS frequency have no defaults.
- **Paper presets come later,** from each paper's pawtrace spec. We don't fill them in from
  memory.
