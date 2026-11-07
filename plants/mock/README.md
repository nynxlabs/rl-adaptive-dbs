# plants/mock — a test double, not a model

`MockPlant` is a cheap, seeded toy we use to test controllers, adapters and metrics before a
real plant is ready. **It is not a model of any brain circuit**, and nothing it produces says
anything about DBS, Parkinson's disease, or how a controller would do on a real plant. Its
numbers come from no paper: we picked them so tests run fast and the behaviour is easy to
reason about. Never report a result measured on it as a finding.

## What it does

- `beta_power` (a.u., 1 kHz): a positive beta-like biomarker that relaxes toward a target with
  a first-order lag (`lag_s`), plus Ornstein-Uhlenbeck process noise and white measurement
  noise. Stimulation lowers the target: more frequency and more amplitude × pulse width lower
  it further, each through a saturating Hill curve.
- `pop_rate` (Hz, 100 Hz): a toy rate that rises a little with stimulation, there so tests can
  exercise signal names, units and sampling rates.
- Accepts frequency (1–250 Hz), amplitude (0–5, "mA (toy)"), pulse width (0.02–0.5 ms) and
  on/off. Shortest step 1 ms. Starts off, at 130 Hz / 2 / 0.06 ms.
- Pulses come from `adapters.PulseClock`.

`MockPlant(MockConfig(...), seed)`: the same config, seed and commands give the same output.
