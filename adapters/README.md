# adapters

The shared interfaces between plants (simulated circuits) and controllers, and the adapter that
pairs one controller with one plant. Plain Python: dataclasses and `typing.Protocol`, no
framework.

A controller runs on a plant only where its signals and stimulation line up with that plant.
Each side declares what it has or needs, and the adapter refuses a pair that doesn't fit.

## Pieces

| Module | Holds |
| --- | --- |
| `interface.py` | `StimCommand` (frequency_hz, amplitude, pulse_width_ms, on; `None` = keep), `StimState`, `StimLimits`, `Pulses`, `SignalSpec`, `Observation`, `StepResult`, `PlantCapabilities`, `ControllerNeeds`, `SignalNeed`, and the `Plant`, `Controller` and `ActionMap` protocols |
| `pairing.py` | `check_pair` (lists every mismatch), `Adapter` (refuses mismatched pairs, then runs them), `Trace` |
| `pulses.py` | `PulseClock`: pulse times from a stimulation state, phase kept across steps |
| `metrics.py` | the shared metrics: biomarker mean and suppression against no stimulation, time-on fraction, mean frequency / amplitude while on, pulse rate, energy (Σ I²·PW per second over delivered pulses) |
| `beta_arv.py` | the beta ARV readout from an LFP stream (Chebyshev band-pass centred on the spectral peak, rectified, averaged over an epoch), every detail a keyword; needs the `signal` extra (scipy) |
| `beta_p2p.py` | the beta peak-to-peak readout of Join et al. 2026, streaming: causal windowed-sinc FIR band-pass (13-30 Hz), gain compensation, max - min over a sliding 1/13 s window; numpy only |
| `join2026_panels.py` | the pawtrace panel entries for Join et al. 2026: the three scenarios (open and closed loop, iP controller, Holgado plant) and the iP / sampled-PI checks |
| `datasets/pesd.py` | the PESD dataset (CC0, linked, cloned by you): loader and the check of our readout against its own ARV |
| `scenarios/biswas2024.py` | the 30 s controller comparison of Biswas & An 2024 (off, open loop 2.5 mA, on-off and dual LIF) on any amplitude plant, through `run_scenario`; MSE, power and suppression efficiency in every reading the paper leaves open |
| `scenarios/fleming2020_selftuning.py` | the three 130 s scenarios of Fleming et al. 2020 (target, beta and impedance changes) as data, `run_scenario` (per-step log written to disk as it runs, finished runs reused), Eq. (10) MSE and Eq. (11) power under both readings, and the Table 2 panel series |

## What each side declares

A **plant** (`PlantClass(config, seed)`, `reset(seed=None)`, `step(duration_s, command)`)
declares `PlantCapabilities`:

- `stim`: the stimulation parameters it accepts, with ranges (frequency, amplitude and its
  units, pulse width, on/off);
- `signals`: what it records, each with a name, units and sampling rate;
- `min_step_s`: its shortest step (every step is a whole number of them);
- `initial_stim`: the stimulation after a reset.

A **controller** (`reset(seed)`, `act(observation)`) declares `ControllerNeeds`: the signals it
reads (name, units, optional minimum rate), the stimulation parameters its commands set (and
optionally their ranges and amplitude units), its control period, and whether it emits
`StimCommand`s or actions in its own space.

## What the adapter checks

Before running, `Adapter(controller, plant, signal_map=..., action_map=...)` refuses the pair
with `IncompatiblePairError`, listing every mismatch, if:

- the plant records no signal of that name (after `signal_map` renames), or in other units,
  or sampled too slowly (default: at least one sample per control period);
- a command would set a parameter the plant doesn't accept, or could leave its range;
- the control period isn't a whole number of plant steps;
- an action-emitting controller has no action map, or the map doesn't set what it needs.

While running, it rejects any command that sets an undeclared parameter or an out-of-range
value (`StimCommandError`). The controller's observation for each period is the plant's
signals from the period before, renamed to the controller's names.

Seeds: `run(duration_s, seed)` resets the plant with `seed` and the controller with a seed
derived from it, so the two never share a random stream.
