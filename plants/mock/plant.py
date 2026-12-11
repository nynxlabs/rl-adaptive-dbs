"""MockPlant: a cheap, seeded test double. **Not a model of any brain circuit.**

It exists only so we can test controllers, adapters and metrics without a real plant. Nothing
it produces says anything about DBS, Parkinson's disease, or how a controller would do on a
real circuit, and its numbers come from no paper: they're picked so tests run fast and the
behaviour is easy to reason about.

What it does: a positive "beta-like" biomarker `beta_power` (a.u.) relaxes toward a target
level with a first-order lag, with Ornstein-Uhlenbeck process noise and white measurement
noise. Stimulation lowers the target: the more frequency and amplitude (times pulse width),
the lower, with saturating Hill curves. A second toy signal, `pop_rate` (Hz, sampled slower),
rises a little with stimulation, so tests can check signal names, units and rates.
Pulses come from `adapters.PulseClock`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from adapters.interface import (
    Observation,
    PlantCapabilities,
    SignalSpec,
    StepResult,
    StimCommand,
    StimCommandError,
    StimLimits,
    StimState,
    whole_steps,
)
from adapters.pulses import PulseClock


@dataclass(frozen=True)
class MockConfig:
    """Toy settings. Every default is a test convenience, not a value from any source."""

    rate_hz: float = 1000.0           # beta_power samples per second; also sets min_step_s
    pop_rate_hz: float = 100.0        # pop_rate samples per second (must divide rate_hz)
    beta_off: float = 1.0             # target level with no stimulation (a.u.)
    max_suppression: float = 0.8      # fraction of beta_off removed at saturating stimulation
    freq_half_hz: float = 60.0        # frequency giving half the frequency effect
    freq_hill: float = 2.0
    drive_half: float = 1.5           # amplitude x (pw / pw_ref) giving half the amplitude effect
    pw_ref_ms: float = 0.06
    lag_s: float = 0.2                # first-order time constant of the biomarker
    process_noise: float = 0.05       # OU stationary std (a.u.)
    measurement_noise: float = 0.02   # white noise std on each sample (a.u.)
    pop_rate_base_hz: float = 20.0
    pop_rate_gain_hz: float = 10.0
    # what the plant accepts (toy ranges; amplitude in "mA (toy)")
    freq_range_hz: tuple[float, float] = (1.0, 250.0)
    amp_range: tuple[float, float] = (0.0, 5.0)
    pw_range_ms: tuple[float, float] = (0.02, 0.5)
    initial_stim: StimState = StimState(frequency_hz=130.0, amplitude=2.0, pulse_width_ms=0.06, on=False)

    def __post_init__(self):
        if whole_steps(1.0 / self.pop_rate_hz, 1.0 / self.rate_hz) is None:
            raise ValueError("pop_rate_hz must divide rate_hz")


class MockPlant:
    """Seeded toy plant: `MockPlant(config, seed)`. A test double, not a model of anything."""

    def __init__(self, config: MockConfig | None = None, seed: int = 0):
        self.config = config or MockConfig()
        self.seed = seed
        c = self.config
        self._caps = PlantCapabilities(
            stim=StimLimits(frequency_hz=c.freq_range_hz, amplitude=c.amp_range,
                            amplitude_units="mA (toy)", pulse_width_ms=c.pw_range_ms, on_off=True),
            signals=(
                SignalSpec("beta_power", "a.u.", c.rate_hz, "toy beta-like biomarker"),
                SignalSpec("pop_rate", "Hz", c.pop_rate_hz, "toy population rate"),
            ),
            min_step_s=1.0 / c.rate_hz,
            initial_stim=c.initial_stim,
        )
        self._clock = PulseClock()
        self.reset(seed)

    @property
    def capabilities(self) -> PlantCapabilities:
        return self._caps

    # -- toy response

    def target(self, stim: StimState) -> float:
        """The level beta_power relaxes toward under `stim` (no noise)."""
        c = self.config
        if not stim.delivering:
            return c.beta_off
        f = stim.frequency_hz ** c.freq_hill
        s_f = f / (f + c.freq_half_hz ** c.freq_hill)
        drive = stim.amplitude * stim.pulse_width_ms / c.pw_ref_ms
        s_a = drive / (drive + c.drive_half)
        return c.beta_off * (1.0 - c.max_suppression * s_f * s_a)

    def _effect(self, stim: StimState) -> float:
        return 1.0 - self.target(stim) / self.config.beta_off

    # -- Plant protocol

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
        c = self.config
        self._rng = np.random.default_rng(self.seed)
        self._stim = c.initial_stim
        self._x = c.beta_off + c.process_noise * self._rng.standard_normal()
        self._n = 0  # samples taken
        self._clock.reset()
        beta = np.array([self._x + c.measurement_noise * self._rng.standard_normal()])
        pop = np.array([c.pop_rate_base_hz])
        return Observation(0.0, 0.0, {"beta_power": beta, "pop_rate": pop},
                           {s.name: s for s in self._caps.signals})

    def step(self, duration_s: float, command: StimCommand) -> StepResult:
        c = self.config
        n = whole_steps(duration_s, self._caps.min_step_s)
        if n is None:
            raise ValueError(f"step {duration_s} s is not a whole number of {self._caps.min_step_s} s")
        problems = self._caps.stim.problems(command)
        if problems:
            raise StimCommandError("; ".join(problems))
        self._stim = self._stim.apply(command)
        t0 = self._n / c.rate_hz
        dt = 1.0 / c.rate_hz
        a = math.exp(-dt / c.lag_s)
        noise = c.process_noise * math.sqrt(1 - a * a)
        target = self.target(self._stim)
        eps = self._rng.standard_normal((n, 2))
        beta = np.empty(n)
        x = self._x
        for i in range(n):  # exact OU update toward the target
            x = target + (x - target) * a + noise * eps[i, 0]
            beta[i] = max(x + c.measurement_noise * eps[i, 1], 0.0)
        self._x = x
        every = round(c.rate_hz / c.pop_rate_hz)
        idx = np.arange(self._n + 1, self._n + n + 1)
        n_pop = int(np.sum(idx % every == 0))
        pop = np.full(n_pop, c.pop_rate_base_hz + c.pop_rate_gain_hz * self._effect(self._stim))
        self._n += n
        t1 = self._n / c.rate_hz
        pulses = self._clock.pulses(t0, t1, self._stim)
        obs = Observation(t0, t1, {"beta_power": beta, "pop_rate": pop},
                          {s.name: s for s in self._caps.signals})
        return StepResult(obs, pulses, self._stim)

    # -- checkpoints (pawtrace.checkpoint.Checkpointable)

    def save_checkpoint(self, path) -> dict:
        """Everything `step` changes, as JSON (the RNG's full bit-generator state included)."""
        return {"seed": self.seed, "rng": self._rng.bit_generator.state, "stim": asdict(self._stim),
                "x": self._x, "n": self._n, "clock_last": self._clock._last}

    def load_checkpoint(self, path, state: dict) -> None:
        """Back to a saved state (in place of `reset`); the run's observation is the caller's to keep."""
        self.seed = state["seed"]
        self._rng = np.random.default_rng()
        self._rng.bit_generator.state = state["rng"]
        self._stim = StimState(**state["stim"])
        self._x = state["x"]
        self._n = state["n"]
        self._clock.reset()
        self._clock._last = state["clock_last"]
