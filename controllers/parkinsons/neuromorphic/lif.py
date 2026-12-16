"""Leaky integrate-and-fire (LIF) DBS amplitude controllers of Biswas & An 2024 (arXiv
2407.17756): the on-off LIF controller and the dual(-threshold) LIF controller.

What the paper gives (§IV, Eq. 1-2, Tables 1-2):

    dv/dt = (-(beta_ARV - b_target) + R I) / tau_m          (1)
    I_DBS = (dv/dt) / R                                      (2)

with V_m(t) = the measured beta ARV, V_th = b_target, tau_m = 5 (no unit), R = 0.5 Ohm,
I = 5 mA, b_target = 0.104 uV (on-off) or t_up = 0.104 uV, t_low = 0.05207 uV (dual), and
I_DBS within 0-3 mA. In words (§IV, paraphrased): on-off, the current rises while the beta ARV
is above the target and holds while it is below; dual, the current rises above the upper target,
falls below the lower target and holds in between. The LIF neuron fires when its membrane
potential crosses V_th and then resets to V_leak.

What it leaves open, and our readings (pawtrace ledger biswas2024, each a constructor argument):

- `law="rate"` (default, gap.lif_law): Eq. (2) gives the rate at which the current moves while
  the neuron fires. Each control period Ts, above threshold I_DBS += Ts (dv/dt)/R with (1)
  evaluated on the period's ARV; that reproduces "increments" and "keep constant". With the
  printed numbers (ARV in uV, R in Ohm, I in mA, tau_m in s) the feedback term is tiny and the
  rate is about I/tau_m = 1 mA/s.
  `law="level"`: Eq. (2) read literally, I_DBS = (dv/dt)/R at each call while firing (about
  1 mA, nearly constant), held otherwise. Kept to show what the literal reading does.
- `tau_m_s` (gap.lif_tau_unit): the printed 5, read as seconds.
- `decrease="ramp"` (dual, default, gap.lif_decrease): below the lower target the current falls
  at the same rate magnitude, with (1) evaluated against the lower target. `decrease="reset"`:
  the current resets to the minimum (V_leak read as 0 mA), from the paper's reset to V_leak.
- `amp_start_mA=0` (gap.lif_initial): DBS starts off.
- `control_period_s=0.02` (gap.control_period, cited work: Fleming, Dunn & Lowery 2020).
- Above the upper target the current never falls: (1) turns negative once the ARV exceeds the
  target by more than R*I (2.5 uV here, ~10x the plant's untreated ARV), and the paper only says
  "increments", so the rate is floored at 0 there.
- Threshold tests are strict (">" increments, "<" decreases); an ARV exactly at a target holds.

The plant's ARV units -> uV scale is `to_uV` (the plant states it). Our implementation, from the
paper's text and tables only; the authors released no code. licenses.yaml:
`controller.biswas2024`.
"""
from __future__ import annotations

import json

from dataclasses import asdict, dataclass
from typing import Literal

from adapters.interface import ControllerNeeds, Observation, SignalNeed, StimCommand, StimParam

# The paper (spec ctrl.params_onoff, ctrl.params_dual, ctrl.bounds)
TAU_M = 5.0
R_OHM = 0.5
I_MA = 5.0
B_TARGET_UV = 0.104
T_UP_UV = 0.104
T_LOW_UV = 0.05207
AMPLITUDE_RANGE_MA = (0.0, 3.0)
# Ledger gap fills (biswas2024)
CONTROL_PERIOD_S = 0.02
AMP_START_MA = 0.0


@dataclass(frozen=True)
class LifStep:
    """One controller call."""

    t_s: float
    x1: float | None          # ARV read (plant units); None before the first sample
    x1_uV: float | None
    target_uV: float          # the threshold the ARV was compared with (upper for the dual's log)
    error: float | None       # (ARV - b_target) / b_target, for the log only
    fired: int                # +1 above (upper) threshold, -1 below the lower (dual), 0 otherwise
    dv_dt: float | None       # Eq. (1) at this call, when evaluated
    mu_raw_mA: float          # current before the clip
    mu_mA: float              # commanded current

    def to_dict(self) -> dict:
        return asdict(self)


class LifController:
    """On-off LIF (`kind="on_off"`) or dual LIF (`kind="dual"`). Emits `StimCommand(amplitude=mA)`.

    Use `on_off(...)` or `dual(...)`.
    """

    def __init__(self, kind: Literal["on_off", "dual"], *, upper_uV: float, lower_uV: float | None = None,
                 tau_m_s: float = TAU_M, r_ohm: float = R_OHM, i_mA: float = I_MA,
                 law: Literal["rate", "level"] = "rate",
                 decrease: Literal["ramp", "reset"] = "ramp",
                 amp_start_mA: float = AMP_START_MA,
                 amplitude_range_mA: tuple[float, float] = AMPLITUDE_RANGE_MA,
                 signal: str = "beta_arv", units: str = "uV", to_uV: float = 1.0,
                 control_period_s: float = CONTROL_PERIOD_S, amplitude_units: str | None = "mA",
                 label: str | None = None):
        if kind not in ("on_off", "dual"):
            raise ValueError("kind is 'on_off' or 'dual'")
        if law not in ("rate", "level"):
            raise ValueError("law is 'rate' or 'level'")
        if decrease not in ("ramp", "reset"):
            raise ValueError("decrease is 'ramp' or 'reset'")
        if kind == "dual":
            if lower_uV is None or not 0 < lower_uV <= upper_uV:
                raise ValueError("the dual controller needs 0 < lower_uV <= upper_uV")
        elif lower_uV is not None:
            raise ValueError("the on-off controller has one target (upper_uV)")
        if upper_uV <= 0 or tau_m_s <= 0 or r_ohm <= 0 or control_period_s <= 0 or to_uV <= 0:
            raise ValueError("need positive targets, tau_m_s, r_ohm, control_period_s and to_uV")
        lo, hi = (float(v) for v in amplitude_range_mA)
        if not 0 <= lo <= hi:
            raise ValueError("need 0 <= amplitude_range_mA[0] <= amplitude_range_mA[1]")
        if not lo <= amp_start_mA <= hi:
            raise ValueError("amp_start_mA must lie in amplitude_range_mA")
        self.kind, self.law, self.decrease = kind, law, decrease
        self.upper_uV, self.lower_uV = float(upper_uV), None if lower_uV is None else float(lower_uV)
        self.tau_m_s, self.r_ohm, self.i_mA = float(tau_m_s), float(r_ohm), float(i_mA)
        self.amp_start_mA, self.amplitude_range_mA = float(amp_start_mA), (lo, hi)
        self.signal, self.to_uV, self.dt = signal, float(to_uV), float(control_period_s)
        self.label = label or ("onoff_lif" if kind == "on_off" else "dual_lif")
        self.target_uV = self.upper_uV
        self.needs = ControllerNeeds(
            signals=(SignalNeed(signal, units, None),),
            stim_params=frozenset({StimParam.AMPLITUDE}),
            stim_ranges={StimParam.AMPLITUDE: self.amplitude_range_mA},
            amplitude_units=amplitude_units,
            control_period_s=self.dt)
        self.reset(0)

    @classmethod
    def on_off(cls, target_uV: float = B_TARGET_UV, **kw) -> LifController:
        return cls("on_off", upper_uV=target_uV, **kw)

    @classmethod
    def dual(cls, upper_uV: float = T_UP_UV, lower_uV: float = T_LOW_UV, **kw) -> LifController:
        return cls("dual", upper_uV=upper_uV, lower_uV=lower_uV, **kw)

    def describe(self) -> dict:
        return {"class": type(self).__name__, "label": self.label, "kind": self.kind, "law": self.law,
                "decrease": self.decrease if self.kind == "dual" else None,
                "upper_uV": self.upper_uV, "lower_uV": self.lower_uV, "tau_m_s": self.tau_m_s,
                "r_ohm": self.r_ohm, "i_mA": self.i_mA, "amp_start_mA": self.amp_start_mA,
                "amplitude_range_mA": list(self.amplitude_range_mA), "signal": self.signal,
                "units": self.needs.signals[0].units, "to_uV": self.to_uV, "control_period_s": self.dt}

    def dv_dt(self, arv_uV: float, threshold_uV: float) -> float:
        """Eq. (1) with the printed numbers as given (ARV and threshold in uV, R I in Ohm mA)."""
        return (-(arv_uV - threshold_uV) + self.r_ohm * self.i_mA) / self.tau_m_s

    # -- Controller protocol
    def reset(self, seed: int) -> None:
        self.k = 0
        self.amp = self.amp_start_mA
        self._x1: float | None = None
        self.last: LifStep | None = None

    def act(self, observation: Observation) -> StimCommand:
        x = observation.latest(self.signal)
        if x is not None:
            self._x1 = float(x)
        x1 = self._x1
        lo, hi = self.amplitude_range_mA
        fired, dvdt, raw = 0, None, self.amp
        x1_uV = None if x1 is None else x1 * self.to_uV
        if x1_uV is not None:
            if x1_uV > self.upper_uV:
                fired, dvdt = 1, self.dv_dt(x1_uV, self.upper_uV)
                rate = max(dvdt / self.r_ohm, 0.0)  # "increments": never down while above
                raw = self.amp + rate * self.dt if self.law == "rate" else rate
            elif self.kind == "dual" and x1_uV < self.lower_uV:
                fired, dvdt = -1, self.dv_dt(x1_uV, self.lower_uV)
                if self.decrease == "reset":
                    raw = lo
                elif self.law == "rate":
                    raw = self.amp - abs(dvdt / self.r_ohm) * self.dt
                else:
                    raw = self.amp - abs(dvdt / self.r_ohm)
        self.amp = min(max(raw, lo), hi)
        err = None if x1_uV is None else (x1_uV - self.upper_uV) / self.upper_uV
        self.last = LifStep(t_s=self.k * self.dt, x1=x1, x1_uV=x1_uV, target_uV=self.upper_uV, error=err,
                            fired=fired, dv_dt=dvdt, mu_raw_mA=raw, mu_mA=self.amp)
        self.k += 1
        return StimCommand(amplitude=self.amp)

    # -- checkpoints (pawtrace.checkpoint.Checkpointable)
    def save_checkpoint(self, path) -> dict:
        """Everything `act` changes, as JSON (plain floats, so exact); nothing goes to `path`.
        The controller draws no random numbers, so there's no RNG state to keep."""
        return {"k": self.k, "amp": self.amp, "x1": self._x1,
                "last": None if self.last is None else self.last.to_dict(), "settings": self.describe()}

    def load_checkpoint(self, path, state: dict) -> None:
        """Back to a saved state (in place of `reset`); refuses one saved with other settings."""
        mine = json.loads(json.dumps(self.describe()))
        if state.get("settings") != mine:
            raise ValueError(f"checkpoint of a controller with other settings:\n  then {state.get('settings')}\n  now  {mine}")
        self.k = int(state["k"])
        self.amp = float(state["amp"])
        self._x1 = None if state["x1"] is None else float(state["x1"])
        self.last = None if state["last"] is None else LifStep(**state["last"])
