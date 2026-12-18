"""The three 130 s scenarios of Fleming, Orłowski, Lowery & Chaillet 2020 (§2.2.2) and their
measures (§2.2.3, Eq. 10-11), for any plant that records a beta ARV and accepts an amplitude.

- **Scenarios as data** (`S1`, `S2`, `S3`, `SCENARIOS`): a target schedule (uV), a cortical drive
  schedule ("high" = 26 pps, "low" = 14 pps) and an electrode impedance schedule (kOhm), times
  in seconds from the controller's start.
- **`run_scenario`** steps a plant once per control period. The controller's amplitude mu is in mA
  at the nominal impedance Z0 = 0.5 kOhm; the runner turns it into the delivered current
  (voltage-controlled: I = mu Z0 / Z(t); or current-controlled: I = mu), clips it to the
  plant's range and sends `StimCommand(amplitude=I)` (plus `on=True` on plants with an on/off
  switch). Every step goes to disk as it happens (`<run_id>.jsonl`), the finished run to
  `<run_id>.json`; a finished run is reused, not rerun.
- **`score`**: Eq. (10) MSE in four variants (relative/absolute error x signed/rectified), as %
  of a DBS-off run when given one, and Eq. (11) power in uW under both readings of I_DBS (the
  amplitude envelope, and the pulse train with the plant's frequency and pulse width).
- **`run_table2`** runs or loads every (scenario, controller) of Table 2 and returns the panel
  series of `.pawtrace/papers/fleming2020selftuning/panels/table2.yaml`.

Written from the paper's text only (CC BY, doi 10.3389/fnins.2020.00639); the choices the paper
leaves open are gap fills in our pawtrace ledger (fleming2020selftuning), named where they're used.
The plant, its beta ARV and the LFP-units -> uV scale come from whoever builds the plant.
licenses.yaml: `controller.fleming2020selftuning`.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from adapters.interface import Observation, Plant, SignalSpec, StimCommand, whole_steps
from adapters.pairing import Adapter, controller_seed
from controllers.parkinsons.baselines.self_tuning import (
    SelfTuningController,
    as_schedule,
    schedule_at,
)

DriveLevel = Literal["high", "low"]
DriveSchedule = tuple[tuple[float, DriveLevel], ...]
PlantFactory = Callable[[DriveSchedule], Plant]

# The paper (spec scen.*, meas.pc).
DURATION_S = 130.0
CORTICAL_RATE_PPS = {"high": 26.0, "low": 14.0}
Z0_KOHM = 0.5
MSE_VARIANTS = ("relative_signed", "relative_rectified", "absolute_signed", "absolute_rectified")
POWER_READINGS = ("envelope", "pulse")
REPO_ROOT = Path(__file__).resolve().parents[2]

_EPS_T = 1e-9


# ---------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Scenario:
    """One scenario: schedules over seconds from the controller's start.

    `target_uV` and `drive` are piecewise constant ((t_start_s, value), ...); `impedance_kohm`
    is piecewise linear through its (t_s, Z) points, held before the first and after the last.
    """

    id: str
    title: str
    target_uV: tuple[tuple[float, float], ...]
    drive: DriveSchedule
    impedance_kohm: tuple[tuple[float, float], ...] = ((0.0, Z0_KOHM),)
    duration_s: float = DURATION_S

    def __post_init__(self):
        as_schedule(self.target_uV)
        as_schedule([(t, 0.0) for t, _ in self.drive])
        if any(level not in CORTICAL_RATE_PPS for _, level in self.drive):
            raise ValueError("drive levels are 'high' or 'low'")
        zt = [t for t, _ in self.impedance_kohm]
        if not zt or any(b < a for a, b in zip(zt, zt[1:])) or any(z <= 0 for _, z in self.impedance_kohm):
            raise ValueError("impedance points need non-decreasing times and Z > 0")

    def target_at(self, t: float) -> float:
        return schedule_at(self.target_uV, t)

    def drive_at(self, t: float) -> DriveLevel:
        return schedule_at(self.drive, t)

    def impedance_at(self, t: float) -> float:
        pts = self.impedance_kohm
        if t <= pts[0][0]:
            return pts[0][1]
        for (t0, z0), (t1, z1) in zip(pts, pts[1:]):
            if t <= t1:
                return z0 if t1 == t0 else z0 + (z1 - z0) * (t - t0) / (t1 - t0)
        return pts[-1][1]

    def scaled(self, factor: float) -> Scenario:
        """The same scenario with every time (and the duration) multiplied by `factor`."""
        if factor == 1:
            return self
        if factor <= 0:
            raise ValueError("factor must be > 0")
        return Scenario(
            id=f"{self.id}x{factor:g}", title=f"{self.title} (times x{factor:g})",
            target_uV=tuple((t * factor, v) for t, v in self.target_uV),
            drive=tuple((t * factor, d) for t, d in self.drive),
            impedance_kohm=tuple((t * factor, z) for t, z in self.impedance_kohm),
            duration_s=self.duration_s * factor)

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "duration_s": self.duration_s,
                "target_uV": [list(s) for s in self.target_uV],
                "drive": [list(s) for s in self.drive],
                "impedance_kohm": [list(s) for s in self.impedance_kohm]}

    @classmethod
    def from_dict(cls, d: Mapping) -> Scenario:
        return cls(id=d["id"], title=d["title"], duration_s=float(d["duration_s"]),
                   target_uV=tuple((float(t), float(v)) for t, v in d["target_uV"]),
                   drive=tuple((float(t), str(v)) for t, v in d["drive"]),
                   impedance_kohm=tuple((float(t), float(z)) for t, z in d["impedance_kohm"]))


# spec scen.s1: beta high throughout; target steps (uV)
S1 = Scenario(
    id="s1", title="Scenario 1: beta-band target variation",
    target_uV=((0.0, 10.0), (10.0, 0.2), (40.0, 0.05), (70.0, 0.15), (100.0, 10.0)),
    drive=((0.0, "high"),))
# spec scen.s2: target 0.1 uV; beta low / high / low / high / low
S2 = Scenario(
    id="s2", title="Scenario 2: beta-band activity variation",
    target_uV=((0.0, 0.1),),
    drive=((0.0, "low"), (10.0, "high"), (40.0, "low"), (70.0, "high"), (100.0, "low")))
# spec scen.s3: target 0.1 uV, beta high; Z 0.5 kOhm to 30 s, then linear to 2.5 kOhm at 130 s
S3 = Scenario(
    id="s3", title="Scenario 3: electrode impedance variation",
    target_uV=((0.0, 0.1),),
    drive=((0.0, "high"),),
    impedance_kohm=((0.0, 0.5), (30.0, 0.5), (130.0, 2.5)))
SCENARIOS = {s.id: s for s in (S1, S2, S3)}


def delivered_mA(mu_mA: float, z_kohm: float, *, mode: str = "voltage", z0_kohm: float = Z0_KOHM) -> float:
    """The current the tissue gets for a command mu at the nominal impedance (ledger gap.impedance).

    voltage: the stimulator holds the voltage mu * Z0, so I = mu * Z0 / Z. current: I = mu.
    """
    if mode == "voltage":
        return mu_mA * z0_kohm / z_kohm
    if mode == "current":
        return mu_mA
    raise ValueError("impedance mode is 'voltage' or 'current'")


# ---------------------------------------------------------------- results

COLUMNS = (
    "t_s", "t_end_s", "x1_in", "x1_in_uV", "target_in_uV", "error_in", "theta", "theta_next",
    "mu_raw_mA", "mu_mA", "z_kohm", "drive", "delivered_mA", "stim_on", "stim_amplitude",
    "frequency_hz", "pulse_width_ms", "beta_end", "beta_end_uV", "target_end_uV",
)


def _f(v: Any) -> Any:
    """JSON-safe value: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return v if math.isfinite(v) else None
    return v


def _num(col: Sequence[Any]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in col], dtype=float)


@dataclass
class ScenarioResult:
    """A run: settings, one row per control period (as columns), and whether it finished."""

    run_id: str
    scenario: Scenario
    seed: int
    controller: dict
    settings: dict
    plant: dict
    steps: dict[str, list] = field(default_factory=lambda: {c: [] for c in COLUMNS})
    complete: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.steps["t_s"])

    def column(self, name: str) -> np.ndarray:
        """A numeric column (None -> NaN)."""
        return _num(self.steps[name])

    def fingerprint(self) -> str:
        return fingerprint(self.scenario, self.seed, self.controller, self.settings)

    def summary(self, *, scenario: Scenario | None = None, dbs_off: Any = None) -> dict:
        return score(self, scenario=scenario, dbs_off=dbs_off)

    def to_dict(self) -> dict:
        return {**_header(self), "summary": _clean(self.summary()),
                "steps": {c: [_f(v) for v in self.steps[c]] for c in COLUMNS}}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), allow_nan=False))
        os.replace(tmp, path)
        return path

    @classmethod
    def from_dict(cls, d: Mapping) -> ScenarioResult:
        steps = {c: list(d["steps"].get(c, [])) for c in COLUMNS}
        return cls(run_id=d["run_id"], scenario=Scenario.from_dict(d["scenario"]), seed=int(d["seed"]),
                   controller=dict(d["controller"]), settings=dict(d["settings"]),
                   plant=dict(d.get("plant") or {}), steps=steps, complete=bool(d["complete"]),
                   meta=dict(d.get("meta") or {}))


def _header(r: ScenarioResult) -> dict:
    return _clean({"kind": "fleming2020selftuning-run", "version": 1, "run_id": r.run_id,
                   "fingerprint": r.fingerprint(), "complete": r.complete,
                   "scenario": r.scenario.to_dict(), "seed": r.seed, "controller": r.controller,
                   "settings": r.settings, "plant": r.plant, "meta": r.meta})


def _clean(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return _f(obj)


def fingerprint(scenario: Scenario, seed: int, controller: Mapping, settings: Mapping) -> str:
    blob = json.dumps({"scenario": scenario.to_dict(), "seed": seed, "controller": _clean(controller),
                       "settings": _clean(settings)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_result(path: str | Path) -> ScenarioResult:
    """A saved run: `<run_id>.json` if finished, else the progress file `<run_id>.jsonl`.

    `path` may be either file or the stem (`out_dir / run_id`).
    """
    p = str(path)
    for ext in (".jsonl", ".json"):
        if p.endswith(ext):
            p = p[: -len(ext)]
            break
    done, prog = Path(p + ".json"), Path(p + ".jsonl")
    if done.exists():
        return ScenarioResult.from_dict(json.loads(done.read_text()))
    if not prog.exists():
        raise FileNotFoundError(f"no saved run at {p}(.json|.jsonl)")
    header, rows = None, []
    with prog.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                break  # a line cut off by a crash
            if rec.get("kind") == "header":
                header = rec
            elif rec.get("kind") == "step":
                rows.append(rec["row"])
    if header is None:
        raise ValueError(f"{prog}: no header line")
    res = ScenarioResult.from_dict({**header, "steps": {}, "complete": False})
    for row in rows:
        for c in COLUMNS:
            res.steps[c].append(row.get(c))
    return res


# ---------------------------------------------------------------- measures


def score(result: ScenarioResult, *, scenario: Scenario | None = None, dbs_off: Any = None) -> dict:
    """Eq. (10) MSE and Eq. (11) power for a run (finished or partial).

    - `scenario`: score against another scenario's targets (default: the run's own). Used to
      rescore scenario 1's DBS-off run for scenario 3 (ledger gap.mse_reference).
    - `dbs_off`: a DBS-off `ScenarioResult` (scored against the same targets) or a dict of its
      MSE per variant; then `mse_pct` = 100 MSE / MSE_off per variant.

    MSE samples are the end-of-step ARV against the target at that time (ledger
    gap.discretization); error variants: relative (x1 - T) / T or absolute x1 - T (uV), signed
    or half-wave rectified. Power: envelope Z I^2, pulse Z I^2 f PW, averaged over every step
    (0 while not delivering); uW with Z in kOhm and I in mA.
    """
    sc = scenario or result.scenario
    t_end = result.column("t_end_s")
    beta = result.column("beta_end_uV")
    tgt = np.array([sc.target_at(t) for t in t_end], dtype=float)
    ok = np.isfinite(beta)
    mse: dict[str, float] = {}
    if ok.any():
        b, g = beta[ok], tgt[ok]
        rel, ab = (b - g) / g, b - g
        mse = {"relative_signed": float(np.mean(rel ** 2)),
               "relative_rectified": float(np.mean(np.maximum(rel, 0) ** 2)),
               "absolute_signed": float(np.mean(ab ** 2)),
               "absolute_rectified": float(np.mean(np.maximum(ab, 0) ** 2))}
    else:
        mse = {v: math.nan for v in MSE_VARIANTS}

    z = result.column("z_kohm")
    amp = result.column("stim_amplitude")
    f = result.column("frequency_hz")
    pw = result.column("pulse_width_ms")
    on = np.array([bool(v) for v in result.steps["stim_on"]], dtype=bool)
    live = on & (amp > 0) & (f > 0) & (pw > 0)
    env = np.where(live, z * amp ** 2 * 1e3, 0.0)        # kOhm * mA^2 = 1e-3 W = 1e3 uW
    pulse = env * np.where(live, f * pw * 1e-3, 0.0)
    n = result.n_steps
    power = {"envelope": float(env.mean()) if n else math.nan,
             "pulse": float(pulse.mean()) if n else math.nan}

    off_mse = None
    if isinstance(dbs_off, ScenarioResult):
        off_mse = score(dbs_off, scenario=sc)["mse"]
    elif isinstance(dbs_off, Mapping):
        off_mse = dict(dbs_off)
    mse_pct = None
    if off_mse is not None:
        mse_pct = {v: (100.0 * mse[v] / off_mse[v] if off_mse.get(v) else math.nan) for v in MSE_VARIANTS}
    period = result.settings.get("control_period_s")
    return {"scenario": sc.id, "mse": mse, "mse_pct": mse_pct, "power_uW": power,
            "n_steps": n, "n_scored": int(ok.sum()), "complete": result.complete,
            "duration_s": n * period if period else math.nan}


# ---------------------------------------------------------------- running


def _plant_info(plant: Plant) -> dict:
    caps = plant.capabilities
    return {"class": type(plant).__name__,
            "identity": getattr(plant, "identity", None),   # plants may declare what their runs depend on
            "amplitude_range": list(caps.stim.amplitude) if caps.stim.amplitude else None,
            "amplitude_units": caps.stim.amplitude_units, "min_step_s": caps.min_step_s,
            "signals": [{"name": s.name, "units": s.units, "rate_hz": s.rate_hz} for s in caps.signals],
            "initial_stim": {"frequency_hz": caps.initial_stim.frequency_hz,
                             "amplitude": caps.initial_stim.amplitude,
                             "pulse_width_ms": caps.initial_stim.pulse_width_ms,
                             "on": caps.initial_stim.on}}


def _describe(controller: Any) -> dict:
    d = getattr(controller, "describe", None)
    return dict(d()) if callable(d) else {"class": type(controller).__name__,
                                          "label": getattr(controller, "label", None)}


def run_scenario(
    plant_factory: PlantFactory,
    controller: Any,
    scenario: Scenario,
    *,
    seed: int,
    duration_s: float | None = None,
    out_dir: str | Path | None = None,
    run_id: str | None = None,
    impedance_mode: Literal["voltage", "current"] = "voltage",
    z0_kohm: float = Z0_KOHM,
    signal_map: Mapping[str, str] | None = None,
    to_uV: float | None = None,
    reuse: bool = True,
    restart: bool = False,
    meta: Mapping[str, Any] | None = None,
    progress: Callable[[int, int, dict], None] | None = None,
    load_only: bool = False,
    checkpoints: Any = None,
) -> ScenarioResult | None:
    """Run `controller` through `scenario` on a plant from `plant_factory(scenario.drive)`.

    - `duration_s`: default the scenario's (130 s); a shorter run cuts the schedules.
    - The plant is reset with `seed` and the controller with `controller_seed(seed)`.
    - Each control period: the controller sees the plant's signals from the period before
      (renamed through `signal_map`, as `Adapter` does); its amplitude mu (mA at Z0) becomes
      the delivered current (`delivered_mA`, `impedance_mode`) at Z(t) of the step's start,
      clipped to the plant's amplitude range.
    - Logs per step: times, the ARV the controller read and the target and error it used,
      theta before/after, mu raw/clipped, Z, drive level, delivered current, the stimulation in
      force, and the ARV at the end of the step (plant units and uV, `to_uV` defaulting to the
      controller's) with the target at that time.
    - `out_dir`: steps are appended to `<out_dir>/<run_id>.jsonl` as they happen and the
      finished run saved to `<run_id>.json`. With `reuse`, a finished run with the same
      settings is loaded instead of rerun; one with other settings raises. A progress file
      without a finished run (crashed, killed, or still running elsewhere) raises unless
      `restart`, which moves it aside (`.jsonl.stale-N`) and starts over. A finished run is also
      refused when the plant declares an `identity` (what its runs depend on) that differs from
      the saved one, unless the plant's `accepts_identity(saved)` vouches for it (an earlier
      version shown to give the same results).
    - `load_only`: never start a run; return the checked saved run, or None if there is none.
    - `checkpoints`: a `pawtrace.checkpoint.Checkpoints` store, or None. When the plant and the
      controller can be checkpointed (`save_checkpoint` / `load_checkpoint`), the run saves its
      state to lane `<run_id>` as its policy says (default every 30 min of wall time) and, if a
      checkpoint with the same settings, seed and plant identity is there, resumes from it
      instead of starting over (`restart`, or a fresh store, deletes it first). A resumed plant
      re-simulates the period that ended at the checkpoint, which must match the saved one
      exactly. The finished run lists where it resumed in `meta["checkpoints"]`; its checkpoints
      are deleted.
    """
    if load_only and out_dir is None:
        raise ValueError("load_only needs out_dir")
    signal_map = dict(signal_map or {})
    period = controller.needs.control_period_s
    duration = scenario.duration_s if duration_s is None else float(duration_s)
    n = whole_steps(duration, period)
    if n is None:
        raise ValueError(f"run length {duration} s is not a whole number of control periods ({period} s)")
    sched = getattr(controller, "target_schedule", None)
    if sched is not None and tuple(map(tuple, sched)) != tuple(map(tuple, scenario.target_uV)):
        raise ValueError(f"controller target schedule {sched} isn't scenario {scenario.id}'s {scenario.target_uV}")
    if impedance_mode not in ("voltage", "current"):
        raise ValueError("impedance_mode is 'voltage' or 'current'")
    need = controller.needs.signals[0].name
    scale = float(to_uV if to_uV is not None else getattr(controller, "to_uV", 1.0))
    settings = {"impedance_mode": impedance_mode, "z0_kohm": z0_kohm, "signal_map": signal_map,
                "to_uV": scale, "duration_s": duration, "control_period_s": period}
    desc = _describe(controller)
    rid = run_id or f"{scenario.id}-{desc.get('label') or type(controller).__name__}-s{seed}"
    want = fingerprint(scenario, seed, desc, settings)
    restart = restart or bool(getattr(checkpoints, "fresh", False))

    done = prog = None
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        done, prog = out / f"{rid}.json", out / f"{rid}.jsonl"
        if done.exists():
            old = load_result(done)
            if old.fingerprint() != want:
                raise ValueError(f"{done} holds a run with other settings; use another run_id or move it")
            if plant_factory is not None:
                probe = plant_factory(scenario.drive)
                ident, was = _plant_info(probe)["identity"], (old.plant or {}).get("identity")
                accepts = getattr(probe, "accepts_identity", None)   # plants may vouch for earlier versions
                if was != ident and not (accepts is not None and accepts(was)):
                    raise ValueError(f"{done} was run on another plant version ({was} "
                                     f"vs {ident}); use another run_dir or move it")
            if (reuse or load_only) and old.complete:
                if checkpoints is not None and not load_only:   # stopped between saving and cleaning up
                    checkpoints.lane(rid).finish()
                return old
        if load_only:
            return None

    plant = plant_factory(scenario.drive)
    adapter = Adapter(controller, plant, signal_map=signal_map)  # refuses a mismatched pair
    caps = plant.capabilities
    beta_name = signal_map.get(need, need)
    amp_range = caps.stim.amplitude
    result = ScenarioResult(run_id=rid, scenario=scenario, seed=seed, controller=desc,
                            settings=settings, plant=_plant_info(plant), meta=dict(meta or {}))

    lane = ck = pend = None
    if checkpoints is not None and _checkpointable(plant) and _checkpointable(controller):
        from pawtrace.checkpoint import KeyMismatch

        lane = checkpoints.lane(rid, key={"run_id": rid, "fingerprint": want, "plant": result.plant,
                                          "code": _code_sha256(controller, plant)})
        if restart:
            lane.clear()
        try:
            ck = lane.latest()
        except KeyMismatch as e:
            lane.close()
            raise RuntimeError(f"{e}\n(run_scenario: restart=True starts {rid} over)") from None
    if prog is not None and prog.exists() and not (done.exists() and not reuse) and ck is None:
        if not restart:
            raise RuntimeError(f"{prog} exists without a finished run (crashed, killed or still "
                               f"running) and no checkpoint to resume from; pass restart=True to move "
                               f"it aside and start over")
        i = 0
        while prog.with_name(f"{prog.name}.stale-{i}").exists():
            i += 1
        os.replace(prog, prog.with_name(f"{prog.name}.stale-{i}"))

    fh = None
    resumed = []
    k0 = 0
    try:
        if ck is not None:
            try:
                obs, beta, mu, k0 = _resume(ck, result, plant, controller)
            except Exception as e:
                raise RuntimeError(f"{rid}: resuming from checkpoint {ck.id} (step {ck.step}) failed: {e}\n"
                                   "(restart=True, or --fresh, starts the run over)") from e
            lane.resumed(ck)
            resumed.append(ck.summary())
        if prog is not None:
            fh = prog.open("w")
            fh.write(json.dumps({**_header(result), "kind": "header"}) + "\n")
            for j in range(k0):   # a resumed run: the steps before the checkpoint, as they were logged
                fh.write(json.dumps({"kind": "step", "k": j, "row": {c: result.steps[c][j] for c in COLUMNS}}) + "\n")
            fh.flush()
        if ck is None:
            obs = plant.reset(seed)
            controller.reset(controller_seed(seed))
            beta = obs.latest(beta_name)
            mu = 0.0
        problem = getattr(plant, "checkpoint_problem", None) if lane is not None else None
        if problem:   # fail now, not after hours of a run that can't save
            raise RuntimeError(f"{rid}: checkpoints are on but the plant can't save them: {problem} "
                               "(checkpoints=False runs without them)")
        for k in range(k0, n):
            if lane is not None and k < n - 1 and lane.due(k):
                pend = lane.begin(k)
                arm = getattr(plant, "checkpoint_next_step", None)
                if callable(arm):
                    arm(pend.path / "plant")
            t = k * period
            cmd = controller.act(adapter.to_controller(obs))
            if not isinstance(cmd, StimCommand):
                raise TypeError(f"{type(controller).__name__} returned {cmd!r}, not a StimCommand")
            if cmd.amplitude is not None:
                mu = float(cmd.amplitude)
            last = getattr(controller, "last", None)
            z = scenario.impedance_at(t)
            amp = delivered_mA(mu, z, mode=impedance_mode, z0_kohm=z0_kohm)
            if amp_range is not None:
                amp = min(max(amp, amp_range[0]), amp_range[1])
            plant_cmd = replace(cmd, amplitude=amp, on=True if caps.stim.on_off else cmd.on)
            res = plant.step(period, plant_cmd)
            obs = res.observation
            b = obs.latest(beta_name)
            if b is not None:
                beta = b
            t_end = (k + 1) * period
            row = {
                "t_s": t, "t_end_s": t_end,
                "x1_in": getattr(last, "x1", None), "x1_in_uV": getattr(last, "x1_uV", None),
                "target_in_uV": getattr(last, "target_uV", scenario.target_at(t)),
                "error_in": getattr(last, "error", None),
                "theta": getattr(last, "theta", None), "theta_next": getattr(last, "theta_next", None),
                "mu_raw_mA": getattr(last, "mu_raw_mA", mu), "mu_mA": mu,
                "z_kohm": z, "drive": scenario.drive_at(t), "delivered_mA": amp,
                "stim_on": bool(res.stim.on), "stim_amplitude": res.stim.amplitude,
                "frequency_hz": res.stim.frequency_hz, "pulse_width_ms": res.stim.pulse_width_ms,
                "beta_end": beta, "beta_end_uV": None if beta is None else beta * scale,
                "target_end_uV": scenario.target_at(t_end),
            }
            row = {c: _f(row[c]) for c in COLUMNS}
            for c in COLUMNS:
                result.steps[c].append(row[c])
            if fh is not None:
                fh.write(json.dumps({"kind": "step", "k": k, "row": row}) + "\n")
                fh.flush()
            if pend is not None:
                try:
                    _save(pend, k, t_end, result, plant, controller, obs, beta, mu)
                except Exception as e:  # noqa: BLE001 - a checkpoint that can't be written: go on without it
                    pend.abort()
                    result.meta.setdefault("checkpoint_errors", []).append({"k": k, "error": f"{type(e).__name__}: {e}"})
                    warnings.warn(f"{rid}: checkpoint after step {k} not saved ({e}); the run goes on", stacklevel=1)
                pend = None
            if progress is not None:
                progress(k, n, row)
        result.complete = True
        if lane is not None:
            result.meta["checkpoints"] = {"resumed_from": resumed, "saved": len(lane.saved)}
        end = getattr(controller, "end", None)
        if callable(end):
            end(adapter.to_controller(obs))
    except BaseException:
        if pend is not None:
            pend.abort()
        if lane is not None:
            lane.close()
        raise
    finally:
        if fh is not None:
            fh.close()
        close = getattr(plant, "close", None)
        if callable(close):
            close()
    if done is not None:
        result.save(done)
        prog.unlink(missing_ok=True)  # the finished file holds every step
    if lane is not None:
        lane.finish()   # the finished run holds every step: its checkpoints have done their job
    return result


# ---------------------------------------------------------------- checkpoints

CHECKPOINT_FORMAT = "fleming2020selftuning-checkpoint/1"


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} isn't JSON")


def _code_sha256(controller: Any, plant: Any) -> str:
    """The source of this runner and of the controller's and plant's modules: a resumed run must
    continue with the code it started with."""
    digest = hashlib.sha256()
    files = {Path(__file__).resolve()}
    for obj in (controller, plant):
        src = inspect.getsourcefile(type(obj))
        if src:
            files.add(Path(src).resolve())
    for f in sorted(files):
        digest.update(f.name.encode() + b"\0" + f.read_bytes())
    return digest.hexdigest()


def _checkpointable(obj: Any) -> bool:
    return callable(getattr(obj, "save_checkpoint", None)) and callable(getattr(obj, "load_checkpoint", None))


def _save(pend: Any, k: int, t_end: float, result: ScenarioResult, plant: Any, controller: Any,
          obs: Observation, beta: Any, mu: float) -> None:
    """Write the run's state after step `k` into a pending checkpoint and commit it: the plant's
    and the controller's own state, the last observation, and every logged row."""
    (pend.path / "plant").mkdir(exist_ok=True)
    (pend.path / "controller").mkdir(exist_ok=True)
    pst = plant.save_checkpoint(pend.path / "plant")
    cst = controller.save_checkpoint(pend.path / "controller")
    names = sorted(obs.values)
    np.savez(pend.path / "obs.npz", **{f"v{i}": np.asarray(obs.values[nm]) for i, nm in enumerate(names)})
    state = {"format": CHECKPOINT_FORMAT, "run_id": result.run_id, "k": k, "beta": _f(beta), "mu": mu,
             "obs": {"t_start_s": obs.t_start_s, "t_end_s": obs.t_end_s, "names": names,
                     "specs": {nm: asdict(obs.specs[nm]) for nm in names}},
             "plant": pst, "controller": cst, "steps": result.steps}
    (pend.path / "scenario.json").write_text(json.dumps(state, default=_json_default))   # NaN stays NaN
    pend.commit(meta={"t_end_s": t_end})


def _resume(ck: Any, result: ScenarioResult, plant: Any, controller: Any) -> tuple:
    """Load a checkpoint written by `_save`: returns (obs, beta, mu, next step)."""
    st = ck.read_json("scenario.json")
    if st.get("format") != CHECKPOINT_FORMAT or st.get("run_id") != result.run_id:
        raise RuntimeError(f"{ck.path}: not a checkpoint of run {result.run_id}")
    k = int(st["k"])
    if any(len(st["steps"][c]) != k + 1 for c in COLUMNS):
        raise RuntimeError(f"{ck.path}: the logged steps don't end at step {k}")
    for c in COLUMNS:
        result.steps[c] = list(st["steps"][c])
    z = np.load(ck.path / "obs.npz", allow_pickle=False)
    o = st["obs"]
    obs = Observation(o["t_start_s"], o["t_end_s"], {nm: z[f"v{i}"] for i, nm in enumerate(o["names"])},
                      {nm: SignalSpec(**o["specs"][nm]) for nm in o["names"]})
    controller.load_checkpoint(ck.path / "controller", st["controller"])
    again = plant.load_checkpoint(ck.path / "plant", st["plant"])
    if isinstance(again, Observation):   # a plant that re-simulates the last step: it must match
        for nm, v in again.values.items():
            v = np.asarray(v)
            if nm in obs.values and v.size and not np.array_equal(np.asarray(obs.values[nm])[-v.size:], v):
                raise RuntimeError(f"resumed plant doesn't reproduce {nm} of step {k} from {ck.path}")
        if not math.isclose(again.t_end_s, obs.t_end_s, abs_tol=1e-9):
            raise RuntimeError(f"resumed plant is at t={again.t_end_s} s, the checkpoint at {obs.t_end_s} s")
    return obs, st["beta"], float(st["mu"]), k + 1


# ---------------------------------------------------------------- Table 2


TABLE2_CONTROLLERS = {"s1": ("off", "self_tuning", "p7", "p10", "p26"),
                      "s2": ("off", "self_tuning", "p10", "p40"),
                      "s3": ("self_tuning", "p10", "p40")}

TABLE2_DEFAULTS: dict[str, Any] = {
    "scenarios": ["s1", "s2", "s3"],
    "controllers": {k: list(v) for k, v in TABLE2_CONTROLLERS.items()},
    "dbs_off_from": {"s3": "s1"},
    "tau_theta_s": 0.1, "sigma": 0.00875, "theta0": 0.0,
    "control_period_s": 0.02, "integrator": "exact", "amplitude_range_mA": [0.0, 3.0],
    "error": "relative", "rectify": "half-wave",
    "impedance_mode": "voltage", "z0_kohm": Z0_KOHM,
    "mse_variant": "relative_signed", "power_reading": "pulse",
    "signal": "beta_arv", "signal_units": "uV", "amplitude_units": "mA", "read": "latest",
    "to_uV": None, "signal_map": {},
    "time_scale": 1.0, "run_dir": "runs/fleming2020selftuning", "run_missing": True,
    # checkpoints (pawtrace.checkpoint): where a stopped run resumes from. Under `pawtrace run`
    # they go to its store; otherwise to <run_dir>/checkpoints. Every 30 min of wall time by default.
    "checkpoints": True, "checkpoint_every_s": 1800.0, "checkpoint_every_steps": None, "checkpoint_keep": 3,
}


def make_controller(label: str, scenario: Scenario, config: Mapping[str, Any]) -> SelfTuningController:
    """Table 2's controllers by label: "self_tuning", "off", or "p<theta>" (e.g. "p10")."""
    cfg = {**TABLE2_DEFAULTS, **config}
    if not isinstance(label, str):
        raise TypeError(f"controller label {label!r} is not a string (a bare off in YAML is false: quote it)")
    if cfg["to_uV"] is None:
        raise ValueError("set to_uV: the plant's beta ARV units -> uV (ledger gap.uV_scale)")
    kw = dict(tau_theta_s=cfg["tau_theta_s"], sigma=cfg["sigma"], signal=cfg["signal"],
              units=cfg["signal_units"], to_uV=cfg["to_uV"], read=cfg["read"],
              control_period_s=cfg["control_period_s"],
              amplitude_range_mA=tuple(cfg["amplitude_range_mA"]),
              amplitude_units=cfg["amplitude_units"], error=cfg["error"], rectify=cfg["rectify"],
              integrator=cfg["integrator"])
    if label == "self_tuning":
        return SelfTuningController.self_tuning(scenario.target_uV, theta0=cfg["theta0"], label=label, **kw)
    if label == "off":
        return SelfTuningController.dbs_off(scenario.target_uV, **kw)
    if label.startswith("p"):
        try:
            theta = float(label[1:])
        except ValueError:
            raise ValueError(f"unknown controller label {label!r}") from None
        return SelfTuningController.proportional(theta, scenario.target_uV, label=label, **kw)
    raise ValueError(f"unknown controller label {label!r}")


def _resolve(run_dir: str | Path) -> Path:
    p = Path(run_dir)
    return p if p.is_absolute() else REPO_ROOT / p


def run_table2(config: Mapping[str, Any], seed: int, plant_factory: PlantFactory | None = None,
               *, restart: bool = False, fresh: bool = False) -> dict[str, dict]:
    """Run or load every (scenario, controller) of the config; return the table2 panel series.

    With `run_missing` false (or no `plant_factory`) only finished saved runs are used; missing
    ones give NaN. Run ids: `<scenario id>-<label>-s<seed>` in `run_dir` (relative to the repo).
    A run that was stopped resumes from its newest checkpoint (`checkpoints`); `fresh` (or
    `pawtrace run --fresh`) deletes its checkpoints and progress file and starts it over.
    """
    cfg = {**TABLE2_DEFAULTS, **config}
    run_dir = _resolve(cfg["run_dir"])
    store = None
    if cfg["checkpoints"] and cfg["run_missing"] and plant_factory is not None:
        from pawtrace.checkpoint import for_run

        store = for_run(default_root=run_dir / "checkpoints", every_s=cfg["checkpoint_every_s"],
                        every_steps=cfg["checkpoint_every_steps"], keep=int(cfg["checkpoint_keep"]), fresh=fresh)
    scale = float(cfg["time_scale"])
    results: dict[str, dict[str, ScenarioResult | None]] = {}
    scen: dict[str, Scenario] = {}
    for sid in cfg["scenarios"]:
        sc = SCENARIOS[sid].scaled(scale)
        scen[sid] = sc
        results[sid] = {}
        for label in cfg["controllers"][sid]:
            ctrl = make_controller(label, sc, cfg)
            rid = f"{sc.id}-{label}-s{seed}"
            res = None
            if cfg["run_missing"] and plant_factory is not None:
                res = run_scenario(plant_factory, ctrl, sc, seed=seed, out_dir=run_dir, run_id=rid,
                                   impedance_mode=cfg["impedance_mode"], z0_kohm=cfg["z0_kohm"],
                                   signal_map=cfg["signal_map"], reuse=True, restart=restart or fresh,
                                   checkpoints=store)
            else:   # saved runs only, checked against this config (and the plant, when given)
                res = run_scenario(plant_factory, ctrl, sc, seed=seed, out_dir=run_dir, run_id=rid,
                                   impedance_mode=cfg["impedance_mode"], z0_kohm=cfg["z0_kohm"],
                                   signal_map=cfg["signal_map"], load_only=True)
            results[sid][label] = res if res is not None and res.complete else None
    offs = {}
    for sid in results:
        src = sid if "off" in results[sid] else cfg["dbs_off_from"].get(sid)
        offs[sid] = results.get(src, {}).get("off") if src else None
    return panel_series(results, offs, scenarios=scen, mse_variant=cfg["mse_variant"],
                        power_reading=cfg["power_reading"])


def panel_series(results: Mapping[str, Mapping[str, ScenarioResult | None]],
                 dbs_off: Mapping[str, ScenarioResult | None], *,
                 scenarios: Mapping[str, Scenario] | None = None,
                 mse_variant: str = "relative_signed", power_reading: str = "pulse") -> dict[str, dict]:
    """The table2 panel's series (pawtrace JSON form) from runs keyed [scenario][label].

    `dbs_off[scenario]` is the DBS-off run each scenario's MSE % is taken against (scored with
    that scenario's targets). Labels other than "off" become table rows; a missing run is NaN.
    """
    if mse_variant not in MSE_VARIANTS or power_reading not in POWER_READINGS:
        raise ValueError(f"mse_variant in {MSE_VARIANTS}, power_reading in {POWER_READINGS}")
    out: dict[str, dict] = {}
    status_x, status_y = [], []
    for sid, runs in results.items():
        sc = (scenarios or {}).get(sid)
        off = dbs_off.get(sid)
        labels = [lab for lab in runs if lab != "off"]
        mse, pw = [], {r: [] for r in POWER_READINGS}
        for lab in labels:
            r = runs[lab]
            s = score(r, scenario=sc or r.scenario, dbs_off=off) if r is not None else None
            mse.append(s["mse_pct"][mse_variant] if s and s["mse_pct"] else math.nan)
            for reading in POWER_READINGS:
                pw[reading].append(s["power_uW"][reading] if s else math.nan)
        for lab, r in runs.items():
            status_x.append(f"{sid}.{lab}")
            status_y.append(1.0 if r is not None and r.complete else 0.0)
        out[f"{sid}_mse_pct"] = {"x": labels, "y": [_f(v) for v in mse], "kind": "table"}
        out[f"{sid}_power_uW"] = {"x": labels, "y": [_f(v) for v in pw[power_reading]], "kind": "table"}
        for reading in POWER_READINGS:
            out[f"{sid}_power_{reading}_uW"] = {"x": labels, "y": [_f(v) for v in pw[reading]], "kind": "table"}
    out["runs"] = {"x": status_x, "y": status_y, "kind": "table"}
    return out
