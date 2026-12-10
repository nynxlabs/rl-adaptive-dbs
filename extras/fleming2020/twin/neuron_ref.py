# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""NEURON reference runs for the JAX twin's parity checks (runs in ``extras/fleming2020/.venv``,
Python 3.8, with the authors' code in ``.upstream/``).

    .venv/bin/python -I twin/neuron_ref.py cells --out DIR

``cells``: every cell type alone, built with the authors' own classes
(``Cortical_Basal_Ganglia_Cell_Classes.py``), under fixed current clamps, synaptic events and DBS
pulses. Writes one ``<case>.npz`` per protocol: the voltage of chosen compartments at every time
step, and spike times at the thresholds the network uses (10 mV; -10 mV on the cortical middle
axon node, as the authors' PyNN overlay sets).

Nothing here changes the model: each case builds a fresh cell with the published parameters, then
adds only probes (IClamp / NetStim / Vector.play), the way the authors' scripts drive the network.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = os.environ.get("FLEMING_UPSTREAM", os.path.join(os.path.dirname(HERE), ".upstream"))
os.chdir(UPSTREAM)  # neuron loads x86_64/.libs/libnrnmech.so (the model's mechanisms) from the cwd
sys.path.insert(0, UPSTREAM)

import numpy as np  # noqa: E402
from neuron import h  # noqa: E402

import Cortical_Basal_Ganglia_Cell_Classes as C  # noqa: E402

DT = 0.01
h.load_file("stdrun.hoc")


def _cortical(**over):
    p = dict(C.Cortical_Neuron_Type.default_parameters)
    p["soma_bias_current_amp"] = 0.245  # the network's value (run scripts)
    p.update(over)
    return C.Cortical_Neuron(**p)


def _simple(cls, typ, **over):
    p = dict(typ.default_parameters)
    p.update(over)
    return cls(**p)


def build(kind):
    """A cell of `kind` with the network's bias currents (run scripts) and its spike sources."""
    if kind == "cortical":
        c = _cortical()
        sources = {"soma": (c.soma(0.5), 10.0), "middle_node": (c.middle_node(0.5), -10.0),
                   "collateral": (c.collateral(0.5), 10.0)}
    elif kind == "interneuron":
        c = _simple(C.Interneuron, C.Interneuron_Type, bias_current_amp=0.070)
        sources = {"soma": (c.soma(0.5), 10.0)}
    elif kind == "stn":
        c = _simple(C.STN_Neuron, C.STN_Neuron_Type, bias_current=-0.125)
        sources = {"soma": (c.soma(0.5), 10.0)}
    elif kind in ("gpe", "gpi"):
        c = _simple(C.GP_Neuron, C.GP_Neuron_Type, bias_current=-0.009 if kind == "gpe" else 0.006)
        sources = {"soma": (c.soma(0.5), 10.0)}
    elif kind == "thalamic":
        c = _simple(C.Thalamic_Neuron, C.Thalamic_Neuron_Type)
        sources = {"soma": (c.soma(0.5), 10.0)}
    else:
        raise ValueError(kind)
    if hasattr(c, "noise"):
        c.noise.std = 0.0  # SynNoise draws normrand during 50-250 ms; the cell checks run it noise-free
    return c, sources


def run_case(name, kind, tstop, steps=(), events=(), dbs=None, gpe_dbs=None, record_all=False, out="."):
    """steps: (t_on, t_off, amp_nA) extra current clamps on the soma.
    events: (receptor, weight_uS, [times]) synaptic events, one NetCon each from a VecStim.
    dbs: (amp_mA, rx_row) cortical collateral DBS at 130 Hz from t=10 ms (script's generate_DBS_Signal).
    gpe_dbs: (onset_ms, n_pulses) 100 nA GP pulses through the cell's DBS IClamp, as the script plays them."""
    cell, sources = build(kind)
    soma = cell.soma
    keep = []
    for (t0, t1, amp) in steps:
        ic = h.IClamp(0.5, sec=soma)
        ic.delay, ic.dur, ic.amp = t0, t1 - t0, amp
        keep.append(ic)
    for (rec, w, times) in events:
        vs = h.VecStim()
        tv = h.Vector(list(times))
        vs.play(tv)
        nc = h.NetCon(vs, getattr(cell, rec))
        nc.weight[0], nc.delay = w, 0.0
        keep += [vs, tv, nc]
    signal = None
    if dbs is not None:
        from run_CBG_Model_Amplitude_Modulation_Controller import generate_DBS_Signal
        amp, rx = dbs
        for i, seg in enumerate(cell.collateral):
            seg.xtra.rx = float(rx[i])
        sig, times, _ = generate_DBS_Signal(start_time=10 + DT, stop_time=tstop, dt=DT, amplitude=-amp,
                                            frequency=130.0, pulse_width=0.06, offset=0)
        sig = np.hstack(([0.0, 0.0], sig))
        times = np.hstack(([0.0, 10.0], times))
        sv, tv = h.Vector(sig), h.Vector(times)
        sv.play(h._ref_is_xtra, tv, 1)
        keep += [sv, tv]
        signal = (times, sig)
    if gpe_dbs is not None:
        from run_CBG_Model_Amplitude_Modulation_Controller import generate_DBS_Signal
        sig, times, _ = generate_DBS_Signal(start_time=10 + DT, stop_time=tstop, dt=DT, amplitude=100.0,
                                            frequency=130.0, pulse_width=0.06, offset=0)
        sig = np.hstack(([0.0, 0.0], sig))
        times = np.hstack(([0.0, 10.0], times))
        sv, tv = h.Vector(sig), h.Vector(times)
        sv.play(cell.DBS_stim._ref_amp, tv, 1)
        keep += [sv, tv]
        signal = (times, sig)
    # recordings
    recs = {}
    if kind == "cortical":
        secs = [cell.soma, cell.ais] + [s for pair in zip(cell.myelin, cell.node) for s in pair] + [cell.collateral]
        if record_all:
            for sec in secs:
                for j, seg in enumerate(sec):
                    recs["%s_%d" % (sec.name().split(".")[-1], j)] = seg._ref_v
        else:
            recs.update(soma=cell.soma(0.5)._ref_v, ais=cell.ais(0.5)._ref_v,
                        middle_node=cell.middle_node(0.5)._ref_v, collateral=cell.collateral(0.5)._ref_v,
                        coll_0=cell.collateral(0.5 / 11)._ref_v, coll_10=cell.collateral(1 - 0.5 / 11)._ref_v)
    else:
        recs["soma"] = soma(0.5)._ref_v
    if kind in ("stn", "gpe", "gpi"):
        recs["cai"] = soma(0.5)._ref_cai
    for rec in ("AMPA", "GABAa"):
        recs[rec + "_i"] = getattr(cell, rec)._ref_i
    vecs = {}
    for k, ref in recs.items():
        vecs[k] = h.Vector()
        vecs[k].record(ref)
    spikes = {}
    for k, (seg, thr) in sources.items():
        nc = h.NetCon(seg._ref_v, None, sec=seg.sec)
        nc.threshold = thr
        spikes[k] = h.Vector()
        nc.record(spikes[k])
        keep.append(nc)
    tvec = h.Vector()
    tvec.record(h._ref_t)
    h.dt = DT
    h.steps_per_ms = 1.0 / DT
    h.tstop = tstop
    h.finitialize(-68.0)
    h.continuerun(tstop)
    data = {k: np.array(v) for k, v in vecs.items()}
    data.update({"spk_" + k: np.array(v) for k, v in spikes.items()})
    data["t"] = np.array(tvec)
    if signal is not None:
        data["sig_times"], data["sig"] = signal
    meta = {"kind": kind, "tstop": tstop, "steps": steps, "events": [(r, w, list(t)) for r, w, t in events],
            "dbs": None if dbs is None else [dbs[0], list(map(float, dbs[1]))], "gpe_dbs": gpe_dbs,
            "celsius": h.celsius, "v_init": -68.0, "dt": DT}
    np.savez(os.path.join(out, name + ".npz"), meta=json.dumps(meta), **data)
    print(name, {k: len(v) for k, v in spikes.items()})


def collateral_rx():
    """The scripts' transfer resistances (MOhm) from each cortical collateral segment to the stimulating electrode."""
    d = np.loadtxt("cortical_collateral_electrode_distances.txt", delimiter=",")
    sigma = 0.27
    rho = 1 / (sigma * 1e-2)
    return (rho / (4 * np.pi)) * (1 / d) * 0.01


def cells(out):
    os.makedirs(out, exist_ok=True)
    rx = collateral_rx()
    near = int(np.argmax(rx.max(axis=1)))
    syn = [("AMPA", 0.12, [20, 25.3, 25.5, 80, 140.2]), ("GABAa", 0.111111, [50, 50.1, 200, 202.5])]
    T = 300.0
    for kind in ("cortical", "interneuron", "stn", "gpe", "gpi", "thalamic"):
        run_case(kind + "_bias", kind, T, out=out)
        run_case(kind + "_steps", kind, T, steps=[(50, 150, 0.1), (200, 260, -0.05)], out=out)
        run_case(kind + "_syn", kind, T, events=syn, out=out)
    run_case("cortical_steps_all", "cortical", 120.0, steps=[(20, 80, 0.2)], record_all=True, out=out)
    run_case("thalamic_rebound", "thalamic", T, steps=[(50, 150, -3.0)], out=out)
    # the network drives the thalamus through AMPA at 5 uS (cortex) and GABAa at 3 uS (GPi)
    run_case("thalamic_drive", "thalamic", T, events=[("AMPA", 5.0, [30, 60, 60.2, 90, 160, 161, 230]),
                                                     ("GABAa", 3.0, [100, 104, 108, 112])], out=out)
    for amp in (1.0, 2.5):
        run_case("cortical_dbs_%gmA" % amp, "cortical", 200.0, dbs=(amp, rx[near]), out=out)
    run_case("cortical_dbs_far_2.5mA", "cortical", 200.0, dbs=(2.5, rx[int(np.argmin(rx.max(axis=1)))]), out=out)
    run_case("gpe_dbs", "gpe", 200.0, gpe_dbs=True, out=out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(os.path.join(HERE, a.out)) if not os.path.isabs(a.out) else a.out
    if a.mode == "cells":
        cells(out)
