# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""NEURON reference runs of the whole network for the twin's parity checks (Python 3.8, the
module's ``.venv``). Each run executes one of the authors' scripts as published (plus our patches,
as ``runner.py`` applies them) in a work folder, with numpy seeded first like ``_boot.py``; we only
hook two PyNN calls to add recorders and to dump what we need.

    .venv/bin/python -I twin/neuron_net.py net --out DIR --seed S --tstop MS [--perturb-mv EPS]
    .venv/bin/python -I twin/neuron_net.py dbs --out DIR --seed S --ss FILE --controller constant:2.5|pi [--runtime-ms 3520]

``net`` (parity step b): the steady-state script from t = 0, stopped at ``--tstop``: the initial
state of every cell (after PyNN's initialisation), every spike, a few voltage traces, the STN
synaptic currents (the LFP), and the exact noise the run drew (SynNoise currents, the
NoisyCurrentSource amplitudes), so the twin can replay the same realisation.
``--perturb-mv`` shifts cortical neuron 0's soma by EPS mV at t = 0: the NEURON-vs-NEURON chaos floor.

``dbs`` (parity step c): the DBS script from a steady state with the Constant controller
(``constant:<mA>``, via our patch 0001) or the script's own PI controller (``pi``): spikes of every
population, the STN LFP and the controller's beta / amplitude history.
"""
import json
import os
import runpy
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GLUE = os.path.dirname(HERE)
sys.path.insert(0, GLUE)

import numpy as np  # noqa: E402

POPS = ["Cortical_Pop", "Interneuron_Pop", "STN_Pop", "GPe_Pop", "GPi_Pop", "Thalamic_Pop"]
PROJ = ["prj_CorticalAxon_Interneuron", "prj_Interneuron_CorticalSoma", "prj_CorticalSTN", "prj_STNGPe", "prj_GPeGPe",
        "prj_GPeSTN", "prj_StriatalGPe", "prj_STNGPi", "prj_GPeGPi", "prj_GPiThalamic", "prj_ThalamicCortical",
        "prj_CorticalThalamic"]


def _work(out, ss=None):
    import runner  # our glue (Python 3.8): work folders of symlinks to .upstream
    work = runner.workdir(os.path.join(out, "work"))
    if ss is not None:
        shutil.copyfile(ss, os.path.join(str(work), "steady_state.bin"))
    os.chdir(str(work))
    sys.path.insert(0, str(work))
    return runner, str(work)


def _spike_recorders(h, g):
    """One (times, ids) pair per spike source group, at the thresholds the network's NetCons use."""
    recs = {}

    def add(key, cells, seg_of, thr):
        tv, iv = h.Vector(), h.Vector()
        ncs = []
        for i, cell in enumerate(cells):
            seg = seg_of(cell._cell)
            nc = h.NetCon(seg._ref_v, None, sec=seg.sec)
            nc.threshold = thr
            nc.record(tv, iv, i)
            ncs.append(nc)
        recs[key] = (tv, iv, ncs)
    add("ctx_soma", g["Cortical_Pop"], lambda c: c.soma(0.5), 10.0)
    add("ctx_mid", g["Cortical_Pop"], lambda c: c.middle_node(0.5), -10.0)
    add("ctx_coll", g["Cortical_Pop"], lambda c: c.collateral(0.5), 10.0)
    for key, pop in (("int", "Interneuron_Pop"), ("stn", "STN_Pop"), ("gpe", "GPe_Pop"), ("gpi", "GPi_Pop"),
                     ("thal", "Thalamic_Pop")):
        add(key, g[pop], lambda c: c.soma(0.5), 10.0)
    return recs


def _spikes_out(recs):
    out = {}
    for k, (tv, iv, _) in recs.items():
        out["spk_%s_t" % k] = np.array(tv)
        out["spk_%s_i" % k] = np.array(iv).astype(np.int32)
    return out


def _state(g):
    """Every cell's membrane state, in the twin's layout (cortical nodes in chain order)."""
    out = {}
    cols = {"v": [], "m": [], "h": [], "n": [], "mk": [], "hk": []}
    soma = {"sm": [], "sh": [], "sn": [], "sp": []}
    for cell in g["Cortical_Pop"]:
        c = cell._cell
        secs = [c.soma, c.ais] + [s for pair in zip(c.myelin, c.node) for s in pair] + [c.collateral]
        row = {k: [] for k in cols}
        for sec in secs:
            for seg in sec:
                row["v"].append(seg.v)
                if sec is c.soma:
                    for k in ("m", "h", "n", "mk", "hk"):
                        row[k].append(np.nan)
                    continue
                row["m"].append(seg.cortical_axon_i_na.m)
                row["h"].append(seg.cortical_axon_i_na.h)
                row["n"].append(seg.cortical_axon_i_kv.n if hasattr(seg, "cortical_axon_i_kv") else np.nan)
                row["mk"].append(seg.cortical_axon_i_kd.m if hasattr(seg, "cortical_axon_i_kd") else np.nan)
                row["hk"].append(seg.cortical_axon_i_kd.h if hasattr(seg, "cortical_axon_i_kd") else np.nan)
        for k in cols:
            cols[k].append(row[k])
        s = c.soma(0.5)
        soma["sm"].append(s.cortical_soma_i_na.m)
        soma["sh"].append(s.cortical_soma_i_na.h)
        soma["sn"].append(s.cortical_soma_i_k.n)
        soma["sp"].append(s.cortical_soma_i_m.p)
    for k, v in cols.items():
        out["ctx_" + k] = np.array(v)
    for k, v in soma.items():
        out["ctx_" + k] = np.array(v)
    spec = {"int": ("Interneuron_Pop", [("interneuron_i_na", "m"), ("interneuron_i_na", "h"), ("interneuron_i_k", "n")]),
            "stn": ("STN_Pop", [("stn", x) for x in "m h n p q c d1 d2 a b r".split()]),
            "gpe": ("GPe_Pop", [("GPeA", x) for x in "m h n p q r".split()]),
            "gpi": ("GPi_Pop", [("GPeA", x) for x in "m h n p q r".split()]),
            "thal": ("Thalamic_Pop", [("thalamic_i_na_k", "h"), ("thalamic_i_t", "r")])}
    for key, (pop, fields) in spec.items():
        segs = [cell._cell.soma(0.5) for cell in g[pop]]
        out[key + "_v"] = np.array([s.v for s in segs])
        for mech, var in fields:
            out["%s_%s" % (key, var)] = np.array([getattr(getattr(s, mech), var) for s in segs])
        if key in ("stn", "gpe", "gpi"):
            out[key + "_cai"] = np.array([s.cai for s in segs])
    return out


def net(out, seed, tstop, perturb):
    _, work = _work(out)
    np.random.seed(seed)
    import pyNN.neuron as sim
    from neuron import h
    box = {}

    def hooked_ss(tstop_ss):
        g = sys._getframe(1).f_globals
        recs = _spike_recorders(h, g)
        vrec = {}
        for key, pop in (("ctx", "Cortical_Pop"), ("int", "Interneuron_Pop"), ("stn", "STN_Pop"), ("gpe", "GPe_Pop"),
                         ("gpi", "GPi_Pop"), ("thal", "Thalamic_Pop")):
            for i in range(5):
                vrec["v_%s_%d" % (key, i)] = h.Vector().record(g[pop][i]._cell.soma(0.5)._ref_v)
        for i in range(5):
            vrec["v_ctxcoll_%d" % i] = h.Vector().record(g["Cortical_Pop"][i]._cell.collateral(0.5)._ref_v)
        stn_i = [(h.Vector().record(c._cell.AMPA._ref_i, 0.5), h.Vector().record(c._cell.GABAa._ref_i, 0.5)) for c in g["STN_Pop"]]
        noise = {}
        for key, pop in (("ctx", "Cortical_Pop"), ("int", "Interneuron_Pop"), ("thal", "Thalamic_Pop")):
            noise[key] = [h.Vector().record(c._cell.noise._ref_i) for c in g[pop]]

        def at_init():
            if perturb:
                g["Cortical_Pop"][0]._cell.soma(0.5).v += perturb
            box["init"] = _state(g)
        fih = h.FInitializeHandler(2, at_init)  # after PyNN's own initialiser (type 1)
        sim.run_until(tstop)
        data = dict(box["init"])
        data.update(_spikes_out(recs))
        data.update({k: np.array(v) for k, v in vrec.items()})
        data["stn_ampa_i"] = np.array([np.array(a) for a, _ in stn_i])
        data["stn_gabaa_i"] = np.array([np.array(b) for _, b in stn_i])
        n0, n1 = int(round(50 / 0.01)), int(round(250 / 0.01)) + 2
        for key, vs in noise.items():
            # recorded at t_{n+1}: the SynNoise current of step n; keep the stretch where it is on
            data["synnoise_%s" % key] = np.array([np.array(v)[n0:n1] for v in vs])
        data["synnoise_n0"] = n0
        for key, src in (("ctx", "Cortical_Pop_Membrane_Noise"), ("int", "Interneuron_Pop_Membrane_Noise")):
            data["noise_%s_amp" % key] = np.array([np.asarray(s.amplitudes, float) for s in g[src]])
            data["noise_%s_times" % key] = np.asarray(g[src][0].times, float)
        for p in PROJ:
            prj = g[p]
            data[p] = np.array([[c.presynaptic_index, c.postsynaptic_index, c.nc.weight[0], c.nc.delay] for c in prj.connections])
        for k in ("STN_recording_electrode_1_distances", "STN_recording_electrode_2_distances", "collateral_rx"):
            data[k] = np.asarray(g[k], float)
        data["meta"] = json.dumps({"seed": seed, "tstop": tstop, "perturb_mv": perturb, "celsius": h.celsius, "dt": h.dt,
                                   "v_init_hoc": h.v_init})
        np.savez(os.path.join(out, "net.npz"), **data)
        print("net: saved %s" % os.path.join(out, "net.npz"))
        sys.stdout.flush()
        os._exit(0)  # stop the script here (no steady state written)

    sim.run_to_steady_state = hooked_ss
    runpy.run_path(os.path.join(work, "run_CBG_Model_to_SS.py"), run_name="__main__")


def dbs(out, seed, ss, controller, runtime_ms):
    runner, work = _work(out, ss)
    env = {"FLEMING_RUNTIME_MS": repr(float(runtime_ms)), "FLEMING_OUTPUT_DIR": os.path.join(out, "output"),
           "FLEMING_REC_INTERVAL_MS": "0.5"}
    if controller == "pi":
        label = "standard_PID_Controller/Kp=%f, Ti=%f, Td=%f" % (0.23, 0.2, 0.0)
    else:
        amp = float(controller.split(":")[1])
        env.update(FLEMING_CONTROLLER="constant", FLEMING_CONSTANT_AMPLITUDE=repr(amp))
        label = "Constant_Controller/%f%s" % (amp, "mA")
    from pathlib import Path
    runner._write_constant_drive(Path(work), env)  # beta drive held at the steady-state level
    os.environ.update(env)
    os.makedirs(os.path.join(out, "output", "Controller_Simulations", "Amp", label, "STN_Pop"), exist_ok=True)
    np.random.seed(seed)
    import pyNN.neuron as sim
    from neuron import h
    box = {}
    orig_run_until, orig_end = sim.run_until, sim.end

    def hooked_run_until(tstop, run_from_steady_state=False):
        r = orig_run_until(tstop, run_from_steady_state=run_from_steady_state)
        if run_from_steady_state:
            box["g"] = sys._getframe(1).f_globals
            box["recs"] = _spike_recorders(h, box["g"])
            box["t0"] = h.t
        return r

    def hooked_end(*a, **k):
        g = box["g"]
        c = g["controller"]
        data = _spikes_out(box["recs"])
        data["lfp"] = np.asarray(g["STN_LFP"], float)
        data["beta"] = np.asarray(c.get_state_history(), float)
        data["amp"] = np.asarray(c.get_output_history(), float)
        data["call_t_s"] = np.asarray(c.get_sample_times(), float)
        data["meta"] = json.dumps({"seed": seed, "ss": ss, "controller": controller, "runtime_ms": runtime_ms,
                                   "t_restore": box["t0"], "t_end": h.t})
        with open(os.path.join(out, "dbs.tmp.npz"), "wb") as fh:  # renamed whole: dbs.npz means the run finished
            np.savez(fh, **data)
        os.replace(os.path.join(out, "dbs.tmp.npz"), os.path.join(out, "dbs.npz"))
        shutil.rmtree(os.path.join(out, "output", "Controller_Simulations", "Amp", label, "STN_Pop"), ignore_errors=True)
        print("dbs: saved %s" % os.path.join(out, "dbs.npz"))
        sys.stdout.flush()
        os._exit(0)  # the script's own end(); nothing after it but our dump

    sim.run_until, sim.end = hooked_run_until, hooked_end
    runpy.run_path(os.path.join(work, "run_CBG_Model_Amplitude_Modulation_Controller.py"), run_name="__main__")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["net", "dbs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tstop", type=float, default=1500.0)
    ap.add_argument("--perturb-mv", type=float, default=0.0)
    ap.add_argument("--ss")
    ap.add_argument("--controller", default="constant:0")
    ap.add_argument("--runtime-ms", type=float, default=3520.0)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.argv = [sys.argv[0], "neuron"]  # the scripts' documented command line: python <script> neuron
    if a.mode == "net":
        net(out, a.seed, a.tstop, a.perturb_mv)
    else:
        dbs(out, a.seed, os.path.abspath(a.ss), a.controller, a.runtime_ms)
