# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Does the cortical membrane noise reach the cells after the steady-state restore? (NEURON side)

    .venv/bin/python -I twin/parity/noise_probe.py --out DIR --seed S --ss FILE [--runtime-ms 40]

Runs the DBS script from a steady state like ``neuron_net.py dbs`` (DBS off) and records, for the
first few cortical and interneuron noise sources, the noise vector PyNN generated (its first values)
and the IClamp amplitude NEURON actually applies at every step. Writes DIR/probe.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # extras/fleming2020
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # twin
import neuron_net  # noqa: E402

N_SRC = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ss", required=True)
    ap.add_argument("--runtime-ms", type=float, default=40.0, help="ms recorded after the restore")
    ap.add_argument("--generated-only", action="store_true", help="save the noise PyNN generated and stop before the restore")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    ss = os.path.abspath(a.ss)
    sys.argv = [sys.argv[0], "neuron"]
    runner, work = neuron_net._work(out, ss)
    env = {"FLEMING_RUNTIME_MS": "3520.0", "FLEMING_OUTPUT_DIR": os.path.join(out, "output"),
           "FLEMING_REC_INTERVAL_MS": "0.5", "FLEMING_CONTROLLER": "constant", "FLEMING_CONSTANT_AMPLITUDE": "0.0"}
    from pathlib import Path
    runner._write_constant_drive(Path(work), env)
    os.environ.update(env)
    os.makedirs(os.path.join(out, "output", "Controller_Simulations", "Amp", "Constant_Controller/0.000000mA",
                             "STN_Pop"), exist_ok=True)
    np.random.seed(a.seed)
    import pyNN.neuron as sim
    from neuron import h
    orig_run_until = sim.run_until

    def hooked_run_until(tstop, run_from_steady_state=False):
        if run_from_steady_state and a.generated_only:
            g = sys._getframe(1).f_globals
            data = {name: np.array([np.asarray(src.amplitudes, float)[:50] for src in g[name][:N_SRC]])
                    for name in ("Cortical_Pop_Membrane_Noise", "Interneuron_Pop_Membrane_Noise")}
            data["times"] = np.asarray(g["Cortical_Pop_Membrane_Noise"][0].times, float)[:50]
            np.savez(os.path.join(out, "generated.npz"), **data)
            print("probe: saved generated noise", flush=True)
            os._exit(0)
        r = orig_run_until(tstop, run_from_steady_state=run_from_steady_state)
        if not run_from_steady_state:
            return r
        # Right after the restore (the script's first call runs one step): read the applied IClamp
        # amplitudes step by step for the first stretch, then dump and stop. Record vectors can't be
        # added before the restore (SaveState checks its play/record list), so we step by hand.
        g = sys._getframe(1).f_globals
        srcs = {}
        for name in ("Cortical_Pop_Membrane_Noise", "Interneuron_Pop_Membrane_Noise"):
            for i, src in enumerate(g[name][:N_SRC]):
                for j, ic in enumerate(src._h_iclamps.values()):
                    srcs["%s_%d_%d" % (name, i, j)] = (ic, np.asarray(src.amplitudes, float), np.asarray(src.times, float))
        dt = 0.5  # half the noise's 1 ms step
        n = int(round(a.runtime_ms / dt))
        ts, amps = np.zeros(n), np.zeros((len(srcs), n))
        t_next = h.t
        for k in range(n):
            t_next += dt
            sim.simulator.state.parallel_context.psolve(t_next)  # no re-binding of the sources' play
            ts[k] = h.t
            amps[:, k] = [ic.amp for ic, _, _ in srcs.values()]
        data = {"t": ts}
        for r_, (key, (ic, gen, times)) in enumerate(srcs.items()):
            sel = (times >= ts[0] - 1.0) & (times <= ts[-1] + 1.0)
            data[key + "_applied"] = amps[r_]
            data[key + "_generated"] = gen[sel]
            data[key + "_times"] = times[sel]
        data["meta"] = json.dumps({"seed": a.seed, "ss": ss, "runtime_ms": a.runtime_ms, "t_after_restore": float(ts[0])})
        np.savez(os.path.join(out, "probe.npz"), **data)
        print("probe: saved %s" % os.path.join(out, "probe.npz"))
        sys.stdout.flush()
        os._exit(0)

    sim.run_until = hooked_run_until
    runpy.run_path(os.path.join(work, "run_CBG_Model_Amplitude_Modulation_Controller.py"), run_name="__main__")


if __name__ == "__main__":
    main()
