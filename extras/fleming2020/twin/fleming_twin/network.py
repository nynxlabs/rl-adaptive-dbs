# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""The whole network, batched over copies: one ``lax.scan`` step per dt.

Populations (100 cells each): cortical pyramidal (cable), interneurons, STN, GPe, GPi, thalamus,
plus the striatal spike trains (Striatal_Spike_Times.npy). Connections, weights and delays come
from the authors' ``*_Connections.txt`` files (read from .upstream at run time); cell positions and
electrode distances from their position files, as Electrode_Distances.py computes them.

Per step n (NEURON's fixed-step order, as the parity checks pin it):
1. threshold crossings of v_n start spikes at t_n (10 mV; -10 mV on the cortical middle node);
2. spikes that left their source D steps ago arrive (delays are whole steps) and transmitter
   pulses that end now switch off, in order of their exact times (``synapse.deliver``);
3. currents at v_n, electrode inputs read at t_n + dt/2, backward Euler to v_{n+1};
4. gates at v_{n+1}; synaptic R at t_{n+1}.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

from . import cable, cells, precision, synapse

N = 100
DT = 0.01
H = 401  # spike history slots: longest delay (4 ms) + 1
UPSTREAM = os.environ.get("FLEMING_UPSTREAM", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".upstream"))

# (file, source, target population, receptor); the files carry each connection's weight and delay
PROJECTIONS = {
    "ctx_int": ("CorticalAxonInterneuron_Connections.txt", "ctx_mid", "int", "A"),
    "int_ctx": ("InterneuronCortical_Connections.txt", "int", "ctx", "G"),
    "ctx_stn": ("CorticalSTN_Connections.txt", "ctx_coll", "stn", "A"),
    "stn_gpe": ("STNGPe_Connections.txt", "stn", "gpe", "A"),
    "gpe_gpe": ("GPeGPe_Connections.txt", "gpe", "gpe", "G"),
    "gpe_stn": ("GPeSTN_Connections.txt", "gpe", "stn", "G"),
    "str_gpe": ("StriatalGPe_Connections.txt", "str", "gpe", "G"),
    "stn_gpi": ("STNGPi_Connections.txt", "stn", "gpi", "A"),
    "gpe_gpi": ("GPeGPi_Connections.txt", "gpe", "gpi", "G"),
    "gpi_thal": ("GPiThalamic_Connections.txt", "gpi", "thal", "G"),
    "thal_ctx": ("ThalamicCorticalSoma_Connections.txt", "thal", "ctx", "A"),
    # cortex -> thalamus has weight 0 (the scripts' syn_CorticalThalamic): its synapse stays at R = 0
}
THRESHOLD = {"ctx_soma": 10.0, "ctx_mid": -10.0, "ctx_coll": 10.0, "int": 10.0, "stn": 10.0, "gpe": 10.0, "gpi": 10.0,
             "thal": 10.0}
SOURCES = ("ctx_mid", "ctx_coll", "int", "stn", "gpe", "gpi", "thal")  # those with outgoing connections
BIAS_NA = {"ctx": 0.245, "int": 0.070, "stn": -0.125, "gpe": -0.009, "gpi": 0.006, "thal": 0.0}
NOISE_SD_NA = 0.005      # NoisyCurrentSource on cortex and interneurons, a new value every 1 ms
SYNNOISE = dict(t_on=50.0, t_off=250.0, std=0.2, f0=0.0, f1=0.3, torn=500.0, r=60.0)  # SynNoise.mod defaults, f1 by the classes
SIGMA = 0.27             # S/m, the scripts' tissue conductivity
STIM_ELECTRODE = np.array([0.0, 0.0, 250.0])
REC_ELECTRODES = (np.array([0.0, -1500.0, 250.0]), np.array([0.0, 1500.0, 250.0]))
LFP_EVERY = 50           # the scripts record every 0.5 ms
# The arrivals' reductions over each target's sources (and the gathers that feed them, which XLA lays out
# as transposes) are kept out of the fusions that step the cells and synapses: on a GPU, XLA otherwise
# merges them into a few large fusions emitted as a transpose or reduction, which run the cells' float64
# arithmetic on far fewer threads than a plain elementwise fusion (round-1 profile: 19% of a step at 256
# copies). The barrier changes no arithmetic. FLEMING_TWIN_SPLIT=0 turns it off (for timing).
SPLIT_ARRIVALS = os.environ.get("FLEMING_TWIN_SPLIT", "1") != "0"


@dataclass
class Topology:
    proj: dict = field(default_factory=dict)     # name -> dict(C, W, D, src, tgt, rec)
    lfp_w: np.ndarray = None                     # (100,) STN synaptic current -> bipolar LFP (mV/nA)
    rx: np.ndarray = None                        # (100, 11) collateral transfer resistances (MOhm)
    gpe_rank: np.ndarray = None                  # GPe neuron -> position in GPe_Stimulation_Order
    str_steps: np.ndarray = None                 # (100, K) striatal spike steps, padded with -1
    str_times: np.ndarray = None                 # (100, K) the same spikes' times (ms), padded with +inf


def load(upstream=UPSTREAM) -> Topology:
    t = Topology()
    for name, (fname, src, tgt, rec) in PROJECTIONS.items():
        a = np.loadtxt(os.path.join(upstream, fname))
        pre, post, w, d = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3]
        delays = np.unique(d)
        assert len(delays) == 1, (name, delays)
        # fan-in lists: each target's presynaptic cells in ascending index (NEURON's delivery order for
        # spikes that arrive in the same step: its threshold checks run over sources in creation order)
        K = int(np.bincount(post, minlength=N).max())
        pre_k = np.zeros((N, K), dtype=np.int32); w_k = np.zeros((N, K)); ok = np.zeros((N, K), bool)
        for j in range(N):
            sel = np.flatnonzero(post == j)
            sel = sel[np.argsort(pre[sel], kind="stable")]
            pre_k[j, :len(sel)], w_k[j, :len(sel)], ok[j, :len(sel)] = pre[sel], w[sel], True
        t.proj[name] = dict(pre=pre_k, w=w_k, ok=ok, D=int(round(delays[0] / DT)), delay_ms=float(delays[0]), src=src,
                            tgt=tgt, rec=rec)
    # STN positions (z = 500 um) and the two recording electrodes: the scripts' bipolar LFP
    xy = np.loadtxt(os.path.join(upstream, "STN_xy_pos.txt"), delimiter=",")
    pos = np.stack([xy[0], xy[1], np.full(N, 500.0)], axis=1)
    d1 = np.linalg.norm(pos - REC_ELECTRODES[0], axis=1)
    d2 = np.linalg.norm(pos - REC_ELECTRODES[1], axis=1)
    k = 1 / (4 * math.pi * SIGMA)
    t.lfp_w = k * (1 / (d1 * 1e-6) - 1 / (d2 * 1e-6)) * 1e-6
    # cortical collateral segments (Electrode_Distances.collateral_distances_to_electrode, L = 500, nseg = 11)
    cxy = np.loadtxt(os.path.join(upstream, "cortical_xy_pos.txt"), delimiter=",")
    nseg, L = 11, 500.0
    centres = np.arange(0, nseg + 3 - 1) * (1 / nseg) - 1 / (2 * nseg)
    centres[0], centres[-1] = 0, 1
    z = L * centres[1:-1] - L / 2
    dist = np.sqrt((STIM_ELECTRODE[0] - cxy[0][:, None]) ** 2 + (STIM_ELECTRODE[1] - cxy[1][:, None]) ** 2
                   + (STIM_ELECTRODE[2] - z[None, :]) ** 2)
    rho = 1 / (SIGMA * 1e-2)
    t.rx = (rho / (4 * math.pi)) * (1 / dist) * 0.01
    order = np.loadtxt(os.path.join(upstream, "GPe_Stimulation_Order.txt"), delimiter=",").astype(int)
    t.gpe_rank = np.full(N, N, dtype=np.int32)
    t.gpe_rank[order] = np.arange(len(order))
    trains = [np.sort(np.asarray(x, float)) for x in striatal_trains(upstream)]
    K = max(len(x) for x in trains) + 1
    t.str_steps = np.full((N, K), -1, dtype=np.int64)
    t.str_times = np.full((N, K), np.inf)
    for i, x in enumerate(trains):
        t.str_steps[i, :len(x)] = np.round(x / DT).astype(np.int64)
        t.str_times[i, :len(x)] = x
    return t


def striatal_trains(upstream=UPSTREAM):
    """Striatal_Spike_Times.npy holds pickled pyNN Sequence objects: read their values without PyNN."""
    import pickle

    class Sequence:  # stands in for pyNN.parameters.Sequence: only its .value is kept
        def __setstate__(self, state):
            self.__dict__.update(state)

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("pyNN.parameters", "Sequence"):
                return Sequence
            if module.startswith("numpy") or (module, name) in (("_codecs", "encode"), ("copyreg", "_reconstructor"),
                                                                ("builtins", "object")):
                return super().find_class(module, name)
            raise pickle.UnpicklingError("unexpected %s.%s in Striatal_Spike_Times.npy" % (module, name))

    with open(os.path.join(upstream, "Striatal_Spike_Times.npy"), "rb") as fh:
        np.lib.format.read_magic(fh)
        np.lib.format.read_array_header_1_0(fh)
        arr = Unpickler(fh).load()
    return [np.asarray(arr[i][0].value, float) for i in range(N)]


# -- state ---------------------------------------------------------------------------------------
def init_state(B, dtype=jnp.float64):
    """PyNN's initialisation as the authors' scripts get it: every mechanism's INITIAL at
    v = -65 mV (hoc's v_init; PyNN calls finitialize() without an argument), then PyNN's
    initialiser sets each cell's soma to -68 mV (the cortical axon stays at -65 mV).
    ``dtype``: a dtype, or a per-piece precision (``precision.parse``): each piece's state in its own."""
    prec = precision.as_precision(dtype)
    ctx = cable.init(-65.0, -65.0, B * N, prec["cable"])
    ctx["v"] = ctx["v"].at[cable.GEOM.soma].set(-68.0)
    st = dict(ctx=ctx)
    for pop, f in (("int", cells.interneuron_init), ("stn", cells.stn_init), ("gpe", cells.gp_init), ("gpi", cells.gp_init),
                   ("thal", cells.thalamic_init)):
        s = f(jnp.full((B, N), -65.0, prec[pop]))
        s["v"] = jnp.full((B, N), -68.0, prec[pop])
        st[pop] = s
    st["syn"] = {(p, r): synapse.init((B, N), prec["syn"]) for p in ("ctx", "int", "stn", "gpe", "gpi", "thal")
                 for r in ("A", "G") if not (p == "thal" and r == "A")}
    st["flag"] = {k: jnp.zeros((B, N), bool) for k in THRESHOLD}
    st["hist"] = {k: jnp.zeros((H, B, N), bool) for k in SOURCES}
    st["hist_t"] = jnp.zeros((H,), jnp.float64)  # each slot's spike event time (NEURON's t + 1e-10)
    st["t"] = jnp.zeros((), jnp.float64)         # NEURON's accumulated t at the start of the step
    st["str_ptr"] = jnp.zeros((N,), jnp.int32)
    st["n"] = jnp.zeros((), jnp.int32)
    return st


def _somas(st, B):
    v = st["ctx"]["v"]
    g = cable.GEOM
    return {"ctx_soma": v[g.soma].reshape(B, N), "ctx_mid": v[g.middle_node].reshape(B, N),
            "ctx_coll": v[g.collateral_mid].reshape(B, N), "int": st["int"]["v"], "stn": st["stn"]["v"],
            "gpe": st["gpe"]["v"], "gpi": st["gpi"]["v"], "thal": st["thal"]["v"]}


def synnoise_amp(t):
    p = SYNNOISE
    return p["f0"] + 0.5 * (p["f1"] - p["f0"]) * (jnp.tanh((t - p["torn"]) / (p["r"] / 3) - 3) + 1)


def make_step(topo: Topology, B, dtype=jnp.float64, solve=None, record_spikes=False, probe=0, cable_step=None):
    """step(state, x) -> (state, y). ``x`` per step: ``ctx_noise``/``int_noise`` (B, N) nA,
    ``syn_noise`` (3, B, N) nA (cortex, interneurons, thalamus; zero outside 50-250 ms),
    ``is_mid`` (B,) mA at t_n + dt/2 on the collaterals (cathodic < 0), ``gpe_dbs`` (B, N) nA,
    ``ctx_bias`` (B,) nA, all in the ``input`` piece's dtype. ``cable_step``: the cortical cable's step
    (default ``cable.step`` with ``solve``; ``kernels.cable_step`` on a GPU).

    ``dtype``: a dtype, or a per-piece precision (``precision.parse``). A value read by another piece is
    cast to the reader's dtype where it's read (a no-op when they agree, as everywhere in a uniform spec)."""
    prec = precision.as_precision(dtype)
    if prec.cable_ds and cable_step is None:  # cable.step is float64: it would drop the double-single silently
        raise ValueError("precision %s: pass the double-single cable kernel as cable_step "
                         "(functools.partial(kernels.cable_step, cable_ds=True))" % prec.name)
    solve = solve or cable.thomas
    cable_step = cable_step or (lambda *a: cable.step(*a, solve=solve))
    d_cab, d_syn, d_lfp = prec["cable"], prec["syn"], prec["lfp"]
    f = lambda a: jnp.asarray(a, d_syn)
    proj = topo.proj
    by_target = {}
    for name, p in proj.items():
        by_target.setdefault((p["tgt"], p["rec"]), []).append(name)
    # (events in one step go in order of their exact times: synapse.deliver)
    fan = {k: dict(w=f(np.concatenate([proj[nm]["w"] for nm in v], axis=1)),
                   ok=jnp.asarray(np.concatenate([proj[nm]["ok"] for nm in v], axis=1))) for k, v in by_target.items()}
    str_times = jnp.asarray(topo.str_times)
    lfp_w = jnp.asarray(topo.lfp_w, d_lfp)
    rx = jnp.asarray(topo.rx.T, d_cab)  # (11, N)
    str_steps = jnp.asarray(topo.str_steps)
    str_D = topo.proj["str_gpe"]["D"]
    cd = int(round(synapse.CDUR_MS / DT))
    kins = {"A": synapse.AMPA, "G": synapse.GABAA}
    stepf = {"int": cells.interneuron_step, "stn": cells.stn_step, "gpe": cells.gp_step, "gpi": cells.gp_step,
             "thal": cells.thalamic_step}

    def step(st, x):
        n = st["n"]
        t_n = st["t"]
        # 1. spikes at t_n
        vals = _somas(st, B)
        # the GPU cable kernel updates the cortical state in place: the barrier makes these reads of the
        # old voltages happen before it, so XLA needn't copy the arrays to keep them
        vals, ctx = jax.lax.optimization_barrier((vals, st["ctx"]))
        spk, flag = {}, {}
        for k, thr in THRESHOLD.items():
            above = vals[k] > thr
            spk[k] = above & ~st["flag"][k]
            flag[k] = above
        slot = jnp.mod(n, H)
        hist = {k: st["hist"][k].at[slot].set(spk[k]) for k in SOURCES}
        hist_t = st["hist_t"].at[slot].set(t_n + synapse.SPIKE_EPS)
        # striatal trains: the next spike of each train, D steps back
        nxt = jnp.take_along_axis(str_steps, st["str_ptr"][:, None].astype(str_steps.dtype), axis=1)[:, 0]
        str_fire = nxt == (n - str_D)
        str_t = jnp.take_along_axis(str_times, st["str_ptr"][:, None], axis=1)[:, 0]  # (N,) that spike's time
        str_ptr = st["str_ptr"] + str_fire.astype(jnp.int32)
        # 2. arrivals, then the synapses' events
        syn, arr = {}, {}
        for key, s in st["syn"].items():
            if key not in by_target:
                syn[key] = synapse.deliver(s, n, jnp.full((B, N, 1), jnp.inf), jnp.zeros((1,), d_syn), cd)
                continue
            tarr = []
            for name in by_target[key]:
                p = proj[name]
                if p["src"] == "str":  # a VecStim's event carries its train time exactly
                    src = jnp.broadcast_to(str_fire, (B, N))
                    ta = (str_t + p["delay_ms"])[p["pre"]][None]
                else:
                    sl = jnp.mod(n - p["D"], H)
                    src = hist[p["src"]][sl]
                    ta = hist_t[sl] + p["delay_ms"]
                tarr.append(jnp.where(src[:, p["pre"]], ta, jnp.inf))  # (B, N_tgt, K)
            tarr = jnp.where(fan[key]["ok"][None], jnp.concatenate(tarr, axis=2), jnp.inf)
            arr[key] = synapse.arrivals(tarr, fan[key]["w"][None])
        if SPLIT_ARRIVALS:
            arr = jax.lax.optimization_barrier(arr)
        for key, a in arr.items():
            syn[key] = synapse.apply(st["syn"][key], n, a, cd)
        R = {k: s["R"] for k, s in syn.items()}
        zero = jnp.zeros((B, N), d_syn)
        gA = lambda p, d: R.get((p, "A"), zero).astype(d)  # read by a piece in dtype d
        gG = lambda p, d: R.get((p, "G"), zero).astype(d)
        # 3. currents and the implicit step
        new = {}
        sn = x["syn_noise"]
        i_ctx = x["ctx_bias"].astype(d_cab)[:, None] + x["ctx_noise"].astype(d_cab) + sn[0].astype(d_cab)
        ve = x["is_mid"].astype(d_cab)[None, :, None] * rx[:, None, :] * 1e6  # (11, B, N) mV
        new["ctx"] = cable_step(ctx, i_ctx.reshape(-1), gA("ctx", d_cab).reshape(-1), gG("ctx", d_cab).reshape(-1),
                                ve.reshape(ve.shape[0], -1), DT)
        d = {pop: prec[pop] for pop in ("int", "stn", "gpe", "gpi", "thal")}
        inj = {"int": BIAS_NA["int"] + x["int_noise"].astype(d["int"]) + sn[1].astype(d["int"]),
               "stn": jnp.full((B, N), BIAS_NA["stn"], d["stn"]),
               "gpe": BIAS_NA["gpe"] + x["gpe_dbs"].astype(d["gpe"]), "gpi": jnp.full((B, N), BIAS_NA["gpi"], d["gpi"]),
               "thal": BIAS_NA["thal"] + sn[2].astype(d["thal"])}
        for pop in ("int", "stn", "gpe", "gpi", "thal"):
            new[pop] = stepf[pop](st[pop], inj[pop], gA(pop, d[pop]), gG(pop, d[pop]), DT)
        # the LFP: STN synaptic currents as NEURON assigns them in this step (R(t_n), v_n)
        v_stn = st["stn"]["v"].astype(d_lfp)
        i_syn = gA("stn", d_lfp) * (v_stn - cells.E_AMPA) + gG("stn", d_lfp) * (v_stn - cells.E_GABAA)
        # summed cell by cell in a fixed order, not as a dot: a dot's summation order depends on the batch
        # size (XLA picks another kernel per shape), and a copy's LFP, which a closed loop feeds back into its
        # stimulation, must not depend on how many copies share its batch (parity/batch_identity.py)
        w_i = i_syn * lfp_w
        lfp = w_i[:, 0]
        for k in range(1, N):
            lfp = lfp + w_i[:, k]
        # 4. synapses at t_{n+1}
        t1 = synapse.advance_time(t_n, DT)
        syn = {k: synapse.release(s, t1, kins[k[1]]) for k, s in syn.items()}
        out = dict(new, syn=syn, flag=flag, hist=hist, hist_t=hist_t, str_ptr=str_ptr, n=n + 1, t=t1)
        y = {"lfp": lfp, "spk": {k: spk[k] for k in ("ctx_soma", "int", "stn", "gpe", "gpi", "thal")}}
        if record_spikes:
            y["spk"].update(ctx_mid=spk["ctx_mid"], ctx_coll=spk["ctx_coll"])
        if probe:  # voltages of the first `probe` cells of each population, at t_{n+1}
            nv = _somas(out, B)
            y["v"] = {k: nv[k][:, :probe] for k in ("ctx_soma", "ctx_coll", "int", "stn", "gpe", "gpi", "thal")}
        return out, y

    return step
