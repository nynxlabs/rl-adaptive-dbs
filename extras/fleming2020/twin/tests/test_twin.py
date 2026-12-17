# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Fast checks of the twin's machinery (the parity against NEURON lives in parity/ and PARITY.md).

    cd extras/fleming2020/twin && scruff --test .venv/bin/python -m pytest -q tests

Needs the fetched upstream (connection files) one level up, in ../.upstream.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
from fleming_twin import batch, cable, dbs, network  # noqa: E402

UPSTREAM = os.path.isdir(network.UPSTREAM)
needs_upstream = pytest.mark.skipif(not UPSTREAM, reason="upstream not fetched")
GPU = jax.default_backend() == "gpu"


def _state_diff(a, b):
    d = jax.tree.map(lambda x, y: float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))) if np.size(x) else 0.0, a, b)
    return max(jax.tree.leaves(d))


@needs_upstream
def test_chunking_and_packing_do_not_change_the_run():
    """Noise is drawn by absolute time, so cutting a run into other chunks gives the same run; the
    packed scan carry is a pure re-layout. 5600 steps cross SynNoise's onset at step 5000."""
    keys = batch.seed_keys([0, 1])
    runs = []
    for plan, pack in (([2000, 2000, 1600], True), ([1500, 3000, 1100], True), ([2000, 2000, 1600], False)):
        batch.PACK = pack
        t = batch.Twin(keys, kernel="xla")
        for L in plan:
            t.run(L)
        runs.append((jax.device_get(t.state), t.lfp_series(1, 113), t.spike_counts(0, 112)))
    batch.PACK = True
    for other in runs[1:]:
        assert _state_diff(runs[0][0], other[0]) == 0.0
        assert np.array_equal(runs[0][1], other[1]) and np.array_equal(runs[0][2], other[2])
    assert np.abs(runs[0][1][0] - runs[0][1][1]).max() > 0  # the copies' noise differs


@needs_upstream
def test_float32_step_keeps_float32():
    """A NumPy float64 scalar anywhere in the step promotes float32 state (it did, twice)."""
    B, dt = 2, jnp.float32
    st = network.init_state(B, dt)
    step = network.make_step(network.load(), B, dt)
    x = dict(ctx_noise=jnp.zeros((B, 100), dt), int_noise=jnp.zeros((B, 100), dt), syn_noise=jnp.zeros((3, B, 100), dt),
             is_mid=jnp.zeros((B,), dt), gpe_dbs=jnp.zeros((B, 100), dt), ctx_bias=jnp.zeros((B,), dt))
    out, y = jax.eval_shape(step, st, x)
    bad = [jax.tree_util.keystr(k) for (k, a), b in zip(jax.tree_util.tree_leaves_with_path(st), jax.tree.leaves(out))
           if a.dtype != b.dtype]
    assert not bad
    assert y["lfp"].dtype == dt


MIXED_SPECS = ("f32+lfp64", "f32+syn64", "f32+cells64", "f32+cable64", "f32+input64", "f32+thal64+stn64",
               "f32+cells64+syn64+lfp64+input64", "f64+cable32")


def _piece_dtypes(st, prec):
    """Leaf path -> (dtype it has, dtype its piece should have) for every float state leaf."""
    want = {}
    for path, a in jax.tree_util.tree_leaves_with_path(st):
        if not jnp.issubdtype(a.dtype, jnp.floating):
            continue
        top = path[0].key
        if top in ("hist_t", "t") or (top == "syn" and path[2].key in ("tlast", "toff")):
            d = jnp.float64  # event times: float64 in every spec
        elif top == "ctx":
            d = prec["cable"]
        elif top == "syn":
            d = prec["syn"]
        else:
            d = prec[top]
        want[jax.tree_util.keystr(path)] = (a.dtype, jnp.dtype(d))
    return want


@needs_upstream
@pytest.mark.parametrize("spec", MIXED_SPECS)
def test_mixed_precision_step_keeps_each_piece_in_its_dtype(spec):
    """A per-piece spec: every state leaf stays in its piece's dtype through a step (a value crossing
    pieces is cast where it's read; an uncast float64 read would promote a float32 piece)."""
    from fleming_twin import precision
    B, prec = 2, precision.parse(spec)
    assert prec.uniform is None
    st = network.init_state(B, prec)
    di = prec["input"]
    x = dict(ctx_noise=jnp.zeros((B, 100), di), int_noise=jnp.zeros((B, 100), di), syn_noise=jnp.zeros((3, B, 100), di),
             is_mid=jnp.zeros((B,), di), gpe_dbs=jnp.zeros((B, 100), di), ctx_bias=jnp.zeros((B,), di))
    out, y = jax.eval_shape(network.make_step(network.load(), B, prec), st, x)
    for name, (got, want) in _piece_dtypes(st, prec).items():
        assert got == want, (spec, name, got, want)
    for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(st), jax.tree.leaves(out)):
        assert a.dtype == b.dtype, (spec, jax.tree_util.keystr(path))
    assert y["lfp"].dtype == prec["lfp"]


@needs_upstream
@pytest.mark.parametrize("spec,kernel", [("f32+cells64+syn64+lfp64", "xla"), ("f32+cable64+lfp64", "xla"),
                                         ("f32+cable64", "pallas"), ("f64+cable32", "pallas"), ("f64+cableds", "auto")])
def test_mixed_precision_twin_runs(spec, kernel):
    """A short batched run with DBS on: the promoted pieces come out float64, the rest float32, and the
    run is sane (finite, some spikes). ``pallas`` off a GPU is the kernel in interpret mode."""
    from fleming_twin import precision
    prec = precision.parse(spec)
    B, L = 2, 300
    tw = batch.Twin(batch.seed_keys([0, 1]), spec, kernel=kernel)
    assert tw.prec == prec and tw.dtype == prec["input"] and tw.bias.dtype == prec["input"]
    assert tw.kernel == ("pallas" if kernel == "auto" else kernel)  # (auto: f64+cableds takes the kernel anywhere)
    unit, _, _ = dbs.generate_dbs_signal(0.0, (L + 2) * batch.DT, batch.DT, 1.0, dbs.FREQ_HZ, dbs.PULSE_MS, 0)
    A = np.array([[1.5, 0.0], [2.5, 0.0]])
    tw.run(L, unit[:L + 1], np.zeros(L + 1, np.int32), A, np.stack([dbs.n_entrained(A[:, 0]), [0, 0]], axis=1))
    st = jax.device_get(tw.state)
    for name, (got, want) in _piece_dtypes(st, prec).items():
        assert got == want, (spec, name, got, want)
    assert all(np.all(np.isfinite(np.asarray(a, float))) for a in jax.tree.leaves(st))
    lfp = tw.lfp_series(1, L // batch.LFP_EVERY + 1)
    assert lfp.dtype == prec["lfp"] and np.abs(lfp).max() > 0
    c = batch.copies(tw, [1, 0], batch.seed_keys([5, 6]))  # a steady state's copies keep the spec
    assert c.prec == prec and c.dtype == prec["input"] and c.state["ctx"]["v"].dtype == prec["cable"]


def test_precision_specs():
    from fleming_twin import precision
    assert precision.parse("f64") == precision.uniform(jnp.float64) == precision.as_precision(jnp.float64)
    assert precision.parse("mixed:f32+cells64+lfp64").name == "f32+cells64+lfp64"
    assert precision.parse("f32+lfp64+cells64").name == "f32+cells64+lfp64"  # canonical order
    assert precision.parse("f32+gp64")["gpe"] == jnp.float64 and precision.parse("f32+gp64")["stn"] == jnp.float32
    for bad in ("f32+pi64", "f32+beta64", "f32+lfp", "f16", "f32+stn64+cells32", "f32+cableds", "f64+cable32+cableds",
                "f64+cableds+cableds"):
        with pytest.raises(ValueError):
            precision.parse(bad)
    ds = precision.parse("mixed:f64+cableds")
    assert ds.name == "f64+cableds" and precision.parse(ds.name) == ds and ds.cable_ds and ds["cable"] == jnp.float64
    assert ds.uniform is None and ds != precision.parse("f64")  # never mistaken for the plain float64 twin
    assert precision.parse("f32+cable64+cableds").name == "f32+cable64+cableds"


@needs_upstream
def test_cableds_refuses_the_xla_cable():
    """The plain-JAX cable step is float64: f64+cableds there would silently be the float64 twin."""
    with pytest.raises(ValueError):
        batch.Twin(batch.seed_keys([0]), "f64+cableds", kernel="xla")
    with pytest.raises(ValueError):
        network.make_step(network.load(), 1, "f64+cableds")


def test_double_single_primitives():
    """ds.py in interpret mode's operations, under jit: the error-free sums and products are exact (a product
    contracted into a sum breaks them), and add / sub / mul / div / expm1 are good to about 2^-46."""
    from fleming_twin import ds
    o, rng, n = ds.CPU, np.random.default_rng(0), 20000
    a32 = (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, 3, n)).astype(np.float32)
    b32 = rng.standard_normal(n).astype(np.float32)
    s, e = jax.jit(lambda x, y: ds.two_sum(o, x, y))(a32, b32)
    p, q = jax.jit(lambda x, y: ds.two_prod(o, x, y))(a32, b32)
    A, B = a32.astype(float), b32.astype(float)
    assert np.array_equal(np.asarray(s, float) + np.asarray(e, float), A + B)
    assert np.array_equal(np.asarray(p, float) + np.asarray(q, float), A * B)
    pair = lambda x: tuple(jnp.asarray(h) for h in ds.split_array(x))
    val = lambda d: np.asarray(d[0], float) + np.asarray(d[1], float)
    x, y = rng.uniform(-100, 60, n), 10.0 ** rng.uniform(-6, 2, n) * rng.choice([-1, 1], n)
    near = x * (1 + rng.choice([-1, 1], n) * 10.0 ** rng.uniform(-9, -0.3, n))
    r = -10.0 ** rng.uniform(-3, np.log10(0.76), n)
    k, deg = ds.expm1_plan(0.76)
    X, Y, NEAR, R = pair(x), pair(y), pair(near), pair(r)
    got = jax.jit(lambda X, Y, NEAR, R: (ds.add(o, X, Y), ds.sub(o, X, NEAR), ds.mul(o, X, Y), ds.div(o, Y, X),
                                         ds.expm1(o, R, k, deg)))(X, Y, NEAR, R)
    xv, yv, nv, rv = val(X), val(Y), val(NEAR), val(R)
    for g, want in zip(got, (xv + yv, xv - nv, xv * yv, yv / xv, np.expm1(rv))):
        assert np.max(np.abs(val(g) - want) / np.abs(want)) < 2.0 ** -44


@pytest.mark.parametrize("lanes", [100])
def test_double_single_cable_step_matches_float64_kernel(lanes):
    """f64+cableds: the double-single kernel against the float64 kernel from a random state (both in
    interpret mode off a GPU). One step ~5e-13 mV apart (measured); 20 steps, as the cells spike, within
    1e-10 mV. Rows the kernel doesn't integrate stay put, as in the float64 kernel."""
    from fleming_twin import kernels
    rng = np.random.default_rng(1)
    s = cable.init(-65.0, -68.0, lanes, jnp.float64)
    s = {k: v + jnp.asarray(rng.normal(0, 5 if k == "v" else 0.01, v.shape)) for k, v in s.items()}
    i_s = jnp.asarray(rng.normal(0.2, 0.1, lanes)); gA = jnp.asarray(rng.uniform(0, 0.01, lanes))
    gG = jnp.asarray(rng.uniform(0, 0.01, lanes)); ve = jnp.asarray(rng.normal(0, 20, (11, lanes)))
    a = jax.jit(lambda s: kernels.cable_step(s, i_s, gA, gG, ve, 0.01))
    b = jax.jit(lambda s: kernels.cable_step(s, i_s, gA, gG, ve, 0.01, cable_ds=True))
    live = {k: kernels.LIVE.get(k, slice(None)) for k in s}
    diff = lambda sa, sb, keys: max(float(jnp.max(jnp.abs(sa[k][live[k]] - sb[k][live[k]]))) for k in keys)
    sa, sb = a(s), b(s)
    assert sb["v"].dtype == jnp.float64
    assert diff(sa, sb, ["v"]) < 1e-11 and diff(sa, sb, [k for k in s if k != "v"]) < 1e-13
    for _ in range(19):
        sa, sb = a(sa), b(sb)
    assert diff(sa, sb, ["v"]) < 1e-10
    for k, rows in kernels.LIVE.items():
        assert np.array_equal(np.asarray(sb[k])[~rows], np.asarray(s[k])[~rows])


def _script_stream(plain, ncalls):
    """The script's STN_LFP as it builds it: a 0.0 placeholder, then per call the samples recorded since
    the previous one and a copy of the last (PyNN's padding)."""
    out = [0.0]
    a = 1
    for k in range(ncalls):
        b = batch.FIRST if k == 0 else a + batch.PER_CALL
        out += list(plain[a:b]) + [plain[b - 1]]
        a = b
    return np.asarray(out)


def test_script_stream_index_matches_the_scripts_stream():
    plain = np.arange(20000, dtype=float) * 1.0 + 0.5
    plain[0] = 0.0
    for k in (0, 1, 2, 5, 97, 98, 99, 150):
        s = _script_stream(plain, k + 1)
        assert np.array_equal(plain[batch.script_stream_index(k)], s[-batch.WINDOW_SAMPLES:])


def test_pulse_train_segments_follow_the_script():
    """Segments start at the next pulse time after each call and end before the next call; the
    unit pulses are the script's generate_DBS_Signal at amplitude 1."""
    tr = dbs.PulseTrain(6000.0, 0.01)
    assert tr.call_step(0) == 801999
    nxt = tr.call_ms(0)
    for k in range(30):
        seg = tr.segment(k)
        if seg is None:
            continue
        j0, u = seg
        sig, times, nxt2 = dbs.generate_dbs_signal(nxt, tr.call_ms(k + 1), 0.01, 1.0, 130.0, 0.06, 0)
        assert j0 == int(round(nxt / 0.01)) and np.array_equal(u, sig)
        assert j0 > tr.call_step(k) and j0 + len(u) - 1 <= tr.call_step(k + 1)
        assert u[-1] == 0.0
        nxt = nxt2
    # pulse onsets are 1/130 s apart across segments, except after a pulse the segment end cuts
    # short (the script forces each segment's last sample to 0 and restarts from its own next
    # pulse time, e.g. 7.63 ms after a pulse cut at its first sample)
    tr = dbs.PulseTrain(6000.0, 0.01)
    on, cut = [], []
    for k in range(20):
        seg = tr.segment(k)
        if seg:
            j0, u = seg
            o = np.flatnonzero(np.diff(np.concatenate([[0], u])) > 0)
            on += list(j0 + o)
            cut += [len(u) - i < 6 for i in o]  # fewer than the 6 samples of a 0.06 ms pulse
    gaps = np.diff(on) * 0.01
    full = ~np.asarray(cut[:-1])
    assert full.sum() > 40 and np.all(np.abs(gaps[full] - 1000 / 130) < 0.015)  # the script's grid rounding: 7.68-7.70 ms
    assert np.all(np.abs(gaps[~full] - 1000 / 130) < 0.1)


@pytest.mark.parametrize("lanes", [100, 300])
def test_pallas_cable_step_matches_xla(lanes):
    """On a GPU the Triton kernel; elsewhere the same kernel in Pallas' interpret mode."""
    from fleming_twin import kernels
    rng = np.random.default_rng(1)
    s = cable.init(-65.0, -68.0, lanes, jnp.float64)
    s = {k: v + jnp.asarray(rng.normal(0, 5 if k == "v" else 0.01, v.shape)) for k, v in s.items()}
    i_s = jnp.asarray(rng.normal(0.2, 0.1, lanes)); gA = jnp.asarray(rng.uniform(0, 0.01, lanes))
    gG = jnp.asarray(rng.uniform(0, 0.01, lanes)); ve = jnp.asarray(rng.normal(0, 20, (11, lanes)))
    a = jax.jit(lambda s: cable.step(s, i_s, gA, gG, ve, 0.01))
    b = jax.jit(lambda s: kernels.cable_step(s, i_s, gA, gG, ve, 0.01))
    sa, sb = s, s
    for _ in range(50):
        sa, sb = a(sa), b(sb)
    live = {k: kernels.LIVE.get(k, slice(None)) for k in sa}
    assert max(float(jnp.max(jnp.abs(sa[k][live[k]] - sb[k][live[k]]))) for k in sa) < 1e-9
    for k, rows in kernels.LIVE.items():  # gates that feed no current (soma; K on the myelin) stay put
        assert np.array_equal(np.asarray(sb[k])[~rows], np.asarray(s[k])[~rows])


@needs_upstream
@pytest.mark.skipif(not GPU, reason="2 s of network time: GPU only")
def test_closed_loop_bounded_memory_gives_the_same_run():
    """The default loop drops host LFP / spike bins it no longer needs; the observations and the run
    must equal those of a loop that keeps everything, and the kept record must stay small."""
    keys = batch.seed_keys([3, 4])
    obs = []
    for keep_all in (True, False):
        tw = batch.Twin(keys, jnp.float32)
        loop = batch.ClosedLoop(tw, ss_ms=0.0, keep_all=keep_all)
        o = [loop.start()]
        for amp in (0.0, 2.5, 1.0, 3.5, 2.0):
            o.append(loop.step(np.full(2, amp)))
        obs.append(o)
        if not keep_all:
            assert len(tw.lfp) <= batch.WINDOW_SAMPLES + batch.PER_CALL + 2
            assert o[4]["amplitude"].max() == 3.0  # 3.5 mA clipped to the script's 3 mA
    for a, b in zip(*obs):
        assert np.array_equal(a["beta"], b["beta"]) and np.array_equal(a["lfp"], b["lfp"])
        assert np.array_equal(a["rates"], b["rates"])


@needs_upstream
@pytest.mark.skipif(not GPU, reason="300 ms of network time: GPU only")
def test_copies_from_a_steady_state_get_no_membrane_noise():
    """As in the authors' code as run (ledger port.no_membrane_noise_after_restore): copies of one
    state with different keys run identically; with the noise left on they don't."""
    ss = batch.Twin(batch.seed_keys([5]), jnp.float32)
    ss.advance_to(30000)  # 300 ms, past the SynNoise window
    keys = batch.seed_keys([11, 12])
    tw = batch.copies(ss, [0, 0], keys)
    on = batch.Twin(keys, jnp.float32, state=batch.take_copies(ss.state, [0, 0], 1), bias_nA=np.asarray(tw.bias))
    for t in (tw, on):
        t.run(2000)
    a, b = tw.lfp_series(min(tw.lfp), max(tw.lfp) + 1), on.lfp_series(min(on.lfp), max(on.lfp) + 1)
    assert np.array_equal(a[0], a[1])
    assert not np.array_equal(b[0], b[1])


@needs_upstream
def test_a_copy_runs_the_same_alone_and_in_a_batch():
    """parity/batch_identity.py at toy length: one seed alone and at two positions in 3 copies, through a
    steady state, copies, DBS off and a closed loop, bit for bit (the LFP summed as a dot was not)."""
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location("batch_identity", os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "parity", "batch_identity.py"))
    bi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bi)
    a = types.SimpleNamespace(seed=7, ss_ms=6.0, off_ms=2.0, loop_ms=4.0, seg_ms=2.0)
    ref, _ = bi.run_size(1, a, jnp.float64, "xla")
    assert np.abs(ref[0]["lfp"]).max() > 0 and len(set(ref[0]["amps"].tolist())) > 1  # the LFP drives the loop
    recs, meta = bi.run_size(3, a, jnp.float64, "xla")
    assert meta["positions"] == [0, 2]
    for rec in recs.values():
        c = bi.compare(rec, ref[0], meta["ss_steps"])
        assert c["identical"], c


def _same_tree(a, b):
    la, lb = jax.tree_util.tree_leaves(jax.device_get(a)), jax.tree_util.tree_leaves(jax.device_get(b))
    return len(la) == len(lb) and all(np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y) for x, y in zip(la, lb))


@needs_upstream
def test_twin_checkpoint_resumes_bit_for_bit(tmp_path):
    """save_twin / load_twin: a twin rebuilt from a checkpoint continues exactly as the one that saved
    it (state, LFP samples, spike bins, counters); a state of another layout is refused."""
    from fleming_twin import checkpoint
    tw = batch.Twin(batch.seed_keys([1000, 1001]), jnp.float64)
    tw.run(300)
    st = checkpoint.save_twin(tw, tmp_path)
    tw2 = checkpoint.load_twin(tmp_path, st)
    for t in (tw, tw2):
        t.run(300)
    assert tw.n == tw2.n == 600 and _same_tree(tw.state, tw2.state)
    assert sorted(tw.lfp) == sorted(tw2.lfp) and all(np.array_equal(tw.lfp[j], tw2.lfp[j]) for j in tw.lfp)
    assert sorted(tw.spk) == sorted(tw2.spk) and all(np.array_equal(tw.spk[j], tw2.spk[j]) for j in tw.spk)
    assert np.array_equal(tw.spk_acc, tw2.spk_acc) and tw.n_acc == tw2.n_acc
    bad = dict(st, leaves=[[st["leaves"][0][0], [1], "float64"]] + st["leaves"][1:])
    with pytest.raises(ValueError, match="layout"):
        checkpoint.load_twin(tmp_path, bad)


@needs_upstream
@pytest.mark.skipif(not GPU, reason="2 s of network time: GPU only")
def test_closed_loop_checkpoint_resumes_bit_for_bit(tmp_path):
    """A ClosedLoop saved between calls (with a DBS segment still painting into the next chunk) and
    rebuilt gives the same observations as the loop that went straight on."""
    from fleming_twin import checkpoint
    loop = batch.ClosedLoop(batch.Twin(batch.seed_keys([3, 4]), jnp.float64), ss_ms=0.0)
    loop.start()
    for amp in (2.5, 1.0):
        loop.step(np.full(2, amp))
    st = (checkpoint.save_twin(loop.twin, tmp_path), checkpoint.save_loop(loop, tmp_path))
    loop2 = checkpoint.load_loop(checkpoint.load_twin(tmp_path, st[0]), tmp_path, st[1])
    for amp in (3.0, 0.5, 2.0):
        a, b = loop.step(np.full(2, amp)), loop2.step(np.full(2, amp))
        assert all(np.array_equal(a[k], b[k]) for k in ("beta", "lfp", "rates", "amplitude")) and a["k"] == b["k"]
    assert _same_tree(loop.twin.state, loop2.twin.state)
