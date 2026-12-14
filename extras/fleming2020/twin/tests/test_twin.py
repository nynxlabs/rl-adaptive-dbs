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
