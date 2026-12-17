# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Checkpoints of a running twin: the full state of a ``batch.Twin`` and its ``batch.ClosedLoop`` into
a folder, and both rebuilt from it, so a run resumed from the folder continues bit for bit.

The folder is a pawtrace checkpoint (``pawtrace.checkpoint``: atomic commit, newest few kept, key
check), but nothing here needs pawtrace: ``save_*`` write files into a folder and return small
JSON-able state; ``load_*`` rebuild the objects as a fresh run builds them, then put the state back
(pawtrace's docs/checkpoints.md, "Restore by rebuilding, then loading").

What a Twin carries between chunks: the network state (every leaf of ``state``, the step counter
``n`` included), the noise keys (the noise is counter-based: keys + step give every draw), the bias,
the membrane-noise cut-off, and the host-side LFP samples and spike bins still kept, with the spike
accumulator. The compiled chunks are rebuilt (same program, same numbers). A ClosedLoop adds the call
index, the last amplitudes, the DBS segment still painting into the next chunk, the pulse train's
position and the history.

``StopRequest``: a signal handler that asks a running loop to checkpoint at its next step boundary and
exit with ``EXIT_CHECKPOINTED`` (a stop that loses nothing, e.g. to free the GPU, then resume).
"""
from __future__ import annotations

import os
import signal

import jax
import numpy as np

from . import batch, network, precision

EXIT_CHECKPOINTED = 75  # EX_TEMPFAIL: stopped on request after a checkpoint; run the same command to resume


def _named_leaves(tree):
    flat, treedef = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(p), v) for p, v in flat], treedef


def save_twin(tw: batch.Twin, folder, prefix="twin") -> dict:
    """Write ``tw``'s state into ``folder/<prefix>.npz``; return the small state (JSON-able)."""
    named, _ = _named_leaves(jax.device_get(tw.state))
    lfp_j, spk_j = sorted(tw.lfp), sorted(tw.spk)
    arrays = {"state%d" % i: np.asarray(v) for i, (_, v) in enumerate(named)}
    arrays.update(
        keys=np.asarray(jax.device_get(tw.keys)),
        bias=np.asarray(jax.device_get(tw.bias)),
        lfp=np.stack([np.asarray(tw.lfp[j]) for j in lfp_j]) if lfp_j else np.zeros((0, tw.B)),
        spk=np.stack([np.asarray(tw.spk[j]) for j in spk_j]) if spk_j else np.zeros((0, tw.B, len(batch.POPS)), np.int64),
        spk_acc=np.asarray(tw.spk_acc))
    np.savez(os.path.join(folder, prefix + ".npz"), **arrays)
    return dict(B=tw.B, prec=tw.prec.name, kernel=tw.kernel, n=int(tw.n), noise_until_ms=tw.noise_until_ms,
                keep_from_j=int(tw.keep_from_j), n_acc=int(tw.n_acc), lfp_j=[int(j) for j in lfp_j],
                spk_j=[int(j) for j in spk_j],
                leaves=[[name, list(np.shape(v)), str(np.asarray(v).dtype)] for name, v in named])


def load_twin(folder, st: dict, prefix="twin", topo=None) -> batch.Twin:
    """A Twin rebuilt as ``batch.Twin`` builds one, with the saved state put back. Refuses a state
    whose leaves (names, shapes, dtypes) don't match the twin code that loads it."""
    prec = precision.parse(st["prec"])
    shapes = jax.eval_shape(lambda: network.init_state(st["B"], prec))
    want, treedef = _named_leaves(shapes)
    got = [list(x) for x in st["leaves"]]
    have = [[name, list(v.shape), str(np.dtype(v.dtype))] for name, v in want]
    if got != have:
        i = next(i for i in range(max(len(got), len(have))) if i >= min(len(got), len(have)) or got[i] != have[i])
        raise ValueError("checkpoint state doesn't match this twin's state layout: leaf %d saved %s, here %s" % (
            i, got[i] if i < len(got) else None, have[i] if i < len(have) else None))
    with np.load(os.path.join(folder, prefix + ".npz")) as z:
        leaves = [z["state%d" % i] for i in range(len(want))]
        keys, bias, lfp, spk, spk_acc = (z[k] for k in ("keys", "bias", "lfp", "spk", "spk_acc"))
    state = jax.tree_util.tree_unflatten(treedef, leaves)
    tw = batch.Twin(keys, prec, state, topo, st["kernel"], bias, noise_until_ms=st["noise_until_ms"])
    if tw.n != st["n"]:
        raise ValueError("checkpoint step %d, state says %d" % (st["n"], tw.n))
    tw.lfp = {j: lfp[i].copy() for i, j in enumerate(st["lfp_j"])}
    tw.spk = {j: spk[i].copy() for i, j in enumerate(st["spk_j"])}
    tw.keep_from_j, tw.n_acc = st["keep_from_j"], st["n_acc"]
    tw.spk_acc = spk_acc.copy()
    return tw


def save_loop(loop: batch.ClosedLoop, folder, prefix="loop") -> dict:
    """The ClosedLoop's own state (its Twin goes through ``save_twin``)."""
    h = loop.history
    arrays = dict(amp=np.asarray(loop.amp),
                  beta=np.stack(h["beta"]) if h["beta"] else np.zeros((0, loop.twin.B)),
                  amplitude=np.stack(h["amplitude"]) if h["amplitude"] else np.zeros((0, loop.twin.B)))
    prev = None
    if loop.prev is not None:
        j0, u, A, NE = loop.prev
        arrays.update(prev_u=np.asarray(u), prev_A=np.asarray(A), prev_NE=np.asarray(NE))
        prev = int(j0)
    np.savez(os.path.join(folder, prefix + ".npz"), **arrays)
    return dict(ss_ms=float(loop.train.ss_ms), dt=float(loop.train.dt), keep_extra=loop.keep_extra,
                keep_all=loop.keep_all, k=int(loop.k), prev_j0=prev, j_from=int(loop._j_from),
                train_nxt=float(loop.train.nxt), train_k=int(loop.train.k), t_s=[float(x) for x in h["t_s"]])


def load_loop(tw: batch.Twin, folder, st: dict, prefix="loop") -> batch.ClosedLoop:
    loop = batch.ClosedLoop(tw, st["ss_ms"], keep_extra=st["keep_extra"], keep_all=st["keep_all"])
    if loop.train.dt != st["dt"]:
        raise ValueError("checkpoint dt %r, this twin's %r" % (st["dt"], loop.train.dt))
    with np.load(os.path.join(folder, prefix + ".npz")) as z:
        loop.amp = z["amp"].copy()
        loop.history = dict(beta=[r.copy() for r in z["beta"]], amplitude=[r.copy() for r in z["amplitude"]],
                            t_s=list(st["t_s"]))
        if st["prev_j0"] is not None:
            loop.prev = (st["prev_j0"], z["prev_u"].copy(), z["prev_A"].copy(), z["prev_NE"].copy())
    loop.k, loop._j_from = st["k"], st["j_from"]
    loop.train.nxt, loop.train.k = st["train_nxt"], st["train_k"]
    return loop


class StopRequest:
    """Ask a running loop to stop at its next step boundary, after a checkpoint.

        stop = StopRequest().install()        # SIGUSR1 and SIGTERM set it; a second signal stops at once
        ...
        if stop.requested: save a checkpoint, then sys.exit(EXIT_CHECKPOINTED)

    ``request()`` sets it from inside the process (a caller that wants the GPU back)."""

    def __init__(self):
        self.requested, self.signum = False, None

    def install(self, signals=(signal.SIGUSR1, signal.SIGTERM)):
        for s in signals:
            signal.signal(s, self._handler)
        return self

    def request(self, why=None):
        self.requested, self.signum = True, why

    def _handler(self, signum, frame):
        if self.requested:  # asked twice: don't wait for the step boundary
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            return
        self.requested, self.signum = True, signum
