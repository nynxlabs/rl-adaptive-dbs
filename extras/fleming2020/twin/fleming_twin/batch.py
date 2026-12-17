# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""B copies of the network run in lockstep, 2000 steps (20 ms) per compiled chunk.

Each copy has its own noise (a JAX PRNG key), DBS amplitude and cortical bias; all copies share the
step counter, the connections and the striatal spike trains, as the authors' scripts do.

Noise is drawn on the device from the copy's key, by absolute time, so it doesn't depend on how a
run is cut into chunks:
- NoisyCurrentSource (cortex, interneurons): N(0, 0.005^2) nA, a new value every 1 ms (ms m: steps
  100m .. 100m+99);
- SynNoise (cortex, interneurons, thalamus): N(0, 0.2^2) nA plus its tanh ramp, every step from 50 to
  250 ms (its on/off self-events reach steps 5000 and 25000).

The DBS waveform follows the amplitude-modulation script (``dbs.PulseTrain``): the collateral
``is_xtra`` vector and each GPe neuron's IClamp vector, played with ``continuous=1`` (the value at
t_n + dt/2 is the mean of the samples at t_n and t_{n+1}).

``ClosedLoop`` is the batched counterpart of ``stepper.py``: one call per 20 ms, the script's beta ARV
per copy, a new amplitude per copy.
"""
from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp
from scipy import signal

from . import dbs, network, precision

N = network.N
DT = network.DT
CHUNK = 2000
POPS = ("ctx_soma", "int", "stn", "gpe", "gpi", "thal")
TAG_CTX, TAG_INT, TAG_SYN = 1, 2, 3
SYN_ON_STEPS = (5000, 25000)
LFP_EVERY = network.LFP_EVERY
FS_HZ = 1000.0 / (LFP_EVERY * DT)


def seed_keys(seeds):
    return jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds])


def _ms_noise(keys, tag, m0, M, dtype):
    ms = m0 + jnp.arange(M)

    def one(k):
        k = jax.random.fold_in(k, tag)
        return jax.vmap(lambda m: jax.random.normal(jax.random.fold_in(k, m), (N,), dtype))(ms)

    return jax.vmap(one)(keys) * network.NOISE_SD_NA  # (B, M, N)


def _syn_noise(keys, n, dtype):
    def one(k):
        return jax.random.normal(jax.random.fold_in(jax.random.fold_in(k, TAG_SYN), n), (3, N), dtype)

    z = jnp.swapaxes(jax.vmap(one)(keys), 0, 1) * network.SYNNOISE["std"]  # (3, B, N)
    t_mid = (n.astype(dtype) + 0.5) * DT  # BEFORE BREAKPOINT runs at t_n + dt/2
    on = (n >= SYN_ON_STEPS[0]) & (n < SYN_ON_STEPS[1])
    return jnp.where(on, z + network.synnoise_amp(t_mid), 0.0)


PACK = True  # carry the small per-cell arrays stacked by (shape, dtype): fewer buffers and per-step copies


def _pack(st, max_size):
    """State pytree -> (carry, unpack function). Leaves of at most ``max_size`` elements (per-cell
    arrays) are stacked per (shape, dtype); bigger ones (spike history, cable rows) pass through, as
    stacking would copy them every step."""
    leaves, tree = jax.tree.flatten(st)
    groups, big = {}, []
    for i, a in enumerate(leaves):
        if a.size <= max_size:
            groups.setdefault((a.shape, str(a.dtype)), []).append(i)
        else:
            big.append(i)
    keys = sorted(groups, key=str)
    packed = (tuple(jnp.stack([leaves[i] for i in groups[k]]) for k in keys), tuple(leaves[i] for i in big))

    def unpack(p):
        out = [None] * len(leaves)
        for arr, k in zip(p[0], keys):
            for j, i in enumerate(groups[k]):
                out[i] = arr[j]
        for arr, i in zip(p[1], big):
            out[i] = arr
        return jax.tree.unflatten(tree, out)
    return packed, unpack


def make_chunk(step, B, L, dtype, synnoise, gpe_rank):
    """One compiled run of L steps. Returns (state, out): ``lfp`` (K, B) at the samples t = 0.5 j ms
    inside the chunk (``lfp_j``, ``lfp_ok``), ``spk`` (nb, B, 6) population spike counts per 0.5 ms
    bin from bin ``bin0``."""
    M = L // 100 + 2
    K = L // LFP_EVERY + 1
    nb = L // LFP_EVERY + 2
    rank = jnp.asarray(gpe_rank)

    def chunk(st, keys, unit, sel, A, NE, bias, m_stop):
        n0 = st["n"]
        m0 = n0 // 100
        on = ((m0 + jnp.arange(M)) < m_stop).astype(dtype)[None, :, None]  # membrane noise only before ms m_stop
        cn = _ms_noise(keys, TAG_CTX, m0, M, dtype) * on
        inn = _ms_noise(keys, TAG_INT, m0, M, dtype) * on
        col = -unit[:, None] * A[:, sel].T  # (L+1, B) mA, cathodic
        ne = NE[:, sel].T  # (L+1, B) GPe neurons entrained

        def ent(i):  # (B, N) nA at sample i. Built per step: the whole chunk's (L+1, B, N) array was 410 MB at
            # 256 float64 copies, half the peak memory. The same ops in the same order (the values are 0 or 100)
            return (rank[None, :] < ne[i][:, None]) * unit[i] * 100.0

        def body(s, i):
            n = n0 + i
            mi = n // 100 - m0
            x = dict(ctx_noise=cn[:, mi], int_noise=inn[:, mi],
                     syn_noise=_syn_noise(keys, n, dtype) if synnoise else jnp.zeros((3, B, N), dtype),
                     is_mid=0.5 * (col[i] + col[i + 1]), gpe_dbs=0.5 * (ent(i) + ent(i + 1)), ctx_bias=bias)
            s, y = step(s, x)
            cnt = jnp.stack([jnp.sum(y["spk"][p], axis=1, dtype=jnp.int32) for p in POPS], axis=1)  # (B, 6)
            return s, (y["lfp"], cnt)

        if PACK:
            packed, unpack = _pack(st, B * N)
            pbody = lambda p, i: (lambda s, y: (_pack(s, B * N)[0], y))(*body(unpack(p), i))
            packed, (lfp, cnt) = jax.lax.scan(pbody, packed, jnp.arange(L))
            st = unpack(packed)
        else:
            st, (lfp, cnt) = jax.lax.scan(body, st, jnp.arange(L))
        i0 = jnp.mod(LFP_EVERY - 1 - n0, LFP_EVERY)  # first i with (n0 + i + 1) % 50 == 0
        idx = i0 + LFP_EVERY * jnp.arange(K)
        ok = idx < L
        lfp_s = lfp[jnp.minimum(idx, L - 1)]
        seg = (n0 + jnp.arange(L)) // LFP_EVERY - n0 // LFP_EVERY
        spk = jax.ops.segment_sum(cnt, seg, num_segments=nb)
        return st, dict(lfp=lfp_s, lfp_ok=ok, lfp_j=(n0 + idx + 1) // LFP_EVERY, spk=spk, bin0=n0 // LFP_EVERY,
                        tot=jnp.sum(cnt, axis=0))

    return jax.jit(chunk, donate_argnums=(0,))


def take_copies(st, idx, B):
    """The state of copies ``idx`` (host ints) out of a B-copy state."""
    idx = jnp.asarray(idx)
    nb = len(idx)
    out = {}
    for k, v in st.items():
        if k == "ctx":  # (..., B*N): cable nodes first
            out[k] = {f: a.reshape(a.shape[:-1] + (B, N))[..., idx, :].reshape(a.shape[:-1] + (nb * N,)) for f, a in v.items()}
        elif k == "hist":
            out[k] = {f: a[:, idx] for f, a in v.items()}
        elif k in ("str_ptr", "n", "t", "hist_t"):
            out[k] = v
        elif k == "syn":
            out[k] = {kk: {f: a[idx] for f, a in s.items()} for kk, s in v.items()}
        else:
            out[k] = {f: a[idx] for f, a in v.items()}
    return out


NO_STOP_MS = 2 ** 30


class Twin:
    """B copies from t = 0 (``network.init_state``) or from a given state.

    ``noise_until_ms``: the cortical and interneuron membrane noise stops there (None: never). A run
    continued from a steady state gets none (``copies``), as in the authors' code as run: after
    ``run_from_steady_state`` restores the saved state, the noise generated for the new run is never
    played (ledger port.no_membrane_noise_after_restore).

    ``dtype``: a dtype, or a per-piece precision (``precision.parse``, e.g. ``"f32+lfp64"``), in ``prec``.
    ``dtype`` is then the ``input`` piece's: the noise, bias and DBS waveform the copies are given.
    ``kernel``: ``auto`` (the Pallas cable kernel on a GPU, plain JAX elsewhere; ``f64+cableds`` always
    takes the kernel, in interpret mode off a GPU), ``pallas`` or ``xla``."""

    def __init__(self, keys, dtype=jnp.float64, state=None, topo=None, kernel="auto", bias_nA=None,
                 noise_until_ms=None):
        self.keys = jnp.asarray(keys)
        self.B = B = int(self.keys.shape[0])
        self.prec = precision.as_precision(dtype)
        self.dtype = self.prec["input"]
        self.topo = topo or network.load()
        if kernel == "auto":  # the double-single cable exists only as the kernel (off a GPU: interpret mode)
            kernel = "pallas" if jax.default_backend() == "gpu" or self.prec.cable_ds else "xla"
        if kernel != "pallas" and self.prec.cable_ds:
            raise ValueError("precision %s: the double-single cable runs only in the Pallas kernel (kernel=%r)" % (
                self.prec.name, kernel))
        self.kernel = kernel
        st = state if state is not None else network.init_state(B, self.prec)
        self.state = jax.tree.map(lambda a: jnp.array(a, copy=True), st)  # own buffers: chunks donate them
        self.bias = jnp.asarray(np.full(B, network.BIAS_NA["ctx"]) if bias_nA is None else np.asarray(bias_nA, float), self.dtype)
        self.noise_until_ms = noise_until_ms
        cs = None
        if kernel == "pallas":
            from . import kernels
            cs = functools.partial(kernels.cable_step, cable_ds=self.prec.cable_ds)
        self._step = network.make_step(self.topo, B, self.prec, cable_step=cs)
        self._chunks = {}
        self.n = int(self.state["n"])
        self.lfp = {}       # sample j (t = 0.5 j ms) -> (B,) LFP in mV
        self.spk = {}       # 0.5 ms bin -> (B, 6) spike counts
        self.keep_from_j = 0
        self.spk_acc = np.zeros((B, len(POPS)), np.int64)  # spikes since the last take_spikes()
        self.n_acc = 0

    def _chunk(self, L, synnoise):
        key = (L, synnoise)
        if key not in self._chunks:
            self._chunks[key] = make_chunk(self._step, self.B, L, self.dtype, synnoise, self.topo.gpe_rank)
        return self._chunks[key]

    def run(self, L, unit=None, sel=None, A=None, NE=None):
        """Advance L steps. DBS: ``unit`` (L+1,) samples at steps n .. n+L, ``sel`` (L+1,) which column of
        ``A``/``NE`` (B, 2) (amplitude in mA, GPe neurons entrained) each sample carries."""
        f = lambda a: jnp.asarray(a, self.dtype)
        if unit is None:
            unit, sel, A, NE = np.zeros(L + 1), np.zeros(L + 1, np.int32), np.zeros((self.B, 2)), np.zeros((self.B, 2))
        syn = self.n < SYN_ON_STEPS[1] and self.n + L > SYN_ON_STEPS[0]
        m_stop = NO_STOP_MS if self.noise_until_ms is None else int(round(self.noise_until_ms))
        self.state, out = self._chunk(L, syn)(self.state, self.keys, f(unit), jnp.asarray(sel, jnp.int32), f(A),
                                               f(NE), self.bias, jnp.asarray(m_stop, jnp.int32))
        out = jax.device_get(out)
        for j, ok, v in zip(out["lfp_j"], out["lfp_ok"], out["lfp"]):
            if ok and j >= self.keep_from_j:
                self.lfp[int(j)] = v
        for b, c in enumerate(out["spk"]):
            j = int(out["bin0"]) + b
            if c.any() or j in self.spk:
                self.spk[j] = self.spk.get(j, 0) + c
        self.spk_acc += out["tot"]
        self.n_acc += L
        self.n += L

    def take_spikes(self):
        """(B, 6) spike counts and the number of steps since the last call."""
        c, n = self.spk_acc, self.n_acc
        self.spk_acc, self.n_acc = np.zeros_like(c), 0
        return c, n

    def advance_to(self, n_target):
        while self.n < n_target:
            self.run(min(CHUNK, n_target - self.n))

    def lfp_series(self, j0, j1):
        return np.stack([self.lfp[j] for j in range(j0, j1)], axis=1)  # (B, j1 - j0)

    def spike_counts(self, b0, b1):
        """Spikes per copy and population over 0.5 ms bins [b0, b1): (B, 6)."""
        tot = np.zeros((self.B, len(POPS)), np.int64)
        for j in range(b0, b1):
            if j in self.spk:
                tot += self.spk[j]
        return tot

    def forget_before(self, j):
        """Drop LFP samples and spike bins before sample/bin j (long runs)."""
        self.keep_from_j = j
        for d in (self.lfp, self.spk):
            for k in [k for k in d if k < j]:
                del d[k]


def copies(twin: Twin, idx, keys) -> Twin:
    """A new Twin holding copies ``idx`` of ``twin``'s current state (a steady state), with new keys.
    Like a NEURON run from a saved steady state, the copies get no membrane noise from here on."""
    st = take_copies(twin.state, idx, twin.B)
    bias = np.asarray(twin.bias)[np.asarray(idx)]
    return Twin(keys, twin.prec, st, twin.topo, twin.kernel, bias, noise_until_ms=twin.n * DT)


# -- the script's controller loop ------------------------------------------------------------------
BETA_B, BETA_A = signal.cheby1(4, 0.5, [21 / (0.5 * FS_HZ), 29 / (0.5 * FS_HZ)], "band")
WINDOW_SAMPLES = int(dbs.WINDOW_MS * FS_HZ / 1000.0)   # 4000
TAIL_SAMPLES = int(100.0 * FS_HZ / 1000.0)            # 200
PER_CALL = int(round(dbs.PERIOD_MS * FS_HZ / 1000.0))  # 40
FIRST = int(round(dbs.ONSET_AFTER_SS_MS * FS_HZ / 1000.0))  # 4040: samples before the first call


def script_stream_index(k, n=WINDOW_SAMPLES):
    """Where the last n entries of the script's STN_LFP at call k come from, as indices into the plain
    series (sample i at 0.5 i ms after the steady state; i = 0 is the script's 0.0 placeholder).

    The script's stream is [0.0, d1 .. d4039, d4039] then per later call j the 40 new samples
    d[4000+40j .. 4039+40j] and a copy of the last (PyNN's padding; see runner.drop_boundary_repeats)."""
    out = []
    j = k
    while len(out) < n and j >= 1:
        a = FIRST + PER_CALL * (j - 1)
        out[:0] = list(range(a, a + PER_CALL)) + [a + PER_CALL - 1]
        j -= 1
    if len(out) < n:
        out[:0] = [0] + list(range(1, FIRST)) + [FIRST - 1]
    return np.asarray(out[-n:])


def beta_arv(stream):
    """The script's calculate_avg_beta_power on (B, 4000) windows."""
    y = np.abs(signal.filtfilt(BETA_B, BETA_A, stream, axis=-1))
    return y[..., -2 * TAIL_SAMPLES:-TAIL_SAMPLES].mean(axis=-1)


AMP_MAX_MA = 3.0  # the script's controllers clip to 0..3 mA (Controllers.py MaxValue)


class ClosedLoop:
    """The amplitude-modulation script's loop for B copies: after the steady state (``ss_ms`` of
    simulated time, already run or run here), a controller call every 20 ms from 2.02 s on.

        loop = ClosedLoop(twin)             # twin at t = 0 or at the end of its steady state
        obs = loop.start()                  # runs to the first call (step 802019 with a 6 s steady state)
        while ...:
            obs = loop.step(amplitudes_mA)  # (B,): segment k at these amplitudes, then the next call

    ``obs``: ``k``, ``t_s`` (from the first call), ``beta`` (B,) the script's ARV at this call,
    ``lfp`` (B, n) the plain samples since the previous call (mV), ``rates`` (B, 6) spikes/s per
    neuron since the previous call (exact NetCon crossings; ``stepper.py`` counts -20 mV crossings
    of 2 kHz samples instead; call 0: since the steady state), ``amplitude`` (B,) the amplitude of
    the period just ended.

    By default only the LFP the next call's beta window needs is kept on the host (and the spike bins
    from then on), so long runs don't grow; ``keep_extra`` keeps that many more samples, and
    ``keep_all=True`` keeps the whole run (``twin.lfp`` / ``twin.spk``, for analysis).
    Amplitudes are clipped to the script's 0..3 mA.
    """

    def __init__(self, twin: Twin, ss_ms=6000.0, keep_extra=0, keep_all=False):
        self.twin = twin
        self.train = dbs.PulseTrain(ss_ms, DT)
        self.ss_steps = int(round(ss_ms / DT))
        self.j_ss = self.ss_steps // LFP_EVERY
        self.k = -1
        self.prev = None  # (j0, unit, A, NE) of the last segment written
        self.amp = np.zeros(twin.B)
        self.history = dict(beta=[], amplitude=[], t_s=[])
        self.keep_extra, self.keep_all = int(keep_extra), bool(keep_all)

    def _obs(self, j_from):
        tw, k = self.twin, self.k
        idx = script_stream_index(k)
        zero = np.zeros(tw.B)
        beta = beta_arv(np.stack([tw.lfp[self.j_ss + i] if i > 0 else zero for i in idx], axis=1))
        j_now = tw.n // LFP_EVERY + 1  # samples j with 50 j - 1 < n
        lfp = tw.lfp_series(j_from, j_now)
        cnt, steps = tw.take_spikes()
        rates = cnt / N / (steps * DT / 1000.0)
        if not self.keep_all:
            # the next call's window starts PER_CALL samples later than this one's; this call's own
            # samples since j_from were just returned
            tw.forget_before(min(self.j_ss + int(idx[idx > 0].min()), j_now) - self.keep_extra)
        obs = dict(k=k, t_s=round(k * dbs.PERIOD_MS / 1000.0, 9), beta=beta, lfp=lfp, rates=rates, amplitude=self.amp.copy())
        self.history["beta"].append(beta)
        self.history["t_s"].append(obs["t_s"])
        self._j_from = j_now
        return obs

    def start(self):
        tw = self.twin
        if tw.n < self.ss_steps:
            tw.advance_to(self.ss_steps)
        tw.take_spikes()
        tw.advance_to(self.train.call_step(0))
        self.k = 0
        return self._obs(self.j_ss + 1)

    def step(self, amplitudes_mA):
        tw, k = self.twin, self.k
        amp = np.clip(np.asarray(amplitudes_mA, float), 0.0, AMP_MAX_MA)
        assert amp.shape == (tw.B,)
        n0, n1 = self.train.call_step(k), self.train.call_step(k + 1)
        assert tw.n == n0
        L = n1 - n0
        unit, sel = np.zeros(L + 1), np.zeros(L + 1, np.int32)
        A, NE = np.zeros((tw.B, 2)), np.zeros((tw.B, 2))
        if self.prev is not None:  # the previous segment's tail, if any sample reaches this chunk
            j0, u, A[:, 0], NE[:, 0] = self.prev
            self._paint(unit, sel, n0, j0, u, 0)
        seg = self.train.segment(k)
        if seg is not None:
            j0, u = seg
            A[:, 1], NE[:, 1] = amp, dbs.n_entrained(amp)
            self._paint(unit, sel, n0, j0, u, 1)
            self.prev = (j0, u, amp.copy(), dbs.n_entrained(amp))
        tw.run(L, unit, sel, A, NE)
        self.history["amplitude"].append(amp)
        self.amp = amp
        self.k += 1
        return self._obs(self._j_from)

    @staticmethod
    def _paint(unit, sel, n0, j0, u, col):
        a, b = max(j0, n0), min(j0 + len(u), n0 + len(unit))
        if a < b:
            unit[a - n0:b - n0] = u[a - j0:b - j0]
            sel[a - n0:b - n0] = col
