# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Double-single arithmetic for the GPU cable kernel (``kernels._kernel_ds``, precision ``f64+cableds``).

A double-single (DS) value is a pair ``(hi, lo)`` of float32s with ``hi = fl(hi + lo)``: the number is
the exact sum, about 48 significant bits (float64 has 53). The RTX 3070 runs float32 64 times faster
than float64, and every DS operation below is a short, branch-free run of float32 operations.

**Error-free transformations.** ``two_sum`` (Knuth) and ``fast_two_sum`` (Dekker) return ``s = fl(a + b)``
and the exact rounding error; ``two_prod`` returns ``p = fl(a * b)`` and ``fma(a, b, -p)``, which is
exactly ``a * b - p`` (the error of a float32 product is a float32, and an FMA rounds once). The DS
operations are the published ones (Joldes, Muller, Popescu, "Tight and rigorous error bounds for basic
building blocks of double-word arithmetic", ACM TOMS 2017): ``add`` is AccurateDWPlusDW (relative
error <= 3u^2, u = 2^-24, also under cancellation: ``v - E`` and the right-hand sums cancel), ``add_f``
DWPlusFP (2u^2), ``mul`` DWTimesDW (FMA form, <= 5u^2), ``mul_f`` DWTimesFP (FMA form, 2u^2). ``div``
takes q1 = hi / hi in float32 and two correction steps on the DS remainder, so how float32 division
rounds doesn't matter; ``expm1`` reduces the argument by a fixed 2^-k, sums Taylor to a degree whose
truncation is below 2^-50 relative, and doubles back k times (expm1(2x) = y (y + 2)).

**The same bits on the GPU and in interpret mode.** Every float32 operation goes through an ``Ops``
object, one per backend:

- GPU (Triton): each operation is one PTX instruction in inline assembly (``add.rn.f32``, ``sub.rn.f32``,
  ``mul.rn.f32``, ``fma.rn.f32``, ``div.rn.f32``). LLVM's NVPTX backend fuses a product into a following
  sum (it allows FMA contraction and fuses aggressively, even products with other uses), which would
  break the error-free transformations; inline assembly is opaque to it and ptxas never contracts
  ``.rn`` instructions. Pallas' Triton lowering has no ``lax.fma``, so the FMA is inline assembly too,
  and ``div.rn`` is IEEE division (Triton's own float32 ``/`` is the approximate ``div.full``).
- interpret mode (the CPU): ``jnp`` sums and ``lax.fma`` (a correctly rounded FMA on the CPU). XLA's CPU
  backend contracts products into sums too, even a product with two uses (measured: with plain
  products, a product's rounding error came out counted twice inside the kernel, as when ``two_prod``'s
  ``p`` is fused into ``fast_two_sum``'s ``p + c`` and ``s - p``; the step was off by 1e-6 mV), so here
  every product is ``fma(a, b, +0)``: the same rounded number, and no product left to fuse.

Both backends then do the same IEEE operations in the same order, rounded to nearest even: ``two_prod``'s
error term is exact either way (``a * b - p`` is a float32 and an FMA rounds once), division is IEEE
(``div.rn``, and the CPU's), and the conversions and table reads are exact. So the double-single kernel
should give the same bits in interpret mode as on the GPU (``parity/ds_gate.sh``'s smoke step checks it
there). ``parity/ds_check.py`` measures the primitives' accuracy and the kernel against the float64 one.

Host constants (``split``) are split once in NumPy: ``hi = f32(x)``, ``lo = f32(x - hi)``.
"""
from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

F32 = jnp.float32


def split(x):
    """A float64 host number as a DS constant: (hi, lo) NumPy float32 scalars."""
    x = float(x)
    hi = np.float32(x)
    lo = np.float32(x - float(hi))
    return hi, lo


def split_array(x):
    """A float64 NumPy array as two float32 arrays (hi, lo)."""
    x = np.asarray(x, np.float64)
    hi = x.astype(np.float32)
    return hi, (x - hi.astype(np.float64)).astype(np.float32)


def from_f64(x):
    """A float64 array (a kernel load) as DS: hi = f32(x), lo = f32(x - f64(hi)) (the subtraction is exact)."""
    hi = x.astype(F32)
    return hi, (x - hi.astype(x.dtype)).astype(F32)


def to_f64(a, dtype=jnp.float64):
    """DS back to float64 for a store: f64(hi) + f64(lo), exact (the two parts span at most 49 bits)."""
    return a[0].astype(dtype) + a[1].astype(dtype)


def _is_zero(x):
    return isinstance(x, (float, int, np.floating)) and float(x) == 0.0


class Ops:
    """The float32 operations, exactly rounded, for one backend (``gpu``: Triton inline assembly)."""

    def __init__(self, gpu, shape=None):
        self.gpu = gpu
        self.shape = shape

    def _asm(self, ins, *xs):
        from jax.experimental.pallas import triton as pl_triton
        shape = self.shape if self.shape is not None else jnp.broadcast_shapes(*(jnp.shape(x) for x in xs))
        args = [jnp.broadcast_to(jnp.asarray(x, F32), shape) for x in xs]
        regs = ", ".join("$%d" % k for k in range(len(xs) + 1))
        [r] = pl_triton.elementwise_inline_asm("%s.rn.f32 %s;" % (ins, regs), args=args,
                                               constraints=",".join(["=f"] + ["f"] * len(xs)), pack=1,
                                               result_shape_dtypes=[jax.ShapeDtypeStruct(shape, F32)])
        return r

    def add(self, a, b):
        return self._asm("add", a, b) if self.gpu else jnp.add(a, b)

    def sub(self, a, b):
        return self._asm("sub", a, b) if self.gpu else jnp.subtract(a, b)

    def mul(self, a, b):
        # on the CPU a product is an FMA with +0 (the same number, but not a product LLVM could fuse)
        return self._asm("mul", a, b) if self.gpu else self.fma(a, b, 0.0)

    def fma(self, a, b, c):
        if self.gpu:
            return self._asm("fma", a, b, c)
        a, b, c = jnp.broadcast_arrays(*(jnp.asarray(x, F32) for x in (a, b, c)))
        return lax.fma(a, b, c)

    def div(self, a, b):
        return self._asm("div", a, b) if self.gpu else jnp.divide(a, b)


CPU = Ops(False)


# -- error-free transformations ----------------------------------------------------------------------
def two_sum(o, a, b):
    s = o.add(a, b)
    bb = o.sub(s, a)
    return s, o.add(o.sub(a, o.sub(s, bb)), o.sub(b, bb))


def fast_two_sum(o, a, b):  # |a| >= |b| (or a = 0)
    s = o.add(a, b)
    return s, o.sub(b, o.sub(s, a))


def two_prod(o, a, b):
    p = o.mul(a, b)
    return p, o.fma(a, b, -p)


# -- double-single ----------------------------------------------------------------------------------
def neg(x):
    return -x[0], -x[1]


def add_f(o, x, c):
    """x + c, c a float32 (DWPlusFP)."""
    sh, sl = two_sum(o, x[0], c)
    return fast_two_sum(o, sh, o.add(x[1], sl))


def add(o, x, y):
    """x + y (AccurateDWPlusDW; a constant y with lo = 0 takes ``add_f``)."""
    if _is_zero(y[1]):
        return add_f(o, x, y[0])
    sh, sl = two_sum(o, x[0], y[0])
    th, tl = two_sum(o, x[1], y[1])
    vh, vl = fast_two_sum(o, sh, o.add(sl, th))
    return fast_two_sum(o, vh, o.add(tl, vl))


def sub(o, x, y):
    return add(o, x, neg(y))


def add_sloppy(o, x, y):
    """x + y when they can't cancel (same sign, or |y| much below |x|): one two_sum."""
    sh, sl = two_sum(o, x[0], y[0])
    return fast_two_sum(o, sh, o.add(sl, o.add(x[1], y[1])))


def mul_f(o, x, c):
    """x * c, c a float32 (DWTimesFP, FMA form)."""
    ch, cl = two_prod(o, x[0], c)
    return fast_two_sum(o, ch, o.fma(x[1], c, cl))


def mul(o, x, y):
    """x * y (DWTimesDW, FMA form; a constant y with lo = 0 takes ``mul_f``)."""
    if _is_zero(y[1]):
        return mul_f(o, x, y[0])
    if _is_zero(x[1]):
        return mul_f(o, y, x[0])
    ch, cl1 = two_prod(o, x[0], y[0])
    cl2 = o.fma(x[1], y[0], o.mul(x[0], y[1]))
    return fast_two_sum(o, ch, o.add(cl1, cl2))


def scale(x, p2):
    """x * p2, p2 a power of two (exact)."""
    return x[0] * np.float32(p2), x[1] * np.float32(p2)


def div(o, x, y):
    """x / y: q1 = x.hi / y.hi, then two corrections on the DS remainder x - y q (each exact to DS
    rounding), so q1's own rounding doesn't matter."""
    q1 = o.div(x[0], y[0])
    r = sub(o, x, mul_f(o, y, q1))
    q2 = o.div(r[0], y[0])
    r = sub(o, r, mul_f(o, y, q2))
    q3 = o.div(r[0], y[0])
    s, e = fast_two_sum(o, q1, q2)
    return fast_two_sum(o, s, o.add(e, q3))


def lt(x, y):
    """x < y, for normalised pairs."""
    return (x[0] < y[0]) | ((x[0] == y[0]) & (x[1] < y[1]))


def where(c, x, y):
    return jnp.where(c, x[0], y[0]), jnp.where(c, x[1], y[1])


def clip(x, lo, hi):
    """min(max(x, lo), hi) for constants lo, hi (exact)."""
    x = where(lt(x, lo), lo, x)
    return where(lt(hi, x), hi, x)


def floor(o, x):
    """floor(x) when |x| < 2^23 (the table index): floor(hi), minus one when hi is an integer and lo < 0.
    Exact, and returned as one float32 (an integer)."""
    f = jnp.floor(x[0])
    return jnp.where((f == x[0]) & (x[1] < 0), f - 1.0, f)


def poly_degree(xmax, rel=2.0 ** -50):
    """The Taylor degree n for expm1 on |x| <= xmax: the first omitted term, relative to x, is
    |x|^n / (n + 1)!, below ``rel``."""
    n = 1
    while xmax ** n / math.factorial(n + 1) >= rel:
        n += 1
    return n


def expm1_plan(rmax, xmax=2.0 ** -5):
    """(k, degree) for |r| <= rmax: r is reduced by 2^-k to |x| <= xmax."""
    k = max(0, math.ceil(math.log2(rmax / xmax)))
    assert rmax * 2.0 ** -k <= xmax
    return k, poly_degree(xmax)


def expm1(o, r, k, degree):
    """expm1(r) for |r| <= 2^k xmax (``expm1_plan``), branch-free: x = r 2^-k, Taylor in Horner form,
    then y <- y (y + 2) k times. The Horner sums and y + 2 can't cancel (|x| <= 1/32)."""
    x = scale(r, 2.0 ** -k)
    p = split(1.0 / math.factorial(degree))
    for j in range(degree - 1, 0, -1):
        p = add_sloppy(o, mul(o, p, x), split(1.0 / math.factorial(j)))
    y = mul(o, p, x)
    for _ in range(k):
        y = mul(o, y, add_f(o, y, np.float32(2.0)))
    return y
