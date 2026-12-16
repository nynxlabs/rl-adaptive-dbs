# plants/parkinsons/holgado2010

The delayed STN-GPe firing-rate model of Nevado-Holgado, Terry & Bogacz (2010): two delay
differential equations, one for the subthalamic nucleus (x1) and one for the external globus
pallidus (x2), coupled through sigmoid activation functions. We take its equations and values
from Join, Orłowski, Chaillet, Lowery, Mounier & Fliess (2026, CC BY 4.0, HAL hal-05551494),
Eq. 8 and §3, and every value in `params.py` cites its item in that paper's pawtrace spec
(`join2026`). The same model class, with the same values, is the firing-rate model of Fleming,
Orłowski, Lowery & Chaillet (2020).

```
tau1 x1' = -x1 + S1( c11 x1(t - d11) - c12 x2(t - d12) + g1 (p + u1) )
tau2 x2' = -x2 + S2( c21 x1(t - d21) - c22 x2(t - d22) + s g2 u2 )
S(x) = M B / (B + exp(-4x/M) (M - B))
```

| Parameter | Value |
| --- | --- |
| coupling c11, c12, c21, c22 | 0, 3, 10, 0.9 |
| input gains g1, g2 (Join's b1, b2) | 5, 139.4 |
| time constants tau1, tau2 | 6, 14 ms |
| delays d11 = d22, d12 = d21 | 4, 6 ms |
| sigmoids M1, B1, M2, B2 (Join's m1, b1, m2, b2) | 300, 17, 400, 75 |

Choices the paper leaves open, each a ledger entry in our pawtrace project:

- **Striatal sign `u2_sign`.** Join's Eq. 8b prints `+ b2 u2`; read that way the model doesn't
  oscillate at the cortical input where the paper says it does. Fleming et al. (2020) print the
  same model with `- b2 u2`, and with it the paper's statements hold, so `-1` is what our runs use
  (the maintainers' ruling, dec 10 2026; we've asked the authors to confirm).
  The default here stays `+1`, the printed sign, so nothing changes it silently.
- **Integration.** Fixed-step RK4 at 0.1 ms (the paper's step) with the delayed states read from
  a history buffer (`delay_interp`: interpolated inside the step, or held).
- **Initial history** (`history`): zero, or the equilibrium for the inputs at t = 0.

`STNGPeRate(params, lanes, p0, u2_0)` steps any number of independent copies at once;
`step(u1, p, u2)` takes the stimulation (held over the step) and the cortical and striatal inputs
(held, or given at the step's start, midpoint and end). Tests: `test_holgado2010.py`.
