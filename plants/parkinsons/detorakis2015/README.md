# plants/parkinsons/detorakis2015

A delayed neural field model of the STN-GPe network, from Detorakis, Chaillet, Palfi & Senova
(2015), "Closed-loop stimulation of a delayed neural fields model of parkinsonian STN-GPe network:
a theoretical and computational study", *Front. Neurosci.* 9:237, doi 10.3389/fnins.2015.00237
(CC BY 4.0). Our implementation, written from the paper. The defaults are the paper-only
reading. The authors' code (github gdetor/neuralfieldDBSmodel, BSD-3, commit 178b784) was read as
a reference afterwards, never copied: the `Params` options `grid`, `delay_offset`, `kernel_shift`,
`sigma_form`, `w22_form`, `noise_std_abs`, `alpha_mode` and `init` restate facts found there
(the ledger's code.* entries) for the labelled `code_informed` and `code_as_run` configs. The
code stage was opened from the first paper-only pass, so those configs keep that pass's readings
(`sigma_units="normalized"`, `mu2_mm=13.25`, `w22_norm="integral"`), not the defaults below.

## What it is

Two rate fields on a 1-D line of 15 mm, normalized to [0, 1] with 60 nodes: the STN (first 10
nodes, excitatory) and the GPe (last 10, inhibitory), with the 40 nodes between them standing for
the 10 mm gap. Each node relaxes toward a sigmoid of its delayed synaptic input:

    tau_i dz_i/dt = -z_i + S_i( sum_j int w_ij(r, r') z_j(r', t - |r - r'|/c_j) dr' + I_i(r, t) )

Gaussian STN-GPe kernels, a sparse GPe-GPe kernel, axonal delays of about 5 ms (STN to GPe) and
9 ms (GPe to STN), noisy cortical and striatal inputs, forward Euler at 1 ms. Stimulation is a
rate `u(r, t)` added to the STN input through a light gain `alpha(r)` (optogenetics).

The closed-loop controller from the same paper is
`controllers/parkinsons/baselines/field_proportional.py` (Eq. 2, 5, 6); the paper's five protocols
run from `adapters/detorakis2015_panels.py`.

## Use

```python
from plants.parkinsons.detorakis2015 import STNGPeField, Params
from controllers.parkinsons.baselines.field_proportional import FieldProportional

plant = STNGPeField(Params(), lanes=4, seed=0)     # 4 independent noise realizations
ctrl = FieldProportional(kc=2.0)                   # u = -k_c (z1 - 0)
for k in range(1000):                              # 1 s at dt = 1 ms
    u = ctrl(plant.z1) if k >= 500 else None
    z1, z2 = plant.step(u)
```

Lanes can carry their own `K12`, `K21`, `K22` and `alpha`, so parameter sweeps run vectorized.
This plant takes a continuous rate input, not pulses, so it is not wired to the pulse-based
`adapters/interface.py` yet.

## Gaps we filled

The paper leaves the grid, the delay discretization, the noise, the initial history and the length
scale of the kernel widths open, and its printed kernel arguments need a reading (we use
topographic bands on the block diagonal). We read the kernel widths on each population's own
[0, 1] (2.5 mm): that is the scale on which the printed Gaussian reproduces the paper's printed
GPe-GPe norm (0.954 against 0.95). Every value cites its item in our pawtrace spec; the choices,
the other readings the text allows (each still runnable through a `Params` switch) and their
effect are in the spec's ledger. At the printed values our build oscillates in the beta band at
~17 Hz, below the paper's ~19 Hz; one Euler step of loop delay is the whole gap. See
`docs/tracker.md`.
