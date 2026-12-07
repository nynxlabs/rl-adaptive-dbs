# controllers/parkinsons/adc

The Bayesian adaptive dual controller of Grado, Johnson & Netoff (2018, PLoS Comput Biol, CC BY
4.0), written from the paper. `adapters/grado2018.py` runs it on the van Albada 2009 plant
(`plants/parkinsons/vanalbada2009/`), and `adapters/grado2018_panels.py` holds the replication
runs (pawtrace panels `grado-baseline`, `grado-fig7`, `grado-table1`).

- **Inner loop** (`inner.py`): an αSWIFT filter (slow minus fast complex-exponential windows)
  estimates beta power and phase from the LFP each step. `PhasePowerStimulator` sends a pulse
  when the phase crosses the trigger phase and the power is above the threshold.
  `ContinuousStimulator` is the continuous-DBS comparison.
- **Outer loop** (`optimizers/`): three ask/tell minimizers over (trigger phase, power
  threshold, amplitude), each scored on 10 s of measured beta power after 10 s of settling.
  - `GPLCB`: Gaussian process with a lower-confidence-bound acquisition (needs the `bo` extra,
    SciPy). It uses a periodic kernel for phase.
  - `NelderMead`.
  - `Direct` (Jones 1993).

## Where we filled gaps

The paper leaves out several details. Each one is a ledger entry in the private
`.pawtrace/papers/grado2018/ledger.yaml`:

- the plant state and beta frequency (full parkinsonian, 18 Hz; see the plant README);
- the LFP (GPi potential) and the noise;
- the SWIFT normalization and the power units;
- the pulse shape and the mV-per-mA scale (calibrated to the paper's printed optimum, 2.37 mA);
- the search bounds;
- the kernel hyperparameter priors, δ and the initial points;
- the Nelder-Mead and DIRECT settings;
- how regret is scored. The optimum f* comes from the parameter sweep's best points, re-run.
