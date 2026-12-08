# controllers/parkinsons/neuromorphic

Neuromorphic DBS controllers on the shared interfaces (`adapters/interface.py`): each reads a
biomarker every control period and sets the stimulation amplitude.

| Module | Controller | Source |
| --- | --- | --- |
| `lif.py` | `LifController.on_off(...)`: the current rises while the beta ARV is above the target and holds below it. `LifController.dual(...)`: rises above the upper target, falls below the lower one, holds between. | Biswas & An 2024 (arXiv 2407.17756), Eq. (1)-(2) and Tables 1-2 |

## Parameters

From the paper: tau_m = 5, R = 0.5 Ω, I = 5 mA, target 0.104 µV (on-off), targets 0.104 and
0.05207 µV (dual), current 0-3 mA. The paper leaves open how Eq. (1)-(2) move the current over
time, tau_m's unit, how the dual controller's current falls, the starting current and the
update period; each of our readings is a constructor argument (`law`, `tau_m_s`, `decrease`,
`amp_start_mA`, `control_period_s`). Defaults: the current moves at (dv/dt)/R while the neuron
fires (about 1 mA/s), tau_m in seconds, a symmetric ramp down, 0 mA at the start, 20 ms
updates. Our pawtrace ledger for the paper records why.

The comparison the paper reports (DBS off, open loop 2.5 mA, both LIF controllers; 30 s; MSE,
power and suppression efficiency) is `adapters/scenarios/biswas2024.py`. On the Fleming 2020
circuit it runs through `extras/fleming2020/biswas2024_panel.py`.
