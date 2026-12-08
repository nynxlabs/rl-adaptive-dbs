# rl-adaptive-dbs

A shared testbed for adaptive deep brain stimulation (DBS) controllers. We want reinforcement learning (RL) controllers and the conventional controllers they're measured against to run on the same simulated brain circuits, scored the same way, so their results can be compared directly.

## Status

We're rebuilding this project from scratch, together with [pawtrace](https://github.com/nynxlabs/pawtrace), our pipeline for rebuilding and checking published computational research. An earlier version of this repository has been retired; this one starts over.

No simulated circuit runs yet. The interfaces, the conventional baselines and a SEA-DBS skeleton run on a toy test plant that models nothing. We're starting with one simulated circuit and three published RL controllers:

- **Circuit:** the cortex–basal ganglia–thalamus model of Kumaravelu, Brocker & Grill (2016), J Comput Neurosci, which we rebuild from the paper itself.
- **RL controllers:**
  - Mehregan et al. (2024), IEEE MobileCloud
  - Nguyen et al. (2025), IEEE ISCAS
  - Ravivarapu et al., SEA-DBS ([arXiv:2507.06326](https://arxiv.org/abs/2507.06326))

## What it will hold

- **`plants/`** — simulated circuits, each rebuilt from its paper, with tests and a record of where every parameter comes from.
- **`controllers/parkinsons/rl/`** — the published RL controllers.
- **`controllers/parkinsons/neuromorphic/`** — spiking and leaky integrate-and-fire (LIF) controllers, starting with the on-off and dual LIF controllers of Biswas & An (2024).
- **`controllers/parkinsons/baselines/`** — conventional controllers: no stimulation, continuous DBS, and closed-loop rules such as threshold and proportional–integral control.
- **`adapters/`** — the glue that lets each controller run on every circuit its signals line up with.

Our pawtrace project for these papers (each paper's spec, its ledger and the gates it has to pass) is kept separately for now.

## License

Our own code is Apache-2.0, Copyright (c) 2026 nynxlabs LLC: see [LICENSE](LICENSE) and [NOTICE](NOTICE). This is a hub of other people's research, so each piece keeps its own license and credit. Permissive pieces may be copied in with their license; copyleft, non-commercial and other restricted code is linked from upstream as an opt-in extra, never copied in; unlicensed code stays out. The map is in [LICENSES.md](LICENSES.md).
