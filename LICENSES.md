# Licenses

rl-adaptive-dbs is a hub: it brings together models, controllers and techniques from other
people's research. We don't need to own all of it. **Each piece keeps its own license**, and we
credit its authors. Our own code is Apache-2.0, Copyright (c) 2026 nynxlabs LLC
([LICENSE](LICENSE), [NOTICE](NOTICE)).

## How a piece gets in

- **Vendored** (copied into this repo): only permissively licensed, small, stable pieces (MIT,
  BSD, Apache-2.0 for code; CC BY for non-code). Its license text and notice stay next to it.
- **Linked** (not in this repo: installed or fetched from upstream at install time):
  - copyleft code (GPL, LGPL, AGPL), as an opt-in module that imports it from its own package,
    so the core stays Apache-2.0;
  - non-commercial or academic-only terms (CC BY-NC, "research use only");
  - code whose authors allow use but not redistribution;
  - big maintained upstreams (e.g. NEURON, Stable-Baselines3, NetPyNE, Gymnasium), as ordinary
    dependencies;
  - anything that needs proprietary tools (e.g. MATLAB);
  - large datasets or model weights, and data under a use agreement.
- **Extra** (our own opt-in package under `extras/<id>/`, with its own license): the glue around
  linked copyleft code is licensed to match it (e.g. GPL-3.0), installed only on request, and
  never imported by the Apache-2.0 core.
- **Reference** (read for facts only): papers and code we take equations, values or conventions
  from, without copying their code or text.
- **Excluded:** code with no license and no written permission stays out entirely, linked or
  not, until its rights holders grant use; then we follow what they grant.
- **Excluded, run privately:** an excluded model may still be run on our own machines, from a
  private copy we never publish, push or share, when the maintainers decide so for that model. Only
  numbers from those runs are published (metrics and results tables), crediting the model's
  authors. Nothing derived from its code enters this repository: no code, no adapter that
  imports it, no data it generated beyond those numbers. Today this covers one model: the
  Kumaravelu, Brocker & Grill 2016 network (ModelDB 206232), run through a private Python port
  (the maintainers, Dec 7 2026). Our clean-room rebuild of that model is separate: whoever works on the
  private copy never writes the rebuild or its spec.

Papers are separate: what we may do with each paper (quote it, publish crops, give it to AI
tools) is set in its pawtrace spec, which we keep separately; its license and AI-tools rule are
repeated in `licenses.yaml` so the table below shows them.

## Map

Generated from [`licenses.yaml`](licenses.yaml) by `uv run python tools/licenses.py --write`;
paper licenses and AI rules are checked against each paper's pawtrace spec where we have it. The
tests fail if this table is stale or a piece breaks the rules above.

<!-- licenses-table:start -->
| Piece | Kind | Mode | License | AI tools | Credit / source |
|---|---|---|---|---|---|
| rl-adaptive-dbs (plants, controllers, adapters, baselines, recipes, tests) | code | own | Apache-2.0 |  | nynxlabs LLC · `.` |
| Kumaravelu 2016 cortex-basal ganglia-thalamus plant (clean-room rebuild) | plant | own | Apache-2.0 (paper: publisher-copyright) | allowed | Model: Kumaravelu, Brocker & Grill (2016), J Comput Neurosci. Our implementation, written from the paper. · `plants/parkinsons/kumaravelu2016/` · Not on main yet. |
| Kumaravelu et al. ModelDB code (model 206232) and its GitHub mirror | code | excluded | none |  | Kumaravelu, Brocker & Grill · `https://modeldb.science/206232` · until: the rights holders grant use in writing; Run privately (the maintainers, Dec 7 2026): we run the model on our own machines through a private Python port we never publish, and publish only numbers from those runs, credited as Kumaravelu, Brocker & Grill 2016, ModelDB 206232. Nothing derived from its code is in this repository. |
| Detorakis 2015 delayed neural field STN-GPe plant | plant | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Model: Detorakis, Chaillet, Palfi & Senova (2015), Front Neurosci 9:237 (CC BY 4.0). Our implementation, written from the paper; the options labelled code.* restate facts read from the authors' code (code.detorakis2015), none of it copied. · `plants/parkinsons/detorakis2015/` |
| Proportional closed-loop field stimulation (Detorakis et al. 2015, Eq. 2, 5, 6) | controller | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Method: Detorakis, Chaillet, Palfi & Senova (2015), Front Neurosci 9:237 (CC BY 4.0). Our implementation, written from the paper; adapters/detorakis2015_panels.py runs its protocols. · `controllers/parkinsons/baselines/field_proportional.py` |
| Detorakis et al. code (github gdetor/neuralfieldDBSmodel) | code | reference | BSD-3-Clause |  | Detorakis, Chaillet, Palfi & Senova · `https://github.com/gdetor/neuralfieldDBSmodel` · read only at commit 178b784 for gap facts (labelled code.* in the spec's ledger); treated as GPL since the paper says GPL, so nothing is copied or vendored, and running it would be a linked opt-in extra |
| So, Kent & Grill 2012 (cited by the plant for synapse conventions) | paper | reference | see spec |  | So, Kent & Grill (2012) · Spec lands with the plant. |
| Bronte-Stewart et al. 2020 (single- and dual-threshold adaptive DBS; cited by the baselines) | paper | reference | see spec |  | Bronte-Stewart et al. (2020) · CC BY. Cited by name in controllers/parkinsons/baselines/ (continuous, single and dual threshold); no values taken yet. Spec lands with its baseline presets. |
| Su et al. 2019 (closed-loop DBS on a model; cited by the P / PI baselines) | paper | reference | see spec |  | Su et al. (2019) · CC BY. Cited by name in controllers/parkinsons/baselines/pi.py; no values taken yet. Spec lands with its baseline presets. |
| Zhu et al. 2021 (closed-loop DBS on a model; cited by the P / PI baselines) | paper | reference | see spec |  | Zhu et al. (2021) · CC BY. Cited by name in controllers/parkinsons/baselines/pi.py; no values taken yet. Spec lands with its baseline presets. |
| SEA-DBS controller (Ravivarapu et al.) | controller | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Method: Ravivarapu et al., arXiv 2507.06326 (CC BY 4.0). Our implementation. · `controllers/parkinsons/rl/sea_dbs/` |
| Mehregan et al. 2024 controller | controller | own | Apache-2.0 (paper: publisher-copyright) | never | Method: Mehregan et al. (2024), IEEE MobileCloud. Our implementation. · `controllers/parkinsons/rl/ddpg/` |
| Nguyen et al. 2025 controller | controller | own | Apache-2.0 (paper: publisher-copyright) | never | Method: Nguyen et al. (2025), IEEE ISCAS. Our implementation. · `controllers/parkinsons/rl/snn/` |
| CL-DBS-RL (Nguyen group follow-up code) | code | reference | MIT |  | Binh Nguyen · `https://github.com/howyoubinh/CL-DBS-RL` · Gap-fill values only, no code copied. If code is ever vendored, keep its MIT license + notice with it. Its plant files port the Kumaravelu model and keep that model's status. |
| Fleming, Dunn & Lowery 2020 paper (Front. Neurosci. 14:166) and its Supplementary Material | paper | reference | CC-BY-4.0 | allowed | Fleming, Dunn & Lowery (2020), Frontiers in Neuroscience 14:166, doi:10.3389/fnins.2020.00166 · Spec written from the paper only; the authors' code is not a source for it. |
| Opri et al. 2025 (J. Neural Eng. 22:046055), DBS-induced local evoked potentials (DLEP) | paper | reference | CC-BY-4.0 | allowed | Opri, Isbaine, Borgheai, Bence, Jafari Deligani, Willie, Gross, Au Yong & Miocinovic (2025), Journal of Neural Engineering 22(4):046055, doi:10.1088/1741-2552/adf99f · adapters/dlep.py follows its Methods (our implementation, written from the paper only; the authors released no code). Its stimulation protocol runs on the Fleming 2020 circuit through extras/fleming2020/dlep_panel.py. |
| Fleming, Orłowski, Lowery & Chaillet 2020 (Front. Neurosci. 14:639), self-tuning DBS controller | paper | reference | CC-BY-4.0 | allowed | Fleming, Orłowski, Lowery & Chaillet (2020), Frontiers in Neuroscience 14:639, doi:10.3389/fnins.2020.00639 · Spec written from the paper only (clean room); the authors' code is not a source for it. |
| Self-tuning DBS controller and its scenario runner (Fleming et al. 2020) | controller | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Method: Fleming, Orłowski, Lowery & Chaillet (2020), CC BY. Our implementation, written from the paper only; the scenarios and measures are in adapters/scenarios/fleming2020_selftuning.py. · `controllers/parkinsons/baselines/self_tuning.py` |
| Delayed STN-GPe firing-rate plant (Nevado-Holgado et al. 2010, as Join et al. 2026 print it) | plant | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Model: Nevado-Holgado, Terry & Bogacz (2010), J Neurosci; equations and values from Join, Orłowski, Chaillet, Lowery, Mounier & Fliess (2026), CC BY 4.0 (HAL hal-05551494). Our implementation, written from the Join paper. · `plants/parkinsons/holgado2010/` |
| Model-free intelligent proportional (iP) controller and beta peak-to-peak readout (Join et al. 2026) | controller | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Method: Join, Orłowski, Chaillet, Lowery, Mounier & Fliess (2026), CC BY 4.0 (HAL hal-05551494); model-free control after Fliess & Join. Our implementation, written from the paper; the readout is adapters/beta_p2p.py and adapters/join2026_panels.py runs its three scenarios. · `controllers/parkinsons/baselines/model_free_ip.py` |
| Firing-rate model code linked by Fleming, Orłowski, Lowery & Chaillet 2020 | code | excluded | none |  | Orłowski, Chaillet and co-authors · `https://github.com/silvanx/self-tuning-control` · until: the rights holders grant use in writing; even then not for the clean-room rebuild of this paper; Named in the paper's Data Availability statement. No license as far as we know; we haven't opened it, since this paper is a clean-room rebuild. |
| Biswas & An 2024 (arXiv 2407.17756), neuromorphic LIF DBS controllers | paper | reference | CC-BY-NC-SA-4.0 | allowed | Ananna Biswas and Hongyu An (2024), Preliminary Results of Neuromorphic Controller Design and a Parkinson's Disease Dataset Building for Closed-Loop Deep Brain Stimulation, arXiv:2407.17756 · Read for its methods and numbers only; none of its text or figures is copied (NC-SA covers those). The authors released no code. |
| On-off and dual LIF DBS controllers and their comparison runner (Biswas & An 2024) | controller | own | Apache-2.0 (paper: CC-BY-NC-SA-4.0) | allowed | Method: Biswas & An (2024). Our implementation from the paper's equations and tables; the comparison and its measures are in adapters/scenarios/biswas2024.py, the beta ARV readout in adapters/beta_arv.py. · `controllers/parkinsons/neuromorphic/lif.py` |
| PESD, Parkinson's Electrophysiological Signal Dataset (Brain-Inspired AI Lab, Michigan Tech) | data | linked | CC0-1.0 |  | Brain-Inspired AI Lab, Michigan Tech; the dataset asks users to cite Biswas & An (2024), arXiv:2407.17756 · `https://github.com/Brain-Inspired-AI-Lab/Parkinson-Electrophysiological-Signal-Dataset-PESD` · About 770 MB; cloned by the user, never copied into this repo. adapters/datasets/pesd.py reads it to check our beta ARV readout. |
| van Albada & Robinson 2009 basal ganglia-thalamocortical mean-field plant (clean-room rebuild) | plant | own | Apache-2.0 (paper: arXiv-nonexclusive) | allowed | Model: van Albada & Robinson (2009), J Theor Biol 257:642-663 (Paper I) and 257:664-688 (Paper II); read from the authors' arXiv postings 1801.01822 and 1801.01821. Our implementation, written from the papers. · `plants/parkinsons/vanalbada2009/` · Paper I's arXiv copy prints Table 2 cut off; we derived the 16 missing values from the paper's own printed fixed-point rates (Table 3) and loop gains. The journal copy (Elsevier, subscription) is not used. |
| van Albada, Gray, Drysdale & Robinson 2009, Paper II (dynamics, spectra; arXiv 1801.01821) | paper | reference | arXiv-nonexclusive | allowed | van Albada, Gray, Drysdale & Robinson (2009), J Theor Biol 257:664-688 |
| Bayesian adaptive dual controller (Grado, Johnson & Netoff 2018) | controller | own | Apache-2.0 (paper: CC-BY-4.0) | allowed | Method: Grado, Johnson & Netoff (2018), PLoS Comput Biol 14(12):e1006606 (CC BY 4.0). Our implementation, written from the paper; adapters/grado2018.py runs it on the van Albada plant. · `controllers/parkinsons/adc/` |
| Grado et al. ModelDB code (model 247310) | code | excluded | none |  | Grado, Johnson & Netoff · `https://modeldb.science/247310` · until: the rights holders grant use in writing |
| Fleming, Dunn & Lowery 2020 model code | code | linked | GPL-3.0 |  | Fleming, Dunn & Lowery · `https://github.com/John-E-Fleming/Parkinsons_Cortical_Basal_Ganglia_Network_Model` · The first author's own repository (companion code to the paper, per its readme); its LICENSE is byte-identical to the FSF GPL-3.0 text. Fetched at install time, pinned to commit ab1d9da, for the opt-in extras/fleming2020 module only; never copied into this repo. |
| Fleming 2020 model runner (opt-in module rl-adaptive-dbs-fleming2020) | code | extra | GPL-3.0 |  | nynxlabs LLC glue around Fleming, Dunn & Lowery (2020)'s GPL-3.0 code: fetch, install, two patches, runner, pawtrace panel entries. Install with `bash extras/fleming2020/install.sh`; the core never imports it. · `extras/fleming2020/` |
| NEURON 7.8.2 (simulator, extras/fleming2020 only) | library | linked | NEURON license (7.8.2 wheel metadata: 'Copyright (c) Michael Hines (BSD compatible)'; BSD-3-Clause from 8.0) |  | Michael Hines and the NEURON developers · `https://neuron.yale.edu/neuron/` · Installed from PyPI into the extra's own environment; not redistributed. |
| PyNN 0.9.4 (extras/fleming2020 only) | library | linked | CeCILL-2.0 |  | The PyNN team · `https://github.com/NeuralEnsemble/PyNN` · Installed from PyPI into the extra's environment; install.sh then copies the authors' Updated_PyNN_Files over it, as the authors' readme instructs (in the gitignored .venv, not in this repo). |
| nrnutils 0.2.0 (extras/fleming2020 only) | library | linked | CeCILL |  | Andrew Davison · `https://pypi.org/project/nrnutils/` |
| neo 0.7.2, quantities 0.12.3, lazyarray 0.3.3 (extras/fleming2020 only) | library | linked | BSD-3-Clause |  | NeuralEnsemble developers; python-quantities developers · `https://github.com/NeuralEnsemble` |
| SciPy (the core's optional `signal` and `bo` extras: the beta ARV readout and .mat datasets, the Grado 2018 optimizers; 1.4.1 in extras/fleming2020) | library | linked | BSD-3-Clause |  | SciPy developers · `https://scipy.org` |
| pawtrace | tool | linked | Apache-2.0 |  | nynxlabs LLC · `https://github.com/nynxlabs/pawtrace` |
| NumPy | library | linked | BSD-3-Clause |  | NumPy developers · `https://numpy.org` |
| JAX 0.12.1 with the CUDA 12 plugin (extras/fleming2020/twin only: the GPU twin of the Fleming 2020 circuit) | library | linked | Apache-2.0 |  | The JAX authors · `https://github.com/jax-ml/jax` · Installed by uv into the twin's own environment (extras/fleming2020/twin/pyproject.toml); not redistributed. jax[cuda12] pulls in jaxlib, ml_dtypes, opt_einsum (Apache-2.0 / MIT) and NVIDIA's CUDA runtime wheels (nvidia-*-cu12, NVIDIA's own license), which stay in that environment. |
| PyTorch (optional `rl` extra, for the RL controllers) | library | linked | BSD-3-Clause |  | PyTorch contributors · `https://pytorch.org` · Optional extra `rl` (uv installs the CPU-only build). Its wheel bundles third-party code under permissive licenses (Apache-2.0, BSD, MIT, BSL-1.0, ISC, Zlib); it pulls in sympy, mpmath, networkx, jinja2, markupsafe, fsspec (BSD), filelock, setuptools (MIT) and typing-extensions (PSF-2.0). |
<!-- licenses-table:end -->
