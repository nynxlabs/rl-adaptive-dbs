# controllers/parkinsons/rl/sea_dbs — SEA-DBS skeleton

SEA-DBS (Ravivarapu et al., arXiv 2507.06326, CC BY 4.0), built from our private pawtrace spec
`.pawtrace/papers/ravivarapu/spec.yaml` only. This is a skeleton, not a rebuild: it has the
structure the spec states (actor, critic and predictive model; Gumbel-Softmax exploration with annealing; the
Eq. (7) reward; the Alg. 1 update), and nothing the spec leaves open is filled in.

- Every stated piece cites its spec item id in a code comment.
- Every `missing`, `ambiguous` or `contradicted` item is either a **required** `SeaDbsConfig`
  field (no default) or raises `NotImplementedError` naming the item. Gap values get decided in
  `.pawtrace/papers/ravivarapu/ledger.yaml`, not here.
- No training runs and no GPU. The tests run a few 60 ms episodes on the mock plant (a test
  double) with placeholder values marked test-only.

| Module | Holds | Needs torch |
| --- | --- | --- |
| `config.py` | `SeaDbsConfig`: stated values as defaults, every gap required | no |
| `equations.py` | Eq. (5) mean, Eq. (7) reward, Eq. (14) annealing | no |
| `action_map.py` | `SeaDbsActionMap`: a_t ∈ {0, 1} → `StimCommand` | no |
| `not_built.py` | stubs that raise for what the spec can't support yet | no |
| `networks.py` | actor, critic, predictive model | yes |
| `agent.py` | Gumbel noise and relaxed sample (Eq. 11-13), replay, the update (Eq. 2, 8-10, Alg. 1 lines 11-19), soft update | yes |
| `controller.py` | `SeaDbsController` on the shared interfaces | yes |

Install the learner with the `rl` extra (`pip install rl-adaptive-dbs[rl]`; the dev group
already includes it).

## Open items: where each lives

Every non-`stated` item in the spec, checked by `tests/test_sea_dbs.py`. "Required field"
means `SeaDbsConfig` won't construct without it. "Raises" means that reading, or the whole
piece, raises `NotImplementedError` with the item id.

| Item | Status | Where | Handling |
| --- | --- | --- | --- |
| `plant.model` | missing | plant side | not here: the controller runs on whichever plant the adapter pairs it with |
| `plant.neurons_per_population` | contradicted | plant side | not here |
| `plant.connectivity` | ambiguous | plant side | not here |
| `plant.synapses` | missing | plant side | not here |
| `plant.equations` | missing | plant side | not here |
| `plant.pd_condition` | missing | plant side | not here |
| `plant.dbs_pulse` | missing | `SeaDbsActionMap(amplitude=, pulse_width_ms=)` | required arguments (None explicitly = keep the plant's) |
| `plant.integrator` | missing | plant side | not here |
| `plant.reset` | missing | plant side | not here |
| `plant.seed` | missing | plant side | not here |
| `obs.psd_method` | missing | `not_built.gpi_beta_power`; `beta_signal`, `per_step_value` | P_beta from GPi spikes raises; the controller reads a ready P_beta signal from the plant (required fields name it and how a step's samples become one value) |
| `obs.psd_window` | missing | `not_built.gpi_beta_power` | raises |
| `obs.scale` | ambiguous | `obs_scale`, `beta_units` | required fields: P_beta in Eq. (7) = signal / `obs_scale` |
| `obs.n_obs` | missing | `n_obs`, `window_init` | required fields (window length; how it starts an episode) |
| `obs.network_input` | ambiguous | `network_input` | required: `mean` (reading 1) or `window` (reading 2) |
| `action.stim_frequency` | ambiguous | `SeaDbsActionMap(reading=, frequency_hz=)` | required: `train` (reading 1) is built; `gate` (reading 2) raises |
| `action.discretize` | missing | `discretize` | required: `argmax` or `categorical` |
| `action.critic_input` | missing | `critic_action`, `actor_action` | required (critic loss; actor loss) |
| `action.eval_mode` | missing | `eval_mode` | required: `sample` or `greedy` |
| `reward.energy_term` | ambiguous | `energy_term` | required: `none` (reading 1) is built; `unstated_cost` (reading 2) raises |
| `reward.timing` | missing | `reward_from` | required: `next_window` or `current_window` |
| `algo.q_target.eq3` | contradicted | `not_built.q_target_eq3` | raises; SEA-DBS itself uses Eq. (9) (stated) |
| `algo.rhat_source` | ambiguous | `rhat_source` | required: `stored` (reading 1) or `recomputed` (reading 2) |
| `algo.target_action` | missing | `target_action` | required |
| `algo.terminal` | missing | `terminal` | required: `mask` or `bootstrap` |
| `algo.pred_params` | ambiguous | `pred_params` | required: `separate` (reading 1) is built; `shared` (reading 2) raises |
| `algo.warmup` | missing | `update_after`, `random_action_steps` | required fields |
| `algo.predictive_target_updates` | ambiguous | `target_update` | required: `soft` (reading 1) is built; `other` (reading 2) raises |
| `explore.gs_composition` | ambiguous | `gs_composition` | required: `once` (reading 1) or `literal_twice` (reading 2) |
| `explore.anneal_params` | missing | `tau_0`, `tau_min`, `lambda_tau` | required fields |
| `explore.anneal_clock` | ambiguous | `anneal_clock` | required: `episode_step` (reading 1) or `global_step` (reading 2) |
| `explore.n_classes` | missing | `n_classes` | required; 2 is built, anything else raises (one logit makes Eq. 11 constant) |
| `arch.actor` | missing | `actor_hidden`, `activation` | required fields |
| `arch.critic` | missing | `critic_hidden`, `activation`, `critic_action_at` | required fields |
| `arch.pred_model` | missing | `pred_hidden`, `activation`, `pred_action` | required fields |
| `train.pred_lr` | missing | `pred_lr` | required |
| `train.soft_update_rate` | missing | `soft_update_rate` | required |
| `train.optimizer` | missing | `optimizer` | required: `adam` or `sgd` |
| `train.init` | missing | `init` | required: `torch_default` or `xavier_uniform` |
| `train.seeds` | missing | `not_built.evaluate` | raises (run protocol; no training runs yet) |
| `baseline.ddpg` | missing | `not_built.ablation_variant` | raises |
| `ablation.training_budget` | missing | `not_built.ablation_variant` | raises |
| `ablation.gs_name` | ambiguous | `not_built.ablation_variant` | raises |
| `eval.table2_protocol` | ambiguous | `not_built.evaluate` | raises |
| `eval.table2_averaging` | ambiguous | `not_built.evaluate` | raises |
| `eval.inference_steps` | missing | `not_built.evaluate` | raises |
| `eval.fig4_aggregation` | missing | `not_built.evaluate` | raises |
| `eval.ptq_fp16` | missing | `not_built.quantize_fp16` | raises |
| `panel.fig3` | contradicted | `gs_order` | required: `caption` (reading 1, matching Eq. 11-13) is built; `boxes` (reading 2) raises |

## Gaps found while building

These aren't spec items yet. They're candidates for the spec or the ledger, and are required
fields until then:

- `update_order`: Alg. 1 lists the critic, actor and predictive losses (lines 14-16) without
  saying whether the actor loss uses the critic before or after its step.
- `pred_action`: what form of a_t the predictive model f_theta(s_t, a_t) takes (executed
  one-hot, relaxed sample, or logits).
- `critic_action_at`: where the action enters the critic; only "at the input" is built.

## Stated items used

`obs.state.eq4`, `obs.mean.eq5`, `action.space.eq6`, `reward.eq7`, `reward.threshold`,
`algo.backbone`, `algo.critic_loss.eq2`, `algo.q_target.eq9`, `algo.actor_loss`,
`algo.pred_model.eq8`, `algo.pred_loss.eq10`, `algo.update_schedule`, `algo.soft_update`,
`explore.gs.eq11`, `explore.gumbel_noise.eq12`, `explore.logits.eq13`, `explore.anneal.eq14`,
`train.actor_lr`, `train.critic_lr`, `train.gamma`, `train.buffer_size`, `train.batch_size`,
`train.episodes`, `train.episode_length`. Eq. (1), the beta band and the GPi source
(`obs.beta_power.eq1`, `obs.beta_band`, `obs.gpi_source`) are named in
`not_built.gpi_beta_power`, which waits on the PSD method.
