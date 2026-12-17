# Porting DYNDAG's guarantees to hybrid S1/S2 systems: where jepadag 0.2.0 stands

This page answers four questions:

1. Which kinds of hybrid System-1 / System-2 systems exist (section 2)?
2. What does jepadag do for each kind **today** (sections 3 and 4)?
3. What did the porting round that produced version 0.2.0 close (section 5)?
4. What is still open, and in what order should it be built (section 6)?

It is a status page, not a tutorial. The guide with executed examples is
[`JEPADAG.md`](JEPADAG.md); the item-by-item backlog with a first slice for every open item is
[`JEPADAG_BACKLOG.md`](JEPADAG_BACKLOG.md); research questions no code can settle are in
[`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md).

**How this page was checked.** Every "yes", "by hand" and "part" in section 3 names a test in
`jepadag/tests`. A test (`test_s1s2_porting_doc`) checks that every test, function and class
named on this page exists, that every name listed as "not built" is absent from the package,
and that the three tables of section 5 and 6 together list each of the 92 scoped gap ids
exactly once. The tests were run on small planted examples with scripted or toy models. No
hosted language model, trained checkpoint, simulator or robot was used.

---

## 1. Terms

Each term is used below with exactly this meaning.

- **System 1 (S1)**: the fast component that proposes (a language model, a policy network, a
  drafter).
- **System 2 (S2)**: the slow component that checks, scores, searches or plans (a JEPA world
  model scoring a plan by its *energy*, a verifier, a judge, an optimizer).
- **Node**: one step of a run. **Executor**: the function that computes a node's output.
- **Activity**: one recorded call to a model, tool or environment inside a node. Its key is a
  hash of the request, so the same request can be answered from the log.
- **Log**: the append-only, hash-chained list of events of a run. **Replay**: rebuilding the
  run from the log alone. **Verify**: replaying and checking every hash.
- **Merge** (written φ): a node that turns several candidates into one output, for example a
  vote or "take the lowest energy". A merge is **pure** when its output depends only on its
  recorded inputs. A **selector** is the rule a merge applies.
- **Counterfactual**: a new run that answers "what if this node had been removed or changed?".
  **Pin**: a recorded output reused in a counterfactual instead of being recomputed. **Cone**:
  the changed node and everything downstream of it; only the cone is re-executed.
- **Game**: a set of *players* (candidates, agents, a verifier) and a value for every
  *coalition* (subset) of them. **Shapley value**: a player's average contribution over all
  orders in which the players could join. This is what "credit" and "attribution" mean here.
- **Direct effect**: a player's credit when only the merge is re-evaluated over recorded
  inputs (no model call). **Total effect**: its credit when everything downstream of it is
  re-executed.
- **Separable**: no player's recorded output depends on another player. Only then do the
  direct effect and the total effect of removing a proposal coincide.
- **Address**: a name a node declares for itself that stays the same when the graph is
  rebuilt and the node gets another internal id.
- **Effect**: what an activity declares about itself: `pure`, `deterministic`, `stochastic`,
  or one of the three kinds that must not be blindly repeated: `stateful` (reads or writes a
  store), `actuating` (acts on the world), `irreproducible` (a hosted model, a human, a
  deadline).
- **Fail closed**: refuse with a named error instead of returning a result that may be wrong.
- **Common random numbers**: the same random draws reused in every run being compared, so
  that differences are not noise.
- **Exact**: computed in rational arithmetic from recorded values, with no sampling. "Exact"
  never means "true of the real system": it means exact for the game that was defined.

---

## 2. The families

The scoping exercise analysed ten families (F1 to F10) by encoding each against jepadag and
running it. Its critic added four more (F11 to F14), examined on toy stand-ins by one agent
only. The order below is from "closest to what jepadag was built for" to "furthest".

| Id | Family | Shape | Example | What makes it hard |
|---|---|---|---|---|
| F1 | Propose, verify, select | K proposals, each scored by S2, one merge | Best-of-N: a language model proposes plans, a JEPA scores them, the lowest energy wins | Pools of hundreds of candidates; one batched S2 call for all candidates; values that are not right/wrong |
| F9 | Ensembles and debate | Several agents vote; or agents read each other for R rounds, then vote | Self-consistency; multi-agent debate with a judge | An agent spans several nodes; later rounds depend on earlier ones; several verifiers |
| F2 | Refine / critique loops | S1 drafts, S2 critiques, S1 revises, until accepted | Draft, check, repair | The number of rounds is decided at run time; removing one round changes all later ones |
| F6 | Gating / routing | A router accepts the S1 answer or escalates to S2 | Cascades, "verify only when unsure" | The branch not taken was never run; "router absent" has no obvious meaning |
| F3 | Search with a prior and a value | S1 suggests moves, S2 evaluates states, a tree grows | Beam search, tree-of-thought, MCTS over a world model | The tree differs in every counterfactual; who the "players" are is a research question |
| F8 | Draft / verify at fine granularity | Per block: a small model drafts, a large one accepts or corrects | Speculative decoding; energy filtering of action chunks | Long chains; an exact acceptance rule makes the drafter change cost but not content |
| F4 | Optimizer seeded by S1 | S1 gives seeds; rounds of sample, score, refit; a guard picks the result | CEM or MPPI planning seeded by a policy (INTACT's Guarded A) | The output may be a synthesized plan, not one of the candidates; random streams shared across rounds |
| F5 | Hierarchical / multi-timescale | A slow planner sets subgoals for a fast controller | A language-model planner over a JEPA controller | Goals may be latent vectors; the two levels run at different rates |
| F7 | Amortization / training loops | S2's selections become training data for the next S1 | Distilling a planner into a policy | Training is stochastic and external; checkpoints are large; runs must cite other runs |
| F10 | Closed-loop control | Per step: S1 acts, S2 shields, the environment answers | A robot or simulator in the loop | The environment has side effects; a counterfactual must not repeat them |
| F11 | One model, two modes | One model "thinks" and then answers | A reasoning language model with a thinking budget | The thinking may be hidden; two S2s can coexist (internal and external) |
| F12 | Anytime / budget-bounded S2 | S2 returns its best result when a budget ends | Best-of-N at several N; a planner with a deadline | A wall-clock deadline is a hidden input |
| F13 | Guardrail / selective prediction | S2 decides whether any candidate may be released | Abstain, refuse, defer to a human | "No answer" is a valid, valued outcome |
| F14 | Stateful S1 with S2-gated writes | Retrieve from a store, propose, verify, write back | Memory, skill libraries, retrieval | The store links runs in time; its entries are what one wants credit for |

The critic also considered twelve further candidates (symbolic S2, human in the loop, a world
model used as a tool by a language-model planner, asynchronous dual process, jointly trained
verifiers, multimodal S1, world-model ensembles, evolutionary search, imagination training,
adversarial S2, active perception, fleet budgets). Eleven map onto the fourteen families
above with needs already in the backlog; one was rejected.

---

## 3. What jepadag supports now, family by family

### 3.1 What holds for every family

These mechanisms do not depend on the family. They hold for any graph written with jepadag
executors, including the hand-written ones of section 3.3.

| Mechanism | What is guaranteed | What is not | Certified by |
|---|---|---|---|
| Record, replay, verify | Every run ends by re-reading its log and comparing all hashes; `verify_run` repeats this offline. A changed, inserted, reordered or deleted event is detected. | The chain is unkeyed: someone who rewrites a whole run can recompute it. Detection then needs a digest stored elsewhere. | `test_core_log`, `test_core_runner` |
| Interventions find their target | A counterfactual can target a node by id, address, lineage key or kind (`Target`). The log records which nodes each target bound. An id target that missed a re-created node raises `UnappliedIntervention`; an id that now names a different address raises `InterventionAddressMismatch`. A target whose node was never created in the new world is recorded as `not_created`, and raises under `strict_targets=True`. | "Missed" for id targets is a rule of thumb on lineage keys. A node without an address can only be followed by key or kind. | `test_core_targets` |
| Side effects are not repeated blindly | A counterfactual refuses, before logging anything, to re-execute an activity declared `stateful`, `actuating` or `irreproducible`, unless the caller passes `allow_effects` or an `effect_handlers` entry (both logged). | Only declared activities are protected, and nothing checks that a declaration is true. | `test_core_effects_cf` |
| Credit by re-execution | `CounterfactualGame`: each coalition is a stored, verified counterfactual run; players can be removals, replaced outputs, other params or replacement executors; a call budget; a hash-chained manifest that `verify_manifest` checks against the runs. | Exact only when the report's regime is `exact`. With `seeds=` the result is the mean over the seed list given, with a standard error. Enumeration stops at 20 players; above that the game refuses and names the sampling estimator to use. The value function and replacement executors are named in the log, not identified. | `test_games_counterfactual` |
| Variance of one node | `node_variance`: resample one node (or a set) S times, count how often the outcome changes, with an exact binomial interval. Unchanged descendants are reused from the log. | It counts changes of a discrete outcome; there is no variance measure for continuous outcomes. With 8 resamples the interval is wide (0 flips of 8 gives an upper bound near 0.37). | `test_hybrid_variance_ext` |
| Resume after an interruption | `resume_run` continues an interrupted run in the same log; recorded activities are not called or billed again. | An activity whose function finished but whose event had not been written is called again. For an `actuating` activity that means the action can fire twice. Counterfactual runs are not resumed. | `test_lifecycle_resume` |
| Cost | `billed_cost` (what this run paid) and `world_cost` (what the world it describes costs). | One number without a unit. | `test_core_fold_ext`, `test_core_runner_contracts` |

One limit applies to every re-execution, and is easy to miss. Reuse works **per node, not per
activity**. A cone node whose inputs changed runs again, and a model call it makes is billed
again even when the request is identical to the recorded one. `reuse_unchanged=True` (the
default in `CounterfactualGame` and `node_variance`) reuses only nodes whose inputs are
byte-identical (`test_f8_a_draft_verify_chain_replays_and_a_drafter_swap_reaches_every_block`).

### 3.2 The table

Reading the cells:

- **yes**: a shipped function does it, and a test in the family note certifies it.
- **by hand**: there is no ready-made part. You write the executors yourself; the mechanisms
  of section 3.1 then apply. A test encodes a toy version of the family.
- **part**: a slice works; the note says which.
- **generic**: nothing family-specific exists and no test encodes this family for this
  column. The mechanisms of section 3.1 apply as for any graph.
- **no**: not built.

Columns: **Record** = record, replay and verify a run of this family. **Parts** = ready-made
builders and executors. **Merge credit** = exact Shapley values at a stored merge with zero
model calls (the direct effect). **Re-execution credit** = credit through
`CounterfactualGame` (the total effect). **Effects and state** = protection of side effects
and external state.

| Family | Record | Parts | Merge credit | Re-execution credit | Effects and state | Largest thing missing |
|---|---|---|---|---|---|---|
| F1 Propose, verify, select | yes | yes | yes | yes | part | One batched S2 call whose entries are players; recorded outcome values |
| F9 Ensembles, debate | yes (vote), by hand (debate) | part | yes (single-round vote) | yes | part | Declared equivalence of mixed answers; a zero-call game for several verifiers |
| F2 Refine loops | by hand | no | part | by hand | generic | A loop primitive with logged stop decisions |
| F6 Routing | by hand | no | part | part | generic | Branch templates, forced branches, logged propensities |
| F3 Search | by hand | no | part | by hand | generic | A definition of search attribution; latent-step executors |
| F8 Draft / verify | by hand | no | no | by hand | generic | Prefix-acceptance merges and their exactness certificates |
| F4 Seeded optimizer | part | part | yes (final guard) | generic | generic | A multi-round CEM builder; merges that combine instead of select |
| F5 Hierarchical | by hand | part | part | generic | generic | Latent goals; a clock for the two rates |
| F7 Training loops | by hand | part | part | generic | generic | Training runs as nodes; runs that cite other runs; a store for checkpoints |
| F10 Closed-loop control | by hand | no | part | part | part | An environment protocol (snapshot, restore) and a test of its fidelity |
| F11 One model, two modes | yes | part | yes (external verifier only) | generic | part | The model's internal reasoning as a node or player |
| F12 Anytime S2 | yes (logical budgets) | part | yes | generic | part | Deadline-bounded work recorded so it can be repeated |
| F13 Guardrail | yes | yes | yes | generic | generic | Set-valued selectors; a run status that says "abstained" |
| F14 Stateful S1 | by hand | no | no | part | part | A versioned store; memory entries as players |

### 3.3 Family notes

Each note says what the cells above mean and names the tests. "Not built" names are checked
to be absent from the package.

**F1 Propose, verify, select.**
- *Record, parts:* `build_s1s2` builds the graph; `ProposerExecutor`, `VerifierExecutor` and
  `PhiExecutor` are generic; `jepadag.adapters.llm` gives recorded language-model proposers and
  judges; `jepadag.adapters.intact` gives JEPA proposers, energy verifiers and a noise pool
  around one actor call (`IntactPlanNoiseExecutor`). Tests: `test_llm_hybrid` ::
  `test_s1_llm_s2_verifier_end_to_end_with_shapley_over_proposers`,
  `test_reversed_roles_llm_judge_as_system_2`; `test_s1s2_wp6_intact_hybrid`.
- *Merge credit:* `phi_game` is exact by enumeration up to 20 candidates. For selectors that
  only rank (`ArgminEnergy`; `EnergyAnchored` at margin 0; `ThresholdAccept`; `FirstAccept`) a
  closed form is exact at any pool size
  (`test_385_candidate_pool_has_exact_closed_form_shapley_in_under_a_second`). Other selectors
  above 20 candidates are refused and can be estimated with an interval
  (`test_thirty_player_majority_vote_is_refused_and_estimated_with_an_interval`).
  `verifier_ledger` gives the verifier's own share for one verifier, and counts a proposal
  whose S2 call failed (`test_s2_failure_keeps_the_proposal_in_the_s1_only_world_neutral_not_rescued`).
  If one S2 call scored several proposals, the game is refused (`NonSeparableGame`) unless the
  caller declares `semantics="pin"`
  (`test_batched_wiring_is_refused_by_default_naming_proposal_to_verifier_pairs`).
- *Re-execution credit:* `test_pure_cone_game_equals_phi_game_with_zero_fresh_calls_and_verified_runs`,
  `test_verifier_as_a_kind_level_player_matches_the_verifier_ledger`.
- *Effects:* the language-model executors declare a hosted call `irreproducible`; a
  counterfactual replays the recorded answer and refuses to call the provider again
  (`test_counterfactual_pins_make_zero_http_calls`,
  `test_resample_is_a_new_sample_and_a_new_call`).
- *Limits:* values other than right/wrong are plain Python functions; the log holds their name,
  not their identity. Observations and plans are stored inline in every request. A noise pool
  built from one actor call is non-separable, so default attribution refuses it and
  `semantics="pin"` must be declared
  (`test_the_recorded_pool_is_attributed_exactly_with_zero_model_calls`).

**F9 Ensembles and debate.**
- *Vote:* `build_s1s2(verifier_kind=None)` is a plain vote
  (`test_self_consistency_without_a_verifier`); `phi_game` is exact up to 20 voters. A majority
  vote has no closed form, so above 20 voters only the estimate exists.
- *Debate:* written by hand. An agent that spans several rounds is one player through
  `Target.key`; the hand-computed vector for three agents and a judge is reproduced within a
  call budget (`test_grouped_agents_and_a_judge_reproduce_the_hand_computed_vector_within_budget`).
  The stored-merge game on a debate measures only the direct effect of the last round.
- *Several verifiers:* only by re-execution
  (`test_two_verifiers_as_kind_level_players_reproduce_the_hand_lattice`). `verifier_ledger`
  handles one verifier at one merge.
- *Grouping:* `group_game`, `owen`, `banzhaf` and `interaction_index` exist for any game
  (`test_pure_estimators`); nothing wires them to runs automatically.

**F2 Refine / critique loops.**
- *Record:* by hand; an executor adds the next round when it rejects
  (`test_core_runner` :: `test_refinement_lineages_and_join_at_quiescence_have_no_orphans`).
- *Merge credit (part):* a final merge over several independent loops is attributed per loop,
  using each loop's final output. It says nothing about individual rounds.
- *Re-execution credit:* the critic as one kind-level player, including rounds that did not
  exist in the source run (`test_kind_target_ablates_every_round_including_rounds_absent_from_the_source`,
  `test_f2_the_final_merge_is_attributed_per_lineage_and_the_critic_by_reexecution`).
- *Limits:* a re-run loop simply runs as long as its executors decide. There is no declared
  rule for "truncate at the source length" versus "extend", and the scoping found that the two
  give different values. Stop decisions and round caps live in executor code, not in the log.

**F6 Gating / routing.**
- *Record:* by hand; the router is an executor that adds the branch it chose.
- *Merge credit (part):* only inside the branch that ran.
- *Re-execution credit (part):* the other branch can be forced by changing the router's params
  (`test_replace_params_flips_the_branch_and_is_logged_and_verified`). Replacing a router's
  output with a plain value, which would silently drop its branch, raises `ExpansionDropped`
  (`test_plain_replace_outputs_on_an_expanding_node_raises_expansion_dropped`); a run whose
  terminal was never created ends `no_terminal`.
- *Limits:* no branch templates, no "force this branch" call, no recorded probability of each
  branch, and no estimator for the value of a router.

**F3 Search.**
- *Record:* by hand. Addresses make a tree node findable whatever id it received
  (`test_f3_a_hand_written_search_is_recorded_replayed_and_resolved_by_address`).
- *Interventions:* when a beam slot is reused for another tree node, an id target is refused and
  an address target reports `not_created`
  (`test_f3_an_id_target_on_a_reused_beam_slot_is_refused_and_an_address_target_says_not_created`).
  Random draws can be keyed by address so that a re-created node draws the same numbers
  (`test_address_keyed_rng_survives_recreation_at_another_generation`).
- *Merge credit (part):* only a final decision written as a selector merge over recorded
  statistics, which is then an F1 merge. Backups inside the tree are not merges jepadag knows.
- *Re-execution credit:* root children as players on a toy tree
  (`test_f3_root_children_as_players_of_a_reexecution_game`). This shows the mechanism, not a
  method: what the players of a search should be is an open research question (AT-19).

**F8 Draft / verify at fine granularity.**
- *Record, interventions:* by hand; a drafter swap reaches every block as one kind-level
  intervention (`test_f8_a_draft_verify_chain_replays_and_a_drafter_swap_reaches_every_block`).
- *Limits:* no prefix-acceptance merge, no certificate that an acceptance rule preserves the
  large model's distribution, and per-node reuse makes long chains expensive to re-execute.

**F4 Optimizer seeded by S1.**
- *Record, parts (part):* one round is ready-made for INTACT: one recorded actor call, K
  keyed-noise samples, K energy calls, and `GuardedSelect` as the final guard
  (`test_one_actor_call_feeds_a_scored_pool_and_the_merge_is_never_worse_than_the_reference`,
  `test_a_128_sample_pool_records_one_direct_plan_activity`). Several rounds with a refit must
  be written by hand.
- *Merge credit:* exact at the final guard for a pool of 385 at margin 0, with
  `semantics="pin"` declared (see F1).
- *Re-execution credit (generic):* `CounterfactualGame(seeds=..., resample=...)` averages over
  a common seed list (`test_expected_value_mode_is_the_exact_mean_over_a_common_seed_list`), but
  nothing checks the layout of the random draws, and the scoping showed that credit for a seed
  through a refit depends on that layout.
- *Limits:* INTACT's Guarded A solver (rounds, elite refit, one generator shared across
  solves) is not reproduced. A refit or a weighted average is not a selector, so it has no
  stored-merge game.

**F5 Hierarchical / multi-timescale.**
- *Parts (part):* `InfoSources` lets an INTACT executor take its goal from one node (the slow
  level) and its observation from another, and records which
  (`test_info_sources_compose_the_observation_field_by_field`); two inputs that both carry an
  observation fail the node instead of the first one winning
  (`test_two_inputs_carrying_info_fail_closed_without_a_model_call`).
- *Limits:* goals must be images; latent goals cannot be passed to INTACT. There is no clock
  and no record of when a slow result arrived.

**F7 Amortization / training loops.**
- *Parts (part):* a model can be an input of a node instead of a constructor argument
  (`ModelStore`, `model_input=`; `test_model_input_scores_with_the_referenced_model`,
  `test_an_ignored_model_input_fails_the_node`). `ModelHandle` hashes weights once and detects a
  later write (`test_a_write_to_the_handle_module_is_refused_at_the_next_verify_boundary`).
- *Limits:* the store is a dictionary in the running process; weights are not in the log; a
  model reference does not say which run or parent produced it; a run cannot cite another run
  in a verified way; there is no training node and no training-time attribution.

**F10 Closed-loop control.**
- *Record:* by hand, with the environment step declared `actuating`.
- *Effects (part):* changing an early action is refused rather than re-sending commands
  (`test_f10_changing_an_early_action_refuses_to_refire_the_actuator`). With a caller-supplied
  simulator as an effect handler the counterfactual runs and the real actuator is not called
  (`test_f10_a_declared_simulator_handler_answers_every_reexecuted_step`). A node whose output
  did not change keeps its recorded step
  (`test_f10_a_node_whose_output_did_not_change_keeps_its_recorded_environment_step`).
- *Re-execution credit (part):* possible only through such a handler. jepadag does not check
  that the handler reproduces the real environment, so the result is exact for the handler's
  world, not for the robot's.
- *Limits:* the run must be driven by the runner; an outside control loop cannot feed
  observations into an open run. A step interrupted between acting and logging fires again on
  resume.

**F11 One model, two modes.**
- *Record:* the model call is one activity. The Anthropic client keeps only text blocks and
  ignores thinking blocks.
- *Credit:* only for an external verifier, as in F1. The model's internal reasoning is not a
  node and not a player.

**F12 Anytime / budget-bounded S2.**
- *Logical budgets:* a run with K candidates contains the runs with fewer.
  `PhiView.prefix` and `budget_curve` give the exact value at every budget with zero model
  calls, provided the runs were built with the same `key_width`
  (`test_prefix_of_a_k8_run_equals_a_fresh_k4_run_with_the_same_key_width`,
  `test_budget_curve_is_exact_and_calls_no_executor`).
- *Deadlines (part):* an activity bounded by wall-clock time can be declared `irreproducible`,
  so its recorded result is replayed and a re-execution is refused. The amount of work it did
  is not recorded, so it cannot be repeated to the same point.

**F13 Guardrail / selective prediction.**
- *Parts:* `ThresholdAccept` and `FirstAccept` with `fallback="abstain"`; the merge completes
  with no answer instead of failing (`test_abstaining_phi_completes_replays_and_is_reproduced_by_phi_view`).
- *Merge credit:* exact with a declared utility for correct, wrong and abstained
  (`test_abstention_game_with_a_declared_utility_is_exact`). `classify_s2_failure` labels an
  abstention (`test_pure_s2_audit`).
- *Limits:* too few valid candidates still fails the node rather than abstaining
  (`test_below_quorum_still_fails_closed_rather_than_abstaining`). The run's status does not
  say "abstained". `verifier_ledger` has no utility argument, so an abstaining logged selector
  raises there. No selector returns a set of answers. Deferral to a human can only be recorded
  and pinned.

**F14 Stateful S1 with S2-gated writes.**
- *Record, effects (part):* a store read is recorded, so the episode replays after the store
  has changed; a counterfactual that would read or write the store again is refused, and a
  caller-supplied handler can redirect the write to a scratch copy
  (`test_f14_a_store_read_is_pinned_and_a_cone_that_would_read_or_write_again_is_refused`).
- *Limits:* the log holds the value that was read, not which version of the store it came
  from or which run wrote it (`test_f14_nothing_links_the_next_episode_to_the_entry_it_read`).
  Memory entries therefore cannot be players.

---

## 4. What changed for the families, in one paragraph each

Before this round (version 0.1.0), jepadag delivered its guarantees for F1 with a small pool
and one scalar verifier, and for single-round votes in F9. Every family could be recorded and
replayed with hand-written executors, but three things went wrong, silently, as soon as a
system was more than one merge over independent candidates:

1. **Counterfactuals could answer a different question than the one asked.** An intervention
   named a node id that no longer existed after the graph was rebuilt; side effects were
   re-fired; every downstream random draw was redrawn. The run still verified.
   *Now:* targets by address, key or kind with logged application records; declared effects
   with refusal; reuse of unchanged nodes and per-node seeds.
2. **Attribution existed at one merge only, and did not say what it measured.**
   *Now:* `CounterfactualGame` for the total effect; the stored-merge game states that it is a
   direct effect and refuses dependent players unless told otherwise; values need not be
   binary; abstention has a value; closed forms reach pools of hundreds.
3. **Identity did not fit real models.** Weights were re-hashed on every call and any change
   of the numerical environment invalidated every pin.
   *Now:* `ModelHandle` hashes once and re-checks at run boundaries; an opt-in identity
   fingerprint keeps the environment out of the key and records it beside the activity.
   Nothing yet compares those recorded environments, so this third point is only half done.

---

## 5. What this round closed, by gap id

The scoping produced 92 verified gap ids. Prefixes: `G1` to `G5` come from the five family
analysts, `IN` is infrastructure, `AT` is attribution theory, `CR` is the critic, and
`VERIFY-…-X` are findings added during verification. Sections 5.1, 5.2 and 6.3 together list
each id exactly once.

Work packages: WP1 core log and graph, WP2 runner, WP3 selectors and estimators, WP4
stored-merge games, WP5 re-execution games, resume and variance, WP6 INTACT adapter.
"Before" means the fix was already in the tree at commit ba06755, before the round started.

### 5.1 Closed

"Closed" means the slice that was planned is implemented and tested. Where the original
proposal named an option that was not built, the last column says so.

| Gap ids | What was wrong | What exists now | By | Not built |
|---|---|---|---|---|
| G3-01 | Interventions were bound to node ids fixed at creation; a re-created node was silently missed | `Target`, `INTERVENTION_BOUND` events, application records, `UnappliedIntervention`, `InterventionAddressMismatch` | WP1, WP2 | A matcher on key prefixes |
| G1-01 | The verifier ledger dropped a proposal whose S2 call failed, and could report a rescue that never happened | `verifier_ledger` reads each proposal from the recorded lineage; `excluded_by_s1` and `excluded_by_s2` are separate | WP4 | — |
| AT-06, G2-01 | Stored-merge games never checked whether players depend on each other | `PhiView.separability`, `NonSeparableGame`, `UnseparableVerifier`, `semantics="pin"` as an explicit declaration | WP4 | — |
| AT-01 | No game whose coalitions are evaluated by re-execution | `CounterfactualGame` with `Absent` interventions, memoized runs, a call budget, a manifest and `verify_manifest` | WP5 | A declared rule for loops that run longer or shorter than the source |
| AT-03 | Exact attribution stopped at 20 players with no estimate above | `shapley_estimate` and `PhiGame.estimate` with labelled intervals | WP3, WP4 | Stratified sampling; tighter intervals |
| AT-02 | Values were right/wrong only | `phi_game(value=<function>)` with exact conversion to fractions; `CounterfactualGame(value=...)` | WP4, WP5 | Values across many problems |
| AT-14 | No vocabulary for how S2 failed at an energy merge | `classify_s2_failure`: `none`, `no_correct`, `mis_rank`, `margin_blocked`, `anchor_retained_wrong`, `abstained` | WP3 | — |
| G1-04 | The generic S1/S2 executors gave their callables no seed, so sampling variance was invisible | `sampling="deterministic"`, `"keyed"` or `"unseeded"` (`SAMPLING_MODES`) | WP4 | Nothing checks that the callable uses the seed |
| G1-07 | A custom selector's identity did not cover its code; no threshold selectors | Opt-in code identity for custom selector types; `ThresholdAccept`, `FirstAccept` | WP3 | A recorded override for a deliberate code change |
| G1-05, AT-08, AT-09 | Resampling one node redrew its whole cone, so a deterministic node could show a nonzero flip rate; no interval | Reuse of unchanged nodes (before); `resample_seeds`, `node_variance` with a Clopper-Pearson interval and the evidence to read it | before, WP2, WP5 | Continuous outcomes; variance decompositions |
| G1-11 | A failure two steps upstream was reported as "blocked" | Failed-input records carry the root cause | before | — |
| G1-15 | A pool of K noisy samples cost K identical actor calls | `IntactPlanNoiseExecutor`: one recorded actor call, K keyed samples | WP6 | The older per-node noise path is unchanged |
| G4-03 | The anchor of a guarded merge was found by a flag only, and a missing anchor fell back silently | `anchor_by="content"`, `on_missing_anchor="fail"` on `EnergyAnchored` and `GuardedSelect` | WP3, WP6 | They are not the defaults, so that old logs still resolve; no lineage anchors, no baseline fallback |
| IN-04, G5-08, VERIFY-2-X02 | Model weights were hashed on every call, and a cache keyed on tensor versions would have been unsound | `ModelHandle`: private frozen copy, hashed once, re-hashed at the first call of each run and every `verify_every` calls | WP6 | No check when a run completes; with `verify_every=0` a write during a run is caught only at the next run |
| G5-05 | An interrupted run could not be continued | Interrupts close the run as aborted; `resume_run` continues it in the same chain (`RUN_RESUMED`) | WP1, WP2, WP5 | Resume of counterfactual runs |
| VERIFY-1-X01 | A counterfactual stored its source's digest but nothing checked it; a closed run accepted more events | `verify_run(sources=True)`; a closed run in the current format refuses further events | WP1, WP2 | — |

### 5.2 Closed in part

A slice exists and is tested. The remainder is open and appears in section 6 under the same
id.

| Gap ids | What exists now | What remains |
|---|---|---|
| G2-02 | Kind, key and address targets bind at creation; a replacement executor that a chained counterfactual would silently drop is refused (`not_inheritable`) | Carrying a replacement executor through a chain automatically, which needs executors that can be looked up by identity |
| G2-03 | `replace_params` (logged, verified, inherited); executors with a `describe()` method are logged and checked on pinned replay and resume | Identity for executors without `describe()`; code digests; lookup by identity |
| G2-04 | `world_cost`, kept through chains of counterfactuals | Cost with units (money, tokens, tier); measured latency |
| G2-05 | `ExpansionDropped`; run status `no_terminal` | Branch templates, forced branches, logged propensities, cascade builders |
| G5-02, IN-09 | Declared effects, refusal, `allow_effects`, `effect_handlers` | An environment protocol; a probe that a declaration is true; a report when a hosted model changed |
| CR-02 | A deadline-bounded activity can be declared `irreproducible` and is then not re-executed | Recording the work done, so the activity can be repeated to the same point |
| CR-04 | A store read or write can be declared `stateful` and is then refused or served by a handler | A versioned store with read and write events |
| G3-02 | Random streams keyed by address (`ctx.rng(material, address=...)`, `rng_for_address`); per-target seeds | A noise policy for a whole cone; classifying a run's regime from its noise addresses |
| CR-03 | `PhiView.prefix`, `budget_curve`, `build_s1s2(key_width=)` | A counterfactual that grows a pool; records of budget sweeps |
| G1-02 | The separability gate; the total effect through `CounterfactualGame` | An analysis of S2 reaching the merge through proposal content |
| G1-03, AT-05 | Grouped players (`Target.key`, tuples of interventions); `group_game`, `owen`, `banzhaf`, `interaction_index` for any game | Owen values wired to two-level groupings of a run |
| G1-13 | Closed forms for `ArgminEnergy`, margin-0 anchored selection, `ThresholdAccept`, `FirstAccept` | Margin above 0, highest-order ties with first-candidate fallback, content anchors, votes |
| AT-04 | `required=` and `fixed=` players; a missing required anchor has value 0; `Absent.replace_output` baselines | Replace-with-baseline, matched-default and resample-expectation as declared removal rules |
| G1-06 | Exact custom value functions | Identity for value functions and judges; values taken from a linked, verified evaluation run |
| CR-01 | Abstaining selectors, a merge that completes without an answer, games with a declared utility | A run status "abstained"; set-valued selectors; closed forms with a null outcome; a utility in `verifier_ledger` |
| G1-10, AT-07 | Several verifiers as kind-level players of a `CounterfactualGame` | A zero-call game over stored outputs with one declared fallback per subset of verifiers |
| AT-10, G4-04 | Expected-value games over a common seed list, with a standard error and a sign-stability figure | Declared and checked layouts of random draws for search and refit; better resampling designs |
| G5-10 | `on_failure` policy, listed failing coalitions, a declared value for the empty coalition | A convention for training on an empty dataset |
| AT-11 | The exact binomial interval for a flip rate | Paired tests, corrections for multiple comparisons, sample-size planning across problems |
| VERIFY-2-X01 | Activities are written to the log before the executor sees the result | A two-phase record for actions on the world; a durability (fsync) policy |
| IN-01 | A `numerics` profile recorded beside each activity; `fingerprint_mode="identity"` for the INTACT executors | Comparing profiles between a re-executed activity and its source; identity mode elsewhere |
| IN-02 | `invariance_probe`, a bitwise comparison over variants the caller builds | Perturbing threads and instruction sets in a subprocess; flagging decisions whose margin is below the numerical noise |
| IN-03 | Model configuration is part of every INTACT activity key (before) | Typed fingerprint fields per component family |
| IN-11 | The documentation now says the chain is unkeyed | Signed or externally anchored digests |
| CR-08 | The log declares its format; an unknown format is refused; format 2 reads format 1; a stored format-1 log is folded and verified in the suite | The release string is still inside strict fingerprints, so a release bump unpins them; no converters between formats |
| G4-05 | `InfoSources`; fail-closed on an ambiguous observation | Warm-start actions and latent goals as sources |
| G5-01 | `ModelStore`, `model_input=`, fail-closed on an ignored or unknown model reference | Weights stored by reference; a runner-level check of what a node reads |
| G3-07 | `prefix_energies` (a function) | Encode-once and latent-step executors |
| G1-14 | `LLMJudgeExecutor` with a declared prompt template | Pairwise and listwise judges; a request template for the generic verifier |
| G5-11 | A clearer error when a seed batch repeats a key | Several generations of one key in a seed batch |

### 5.3 Also delivered, outside the gap list

- **A language-model adapter** (`jepadag.adapters.llm`, standard library only): chat clients
  for three wire formats, recorded proposer and judge executors, price tables. The scoping
  listed its absence as an unverified item. It was tested against scripted clients only; no
  request was sent to a provider.
- **A review pass after the six packages** fixed 15 findings, each with a regression test
  (`test_review2_fixes`). Those that change what a user can rely on:
  - `ctx.record` may be called from several threads of one executor. A context used after its
    executor returned raises `ContextClosed`.
  - `verify_manifest` checks that each coalition's run really carries that coalition's
    interventions and seed, so relabelled entries are rejected.
  - `verify_run` compares each intervention's declared content with the nodes it bound.
    Not verified: that a replacement executor or handler is the function its logged name says.
  - A chained counterfactual no longer drops a replacement executor or a per-node seed of its
    source silently; it raises unless given again or `on_unapplied="record"` is passed.
  - A budget-exceeded game returns no value at all, memoized or not.

### 5.4 Loose ends the implementers reported

These are not gap ids. They are small, known, and unowned.

- Three language-model tests failed once in a full run while several agents were editing the
  tree, and passed on rerun. The cause was not found. The later thread-safety fix may or may
  not be related.
- The stricter score and number parsers in the language-model adapter kept their version
  strings, so a run recorded before the fix is not refused up front when replayed under the new, stricter
  parser.
- An effect handler's answer is not validated the way a provider's answer is. If the attempt
  that used a handler fails between the chat record and the billing record, the retry bills at
  table price.
- `jepadag.lifecycle` calls private methods of the runner. A rename there breaks resume.
- `jepadag.adapters.llm` was not checked for the new `sampling=` argument of the generic
  executors; it has its own sampling parameters.
- Deleting a trailing `ext:` annotation from a format-1 log is not detectable without a digest
  stored elsewhere.
- The working tree is ahead of the last commit: the review fixes and this documentation are
  uncommitted.

---

## 6. What is still open

### 6.1 Engineering, in suggested order

The order follows three rules: first what makes existing results trustworthy across releases
and machines, then what several families wait for, then single-family work. Sizes are the
scoping's judgement (S days, M one to two weeks, L several weeks, XL a quarter), not
estimates from a plan.

| Step | What | Gap ids | Size | Why here | Unblocks |
|---|---|---|---|---|---|
| E1 | **Stable identity.** Take the release string out of content addresses and add converters between log formats; make executor identity mandatory with lookup by identity; give value functions and judges an identity; compare recorded numerics profiles | CR-08, G2-03, G2-02, G1-06, IN-01, IN-03 | M each | Today a release bump unpins strict fingerprints, and a chained counterfactual must be handed its replacement executors again. Both get more expensive with every stored run | Everything stored long-term; E5 |
| E2 | **A content-addressed blob store.** Store observations, plans, histories and checkpoints once and refer to them by hash | IN-05, G5-07, G2-08, G3-04 | L | The largest single blocker for scale: the scoping measured 96-fold duplication of observations, and a 320-candidate pool did not fit SQLite in the common layout. It changes what an event hash covers, so it should land with the format work of E1 | G5-01 (weights by reference), G3-07 (latent-step executors), CR-04, CR-09, IN-07 |
| E3 | **Control flow as data.** Branch templates and forced branches for routers; a loop primitive with logged stop decisions and caps; a budget input; deadline-bounded activities that record their work; small join and batch fixes | G2-05, G2-06, G2-10, CR-02, G2-07, G5-11 | M to L | F2, F6, F3, F8 and F12 all hide their control decisions in executor code today | F2, F6, F12; the research items R3 and R4 |
| E4 | **Merges that are not a selection, and the INTACT solvers.** A merge protocol for top-k, combining (elite refit, weighted average) and prefix acceptance; a multi-round CEM builder; INTACT solver executors; one batched S2 call whose entries are players; encode-once and latent-step executors | G3-03, G4-01, G4-02, G1-12, G3-07 | M to L | Needed before Guarded A can be reproduced; best validated on real checkpoints, which were not available | F4, F8, F3 |
| E5 | **Open runs, environments and state.** A run an outside loop can feed; a two-phase record for actions; an environment protocol with snapshot and restore; a versioned state store; verified links between runs; model references with parents; an experiment record over arms, problems and seeds | G5-09, VERIFY-2-X01, G5-02, G5-03, G4-07, CR-04, G5-06, G5-01, CR-06, CR-03, G4-05 | M to L each | F10, F14, F7 and F5 cannot be more than "by hand" without these. They build on the resume entry points that already exist | F10, F14, F7, F5; R5 and R6 |
| E6 | **Throughput and hardening.** Parallel execution with a deterministic commit order; a cheaper write path; sharing identical deterministic calls within a run; streaming reads of large runs; signed digests; a privacy and redaction model; run views and a larger command line; cost with units and telemetry | IN-08, IN-06, G3-05, IN-07, IN-11, CR-09, IN-10, G2-04, G3-06 | S to XL | No correctness impact on today's workloads; becomes necessary at INTACT scale (385 energy calls per solve are dispatched one after another) | Scale |
| E7 | **Small analysis additions.** A zero-call game for several verifiers; Owen values wired to runs; statistics across problems; richer generic judges; a seed channel for stochastic selectors; exogenous noise as a node; reporting when a hosted model changed; the training-on-empty convention | G1-10, G1-03, AT-05, AT-11, G1-14, G1-08, G5-04, IN-09, G5-10 | S to M | Independent of each other; do when a study needs one | — |

E1 and E2 can run in parallel. E3, E4 and E5 are independent of each other once E1 is done.
E6 can start at any time.

### 6.2 Research, in suggested order

These need a derivation, a measurement or a decision about meaning before code helps. The
order is by how little each needs: first pencil-and-paper work on what exists, last the items
that need trained models, real hardware or a large new design.

| Step | Question | Gap ids | Needs |
|---|---|---|---|
| R1 | **More closed forms.** Exact Shapley values for anchored selection with a margin above 0, highest-order ties, votes, and merges with a null outcome | G1-13, CR-01 | Derivations, each checked against enumeration as the existing ones are |
| R2 | **What "absent" should mean.** Which removal rule (drop, keep fixed, replace by a baseline, resample) is the faithful default for anchors, loops and Guarded A; how to show direct and total effect side by side; S2 reaching the merge through proposal content; one fallback per subset of verifiers | AT-04, G1-02, AT-07 | Decisions, then small code |
| R3 | **Credit through stochastic search and refit.** Under which layout of random draws a far seed gets exactly zero credit; noise policies for whole cones; how many seeds an expected-value game needs | G4-04, AT-12, G3-02, AT-10 | E3 and E4 for the builders; the scoping already has a positive result for one layout and counterexamples for two |
| R4 | **Routers and search.** The value of a router and its dependence on the "router absent" default; estimators from logged propensities; who the players of a search tree are | AT-13, AT-19 | E3; scale experiments |
| R5 | **When are two answers the same, and when is a merge exact?** Equivalence for continuous or latent plans; a contract for mixed answer spaces; certificates that an acceptance rule preserves a distribution | G1-09, AT-15, AT-18 | E4 |
| R6 | **Environments and numerics.** Which noise model licenses per-episode claims; a fidelity test for simulator forks; decisions whose margin is below numerical noise | AT-17, G5-03, IN-02 | Real simulators and hardware; E5 |
| R7 | **Interfaces into the JEPA.** Latent goals; a JEPA that takes S2 feedback | G4-06, G2-09 | Trained models |
| R8 | **The large ones.** Training-time attribution; a model's internal S2 as a player; memory entries as players | AT-16, CR-07, CR-05 | E5; each is a project of its own |

### 6.3 Not started

Nothing was built specifically for these ids in 0.2.0, though some are easier now (address-keyed
random streams, for example, are what G5-04 and AT-12 need first). Each is placed in a step above. A first slice for each is in
[`JEPADAG_BACKLOG.md`](JEPADAG_BACKLOG.md).

| Gap ids | What is missing | Step |
|---|---|---|
| IN-05, G5-07, G2-08, G3-04 | A blob store; references instead of inline values in requests and histories | E2 |
| G2-06, G2-10 | A loop primitive; a budget a router can read | E3 |
| G2-07 | Joins over all generations of a key | E3 |
| G3-03, G4-01 | Merges that combine or accept a prefix | E4 |
| G4-02, AT-12 | A CEM builder and INTACT solver executors; iterative refit as nodes with a declared layout of draws | E4, R3 |
| G1-12 | One batched S2 call whose entries are players | E4 |
| G5-09 | An open run that an outside loop can feed | E5 |
| G4-07 | A clock, recorded arrival times, latency as an intervention | E5 |
| G5-03, AT-17 | An environment contract: fork, restore, fidelity probe, noise addressing | E5, R6 |
| G5-06 | Verified links between runs | E5 |
| CR-06 | An experiment layer over arms, problems and seeds | E5 |
| IN-08 | Parallel, asynchronous and distributed execution | E6 |
| IN-06 | A cheaper write path | E6 |
| G3-05 | Sharing identical deterministic calls across nodes of one run | E6 |
| IN-07 | Reading and verifying a run without loading all of it | E6 |
| CR-09 | Privacy, redaction and tenancy | E6 |
| IN-10 | Run catalog, diff, cone, cost and timeline views | E6 |
| G3-06 | Cost known only after the call; telemetry outside the hashes | E6 |
| G1-08 | A seed channel for stochastic selection rules | E7 |
| G5-04 | Exogenous noise as a node of its own | E7 |
| AT-13 | Router semantics and estimators | R4 |
| AT-19 | Search attribution | R4 |
| G1-09, AT-15 | Answer-space contract; equivalence of continuous or latent answers | R5 |
| AT-18 | Distribution-exactness of draft-verify merges | R5 |
| G4-06 | Latent goals for hierarchical systems | R7 |
| G2-09 | A JEPA as S1 that takes S2 feedback | R7 |
| AT-16 | Training-time attribution | R8 |
| CR-07 | A model's internal S2 as a node or player | R8 |
| CR-05 | Memory entries as players | R8 |

---

## 7. What this page does not claim

- That any family beyond F1, single-round F9, logical-budget F12 and F13 is supported with
  ready-made parts. "By hand" means a toy version was written, run and tested here; it does
  not mean a real system of that family was ported.
- That an attribution is meaningful because it is exact. An exact number answers the game
  that was defined: which players, what "absent" means, which value. Sections 3.3 and 6.2 say
  where those definitions are still open.
- Anything about real models. All checks used planted values, scripted language models and
  tiny random-weight INTACT models on one CPU.
