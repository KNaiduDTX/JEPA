# Research program: exactly attributable System 2 for latent world models

**Status of this document.** This is a plan. Every hypothesis below is a prediction, labelled
**(hypothesis)**, and every design choice not yet run is labelled **(proposed)**. Numbers are
either cited, with their source, or computed here from stated formulas, labelled **(computed
here)**. No result in this document comes from an experiment this program has run, except the
substrate certification in Aim 0.

**Update for jepadag 0.2.0.** The package now implements several things this plan listed as
needed or proposed. Each aim below carries a short "Substrate status (0.2.0)" note saying what
the code now provides for that aim and what it still does not. The notes describe software
only. No hypothesis, prediction, sample size or falsifier has changed, and no experiment of
Aims 1 to 5 has been run. Deferred substrate work is listed in
[`JEPADAG_BACKLOG.md`](JEPADAG_BACKLOG.md).

## Thesis

When an amortized proposer (**System 1**: an LLM, or a learned JEPA actor such as INTACT's
Direct controller) is checked by a latent world model's energy (**System 2**: a JEPA forward
model plus a cost), the contribution of System 2 to every decision can be **measured exactly
rather than estimated**, provided the system runs on a replay-exact substrate where every
verifier call is recorded per lineage and fingerprinted and the merge is pure and anchored. In
that regime the verifier's help/hurt ledger Δ_V ∈ {−1, 0, +1}, its exact Shapley share φ_V
against a declared fallback, the proposers' Shapley values and each node's flip rate all come
out of the log at zero model calls, and verifier swaps become bit-exact counterfactuals. The
program's claim is that this measurement changes scientific conclusions: part of INTACT's
System-2 gain may be System 2 correcting a mismatch in System 1's own imagination
(OPEN_QUESTIONS Q1); anchored System 2 should help exactly where System 1 is weak *and* the
verifier out-resolves System 1's errors, and harm otherwise; and with a discriminative verifier
the self-consistency "suitability law" should shift toward more diversity, until the
verifier's fooling tail dominates.

## Why now

**JEPA world models are a new architecture in their infancy.**
- INTACT-JEPA was released in 2026: paper 2026-07-28, code 2026-08-06 (`README.md:45-46`). Its
  evaluation was corrected on 2026-09-14.
- SADL (December 2026) already changes how such models are trained.
- Evaluation practice has not settled:
  - headline numbers rest on three training seeds and unpaired tests;
  - the evaluated code is not public (OPEN_QUESTIONS Q1, Q2);
  - none of INTACT's 17 tests executes `get_action`, `rollout_one_step` or `get_cost`.

The infrastructure for exact attribution can be put in place before the field's evaluation
habits harden.

**DYNDAG named the missing verifier slot.** Its commit `09d4022` (2026-08-04; on the fork's
`claude/dag-engineering-independent-checker` branch) introduced `combined_v2` and says:

> "The floor (combined_v2 >= single) is model-agnostic; the upside (> single) still needs a
> discriminative verifier (a non-reasoning model), per the AIME finding."

A JEPA energy is a non-reasoning discriminative verifier wherever a consequence model exists.
Neither repository contains one over math states. `grep -i "jepa|world.model|energy"` over
DYNDAG returns nothing.

**INTACT shows that anchored System 2 cuts both ways.**

| Setting | Guarded A − Direct | Source |
|---|---|---|
| E1, task-specific, 1 epoch | +0.97 macro; PushT +4.12, where Direct is weakest (87.44); Cube −0.33, Reacher +0.23, TwoRoom −0.11. Unpaired Welch t ≈ 2.28, p ≈ 0.09. | `docs/RESULTS.md:32-38` |
| E5, shared encoder, 5 epochs | −0.69 macro; below Direct on every training seed (−1.00, −0.58, −0.50; paired t ≈ −4.5, df = 2, p ≈ 0.047) and on every task. | `docs/PAPER_CHECKPOINTS.md:28-30`, `results/guarded_a_official.json` |
| SADL's own table, with SADL | Guarded A − Direct: PushT +4.7 / +2.4, Reacher −1.2 / −0.3 (single-task / four-task). | SADL `README.md:239-244`, OPEN_QUESTIONS Q5 |

Anchored, budget-limited S2 helps where S1 is weak. When the verifier's world model is weaker
(the shared encoder), anchoring limits the damage but does not prevent it.

**The substrate now exists.** jepadag 0.1.0 ([`JEPADAG.md`](JEPADAG.md)) passes 477 tests and
provides:
- replay-exact execution with strict verification;
- fingerprinted, content-addressed model calls;
- the INTACT adapter (legacy and aligned imagination, recorded executors, `GuardedSelect`);
- the verifier-as-player game with declared fallbacks and stripped fields;
- per-node flip rates;
- a read-only DYNDAG audit.

The measurements below are therefore engineering-cheap. What remains expensive is model
evaluation and data access.

## Statistical design (shared by all aims)

All four kinds of numbers below reproduce under the stated formulas (checked here, z₀.₉₇₅ =
1.960, z₀.₈ = 0.842).

**Draw noise.** At the paper's flip fraction f ≈ 0.2, the per-problem variance of an arm
difference is 0.1. The 95% band on an arm difference is ±1.96·√(0.1/n):

| n | 30 | 100 | 300 | 500 |
|---|---:|---:|---:|---:|
| 95% band (points) | ±11.3 | ±6.2 | ±3.6 | ±2.8 |

**Unpaired detection** at 80% power, n ≈ (z₀.₉₇₅ + z₀.₈)²·0.1/δ²:

| δ (points) | 10 | 5 | 3 |
|---|---:|---:|---:|
| problems per arm | ≈ 78 | ≈ 314 | ≈ 872 |

**Paired McNemar** at 80% power, two-sided α = 0.05, with discordance probability p_d (Connor's
formula, n = [z₀.₉₇₅√p_d + z₀.₈√(p_d − δ²)]² / δ²):

| p_d | δ (points) | pairs |
|---:|---:|---:|
| 0.10 | 4 | ≈ 488 |
| 0.10 | 5 | ≈ 312 |
| 0.20 | 4 | ≈ 979 |

**Perfect domination** needs at least 6 discordant pairs: the exact two-sided sign test gives
p(6, 0) = 0.031 and p(5, 0) = 0.063.

**Zero-draw-noise comparisons.** Comparing two selection policies over the *same recorded*
proposals has no resampling term. Only the paired McNemar on discordant decisions applies.
This is the main statistical dividend of replay-exactness.

---

## Aim 0: Substrate and certification

**Status: done for v0.1.0 and extended in v0.2.0; real-checkpoint and real-store certification
remain.**

**Hypothesis H0.** Replay-exactness and exact attribution survive model calls if each verifier
is recorded per lineage with a determinism fingerprint, and the merge is pure.

**Done (certified by `jepadag/tests`, 1390 passed):**
- J0–J8 invariants: hash chain, strict serialization, SSA, fail-closed dispatch, content-addressed
  activities, strict replay, selector identity, validity filter, fingerprints and keyed RNG.
- The paper's planted Shapley vectors, exactly.
- The argmin closed form against brute force for all 126 vectors with K ≤ 6.
- The verifier-player games T2.5 and T2.6, clean and leaky.
- φ purity over all 31 coalitions with exploding executors.
- Counterfactuals that re-execute exactly the cone.
- INTACT I1 (determinism), I2 (pure function, A-B-A order), I3 (aligned imagination equals
  `get_cost` to ≤ 1e-5 relative; legacy is off by ≥ 1e-3 on the test model) and I8 (bit-exact
  tensor codec).

**Added in v0.2.0 (same test suite):**
- Logical node addresses, declared activity effects and numerics profiles, write-through
  activity logging, a log-format check with a stored format-1 golden log.
- Interventions targeted by address, key or kind, with logged application records that fail
  closed when a target binds nothing; counterfactuals that refuse to re-execute `stateful`,
  `actuating` or `irreproducible` activities; do(params); per-target seeds.
- Threshold and first-accept selectors with abstention, anchor policies, closed-form Shapley
  for rank-type merges at any pool size, permutation-sampling estimates with intervals,
  grouping (Owen, Banzhaf, interaction index), an S2 failure taxonomy.
- A lineage-correct verifier ledger, a separability gate on stored-φ games, removal policies
  (`required`, `fixed`), budget prefixes.
- Re-execution games with common random numbers and stored manifests, run resume, flip rates
  with Clopper-Pearson intervals.
- An LLM adapter (HTTP clients and recorded proposer/judge executors, tested against scripted
  clients only).
- INTACT adapter hardening: declared observation sources, model handles with identity computed
  once, models as dataflow, pure noise-sample nodes, prefix energies, an opt-in identity
  fingerprint.

**Remaining (proposed):**
1. **Probe real checkpoints.** Run `jepadag.determinism.probe(fn, n ≥ 2)` on released INTACT
   checkpoints on the target hardware: math SDPA, fixed batch shape, deterministic algorithms
   on. Record the regime per verifier.
2. **Audit real stores.** Run `audit-dyndag` on the authors' DYNDAG stores (needs the stores).
3. **Write the INTACT-side Guarded A tests.** I4 (planted costs; never worse than the
   reference) and I5 (RNG isolation) cover the CEM loop, which jepadag does not port.
4. **Substrate items still open after 0.2.0** (see the backlog): parallel execution, a blob
   store for large payloads, an environment fork/restore protocol, a CEM-family builder and
   solver executor, a latent-step executor, and comparison of numerics profiles across runs.

**Sample sizes.** Certification is per (checkpoint, hardware, software) fingerprint.
`probe` with n ≥ 2 executions per verifier input, over the Aim 1 evaluation inputs of one
training seed, suffices to *refute* determinism, since a single byte mismatch does. A pass is
a statement about the probed inputs and fingerprint only.

**Falsifier.** A released checkpoint's energy is not byte-reproducible under a fixed
fingerprint. Then the "deterministic-model regime" does not hold on that hardware: verifier
swaps fall back to the controlled regime, and Aim 5's "exactly 0" becomes "recorded, not
pure".

**Deliverables.** The jepadag release, and a certification report (fingerprints, probe
results, store audit).

---

## Aim 1: Certify INTACT's own S1/S2

**Question.** How much of Guarded A's gain is search value, and how much is System 2 correcting
System 1's mis-paired imagination? Is the shared-encoder harm real at the episode level?

**Hypotheses:**
- **H1a (hypothesis): aligned Direct ≥ legacy Direct**, per task, on paired episodes. The
  predictor was trained with the aligned pairing (`train.py:213-222`).
- **H1b (hypothesis): Guarded A's PushT gain over Direct shrinks** when the anchor is the
  aligned Direct plan instead of the legacy one. Part of the +4.12 would then be S2 repairing
  S1's imagination.
- **H1c (hypothesis): the shared-encoder (E5) harm persists after alignment.** The verifier's
  world model, not the pairing, limits S2 there.

**Protocol (proposed):**
- **Models:** the released E1 and E5 checkpoints. This needs Hugging Face access, which this
  environment lacks.
- **Arms:** {legacy, aligned} Direct × {Direct alone, Guarded A anchored on that Direct plan},
  four arms in all.
  - Implementation: `legacy_direct_plan` / `aligned_direct_plan`, and `GuardedSelect` over the
    recorded Guarded pool.
  - The Guarded CEM loop runs as released. A second variant with its noise keyed by
    `ctx.rng` separates search value from RNG coupling (used again in Aim 5).
- **Evaluation:** the frozen protocol; training seeds × eval seeds 0/1/42 × 100 episodes;
  H = RH = 5; math SDPA. **Per-episode outcomes are recorded**, which supplies the missing
  `episode_successes`.
- **Measures:**
  - per-task success;
  - paired McNemar, Direct vs Guarded, for each anchor, on E1 and E5;
  - the **override rate**, 1 − `selected_reference_sum` / `solved_envs_sum`, recorded today
    but published nowhere;
  - the **verifier ledger** per solve: Δ_V and φ_V over the recorded pool {reference, best
    sample, final mean} through `verifier_ledger`, exact in v_ans;
  - the per-episode outcome contrast 1[Guarded succeeds] − 1[Direct succeeds].
- **Exploratory (proposed): "S2 on demand".** Gate Guarded A on a per-environment Direct
  uncertainty signal. The aligned `terminal_sq_error` per environment now exists, and it equals
  the verifier's energy of the Direct plan.

**Sample sizes:**
- The protocol gives **900 paired episodes per task per arm** (3 × 3 × 100), 3,600 over four
  tasks.
- At δ = 4 points, McNemar needs ≈ 488 pairs at p_d = 0.10 and ≈ 979 at p_d = 0.20. A PushT
  test of H1b is therefore powered if PushT discordance is ≤ about 0.18, where ≈ 881 pairs are
  needed (computed here). **Measure p_d on the first seed before committing.**
- A macro effect of the published size (δ ≈ 1 point) needs ≈ 3,922 pairs at p_d = 0.05
  (computed here), more than the 3,600 available. **Pre-register PushT as the primary
  endpoint**; macro differences are secondary.

**Falsifiers:**
- **H1a:** aligned < legacy with paired p < 0.05 on any task.
- **H1b:** Guarded A's PushT gain over aligned Direct is ≥ its gain over legacy Direct.
- **H1c:** under E5, Guarded A ≥ aligned Direct on at least 3 of 4 tasks.

**Deliverables:**
- per-episode outcome sidecars;
- paired tests and override rates;
- the INTACT upstream package (see "Open-source plan").

**Substrate status (0.2.0).** Now available: `ModelHandle` (the identity of a released
checkpoint is hashed once per run instead of once per call); `GuardedSelect(anchor_by="content")`,
which accepts the several flagged copies of the reference that Guarded A's rounds produce;
closed-form exact Shapley for a recorded pool of Guarded A's size (385 candidates, tested on
planted energies); `IntactPlanNoiseExecutor` for the keyed-noise variant at one actor call per
pool; `classify_s2_failure` for a per-solve failure label. Still missing: the CEM loop itself
(rounds, elites, the released solver as an activity), so "the Guarded CEM loop runs as
released" still needs the harness described above; and the checkpoints.

---

## Aim 2: An embodied LLM-S1 / JEPA-S2 hybrid

**Question.** Does an LLM orchestrator choosing subgoals, executed by INTACT Direct and guarded
by a per-lineage JEPA verifier, beat Direct alone on INTACT's tasks? Who gets the credit?

**Design constraints taken from the code (all cited):**
1. **Goals are images; INTACT has no text encoder.** The LLM therefore *selects goal frames
   from a closed vocabulary* of dataset frames instead of describing subgoals. This keeps
   intents in the demonstrated support: the action quotient does not identify unsupported
   goals (`docs/METHOD.md:95-98`).
2. **Competence horizon.** Training goals are at most 7 blocks ahead (an 8-frame clip × frameskip
   5 ≈ 35 primitive steps), and evaluation uses 25. Every subgoal must lie within about 35 steps
   of the current state.
3. **Target states, not waypoints.** The waypoint coordinate loses everywhere: E1 Direct 90.92
   vs 95.61, and PushT 77.67 vs 87.44 (`docs/RESULTS.md:32-38`).
4. **History is hidden state.** `StatefulActionHistoryPolicy` has no reset. History must become
   an explicit node input; `IntactProposerExecutor` already carries it in the activity request.
5. **The world is outside the log.** Evaluating an unselected lineage needs simulator-state
   restore. PushT (pymunk) and TwoRoom (a torch point-mass env, `swm/TwoRoom-v1`) are both
   restorable through the env's `_set_state` (stable-worldmodel 0.1.0).

**Graph (proposed):**
```
GOAL{env, episode, start}
  -> ORCH (LLM; K subgoal frames from the closed vocabulary; one recorded activity)
  -> CTRL_i (INTACT Direct to subgoal i, aligned imagination; recorded)
  -> VER_i (per-lineage get_cost energy; recorded, fingerprinted)
  -> phi (EnergyAnchored, margin delta; anchor = the LLM's first choice)
```

**Arms (proposed):** Direct alone; LLM subgoal + Direct with no verifier; + `ArgminEnergy`;
+ `EnergyAnchored(δ)`; Guarded A.

**Attribution:**
- Exact Shapley over subgoal lineages at φ, and Δ_V / φ_V against the declared fallback
  "LLM first choice".
- A three-bloc game {orchestrator, controller, verifier}, with v_corr from executing each
  lineage from a restored simulator state.
- Without restore, only v_ans is exact; report which one was used.

**Hypotheses:**
- **H2a (hypothesis): argmin shows Actor CEM's signature.** Its losses concentrate where Direct
  is already strong; compare Actor CEM − Direct on Reacher (−8.44) and Cube (−2.33).
- **H2b (hypothesis): the margin removes most of that downside.**
- **H2c (hypothesis): φ_V > 0 on PushT, and φ_V ≤ 0 with the shared-encoder verifier.**

**Sample sizes:**
- Each task has 900 paired episodes under INTACT's protocol. That suffices for δ = 5 at
  p_d = 0.10 (≈ 312 pairs) and for δ = 4 (≈ 488).
- LLM orchestrator calls are recorded, so policy comparisons over the *same* recorded subgoal
  proposals carry no draw noise.
- Comparisons that resample the LLM carry the draw-noise band: ±6.2 points at n = 100
  episodes, ±2.8 at n = 500.

**Falsifiers:**
- Every φ arm is ≤ Direct alone on PushT (paired p < 0.05).
- φ_V ≤ 0 on PushT with the task-specific verifier.

**Deliverables:**
- a simulator-restore adapter;
- an `EpisodeGoal` predicate;
- the closed-vocabulary builder;
- the attribution tables.

**Substrate status (0.2.0).** Now available: `jepadag.adapters.llm` for the ORCH node (the
call is declared `irreproducible`, so counterfactuals replay it and refuse to re-fire it);
`InfoSources`, so CTRL_i and VER_i read the current observation from the environment node and
the subgoal from the orchestrator node by declaration (design constraint 4), and fail closed
when the wiring is ambiguous; `CounterfactualGame` with grouped players for the three-bloc
game; declared effects, so an environment step marked `actuating` is never re-executed by a
counterfactual, and `effect_handlers`, the hook through which a restore function can be
supplied per call. Still missing: the simulator-restore adapter itself (jepadag has no
environment protocol or fork-fidelity check, design constraint 5 stands), the `EpisodeGoal`
predicate and the closed-vocabulary builder. Without restore, only v_ans is exact, as stated
above.

---

## Aim 3: Math and agentic track

**Question.** Does a non-reasoning discriminative verifier turn vote dilution into rescues on
recorded LLM branches, and how many of DYNDAG's 41 dilutions were coin flips decided by label?

**The verifier (proposed).** An **outcome-trained latent value model**, V(z) ≈ distance to the
solved manifold. This is a JEPA-trained latent outcome reward model, used as the non-reasoning
discriminative verifier.

INTACT's goal-distance energy does not transfer, because in math the goal ("some correct
solved state") is unknown at test time. Follow INTACT's lesson: train from outcome-verified
data and **use the energy only to select**. INTACT's S1 beats its own S2 because S1 learned
from expert behaviour while S2's criterion is a proxy energy.

**3a. Tie audit of the 41 dilutions** (needs the authors' stores; zero model calls):
- Run `python -m jepadag audit-dyndag STORE --gold GOLD.json --json`, with MATH's `is_equiv` as
  the judge through the Python API.
- This gives the exact tie_break / strict_plurality / normalization_artifact split and the
  exact relabel-rescue probability per event.
- MODEL ESTIMATE to beat: ≈ 26.6 of 41 tie-decided, with a hermes boundary-fit caveat
  (OPEN_QUESTIONS Q4).

**3b. Zero-draw-noise policy swaps over recorded DYNDAG branches (proposed):**
- Take the K = 5 `sc` branches per MATH-500 problem as already recorded. These are the
  authors' DYNDAG stores, whose solver outputs keep `reasoning` and `final_answer`
  (`dyndag/tasks_gsm8k.py:97-101`), or new runs recorded with jepadag.
- Score each recorded branch once with the verifier. This is the only new model work; no
  branch is re-sampled.
- Re-merge the same recorded branches under `MajorityVote` (score-free), b0
  `EnergyTieBreakMajority`, b1 `ArgminEnergy` and b3 `EnergyAnchored(δ)`.
- Report the help/hurt ledger per difficulty level, with the identity net = Σ_runs Σ_i
  (1[m ∧ ¬bᵢ] − 1[¬m ∧ bᵢ]) / (nK) asserted exactly (`net_identity_check`).

**3c. Re-score the flagged dilutions (proposed).** Re-score the 41 dilutions, plus a matched set
of non-dilution disagreeing runs, under b0, b1 and b3. Count rescues vs new breaks.

**Hypotheses:**
- **H3a (hypothesis): ties are a large share of the 41.**
- **H3b (hypothesis): with an informative verifier, the diluted share of recoverable runs falls
  toward 0.** Under majority vote it is 34% at MATH-500 level 5 (paper text) and about 22% at
  level 4 (the explainer's reading of paper Fig. 6; the text states only the level-5 value,
  unverified here).
- **H3c (hypothesis): rescues exceed new breaks.**

**Sample sizes:**
- MATH-500 (n = 500) has a draw-noise band of ±2.8 points, against ±11.3 at n = 30 (the size
  of the paper's AIME sweeps).
- Policy swaps over recorded branches have no draw noise. A paired McNemar at p_d = 0.10 needs
  ≈ 488 problems for δ = 4 points (about all of MATH-500) and ≈ 312 for δ = 5.

**Falsifiers:**
- Verifier-φ ≤ majority-φ at levels 4–5 with paired p < 0.05.
- Breaks ≥ rescues on the 41 plus controls.
- The value model's ranking AUC on held-out problems is ≤ 0.55. That threshold is a choice
  of this plan.

**Deliverables:**
- the exact tie audit;
- the value-model verifier;
- the policy-swap ledger.

**Substrate status (0.2.0).** Now available: `ThresholdAccept` / `FirstAccept` and
`EnergyAnchored` policies that are logged, rebuilt and attributed from the log;
`LLMJudgeExecutor` for a scored judge as a recorded activity; the lineage-correct
`verifier_ledger`, which keeps a branch in the verifier-absent world when its S2 call failed;
`classify_s2_failure`. Still missing: the value-model verifier (it has to be trained), the
authors' stores for 3a, and statistics across problems (paired tests, multiple-comparison
correction), which this plan computes outside jepadag.

---

## Aim 4: The suitability law under verifier selection

**Hypothesis H4 (hypothesis).** With a discriminative verifier:
- argmin selection is invariant to how wrong answers cluster, so vote splitting disappears;
- the optimal sampling temperature T and branch count K move **up** relative to majority vote;
- they move up only until the verifier's fooling tail dominates, giving an **inverted U in K**.

The revised law would read: *self-consistency helps in proportion to useful diversity;
verifier selection helps in proportion to useful diversity that the verifier can still rank.*

**Illustration only, not evidence.** The explainer's toy model (§5.7; K = 5, branch accuracy
p = 0.4):
- as the wrong-answer spread m goes from 1 to 8, majority goes from 0.317 to 0.625 while argmin
  stays at 0.770;
- with a 10% tail of over-scored wrong answers, argmin peaks at K = 9 (0.664) and falls to
  0.581 at K = 33.

**Protocol (proposed):**
- Grid: T ∈ {0.3, …, 1.2} × K ∈ {1, 3, 5, 9, 17}.
- Per (T, problem), record K_max = 17 branches once, score each once, and evaluate smaller K as
  fixed index-prefix subsets of the recorded branches. This costs zero extra model calls, and
  the fixed prefixes avoid selection effects.
- Report majority, argmin and anchored curves, and the verifier AUC per T.

**Sample sizes.**
- About 300 problems per T give a ±3.6-point draw-noise band on cross-T differences.
- Within a T, comparisons across K and across policies share recorded branches and are paired,
  with zero draw noise.

**Falsifiers:**
- Argmin accuracy depends on clustering at fixed verifier quality.
- No interior maximum in K ≤ 17 even though the verifier AUC is measurably below 1.

**Deliverables.** Suitability curves and a stated, tested revision of the law.

**Substrate status (0.2.0).** Now available for the sweeps: closed-form exact attribution for
argmin and threshold merges at any K, `budget_curve` and `PhiView.prefix` (the exact value of
the merge over the first n recorded branches of one run, with the stated condition under which
that equals a fresh K = n run), abstaining selectors with a declared utility. Still missing: an
experiment layer that ties arms, problems and seeds into one verified record; sweeps are
separate runs.

---

## Aim 5: Variance localization in S1/S2 graphs (a Thesis B extension)

**Hypotheses:**
- **H5a (hypothesis):** proposer flip rates are about 0.3 (the paper measured 0.34 and 0.29).
- **H5b (hypothesis):** a measured-deterministic verifier and the pure φ have flip rate
  **exactly 0**.
- **H5c (hypothesis):** a keyed Guarded A node flips at most 2 × its override rate.
- **H5d (hypothesis):** under argmin, variance is rank-structured: the selected branch and the
  runner-up carry it. Under majority it is multiplicity-structured: plurality nodes carry 2–4×,
  in fact 1.9× and 4.6×.

**Protocol (proposed).**
- `node_flip_rate(runner, run_id, node, S, localize=True)` per node, on Aim 2 and Aim 3 graphs.
- Verifiers are probed under a fixed fingerprint. Guarded A's noise is keyed through `ctx.rng`
  instead of a persistent generator.

**Sample sizes:**
- The paper's S = 8 gives a standard error up to 0.18 per rate, √(0.25/8) at a rate of 0.5
  (computed here). S = 32 brings it to ≈ 0.088, √(0.25/32) (computed here). Use S = 32 for proposers.
- A claimed exact zero is falsified by a single flip.

**Falsifier.** A non-zero verifier flip rate under a fixed fingerprint. The verifier must then
be treated as a recorded stochastic activity, not as pure.

**Deliverables.** Per-node variance profiles with certified regimes.

**Substrate status (0.2.0).** Now available: `node_variance`, which returns the flip rate with
a Clopper-Pearson interval, the count of resamples in which the node's own output changed and
the nodes that executed fresh; `resample_seeds` for reseeding one node while its descendants
keep their source draws; keyed sampling modes on the generic executors; address-keyed noise
(`IntactPlanNoiseExecutor`) for the keyed Guarded-A-style pool of H5c. Still missing: the
keyed CEM loop, and any variance decomposition beyond flip rates (none is computed).

---

## Milestones (in dependency order)

| Milestone | Content | Depends on |
|---|---|---|
| **M1** | Substrate certified: jepadag 0.1.0 and 0.2.0 and their tests (done); real-checkpoint determinism probe; audit of the authors' DYNDAG stores (Aim 0). | — |
| **M2** | INTACT on real checkpoints: aligned imagination run on the released E1/E5 checkpoints; per-episode outcome capture; INTACT-side I4/I5 tests. | M1 |
| **M3** | Aim 1 results: paired McNemar, override rates, verifier ledgers; H1a–c decided. | M2 |
| **M4** | Aim 3: tie audit (3a), policy swaps (3b), dilution re-scoring (3c), the value-model verifier. Can run in parallel with M2–M3. | M1 |
| **M5** | Aim 2: the embodied hybrid. Needs a certified controller (M2) and evidence on when the verifier helps (M3). | M2, M3 |
| **M6** | Aims 4 and 5 sweeps; write-up; upstream pull requests to INTACT and DYNDAG. | M3, M4, M5 |

## Risks and kill criteria

| Risk | Early signal | Kill or pivot |
|---|---|---|
| Released INTACT energies are not bit-reproducible on the target GPU, even under a fixed fingerprint. | `probe` returns `stochastic`. | Drop every "deterministic-model regime" claim. Verifiers become recorded activities (controlled regime), and verifier swaps are re-executions, not exact counterfactuals. |
| Aligned imagination is a no-op on trained checkpoints. | Plan L2 near 0 and a null paired success difference at small p_d. | Close Q1 as cosmetic; drop H1b; Aim 1 reduces to the E5 harm question. |
| No access to checkpoints, the authors' DYNDAG stores, or per-episode data. | — | Aims 1 and 3a are blocked. Proceed with 3b/3c on newly recorded runs, and Aim 4. |
| The value-model verifier cannot rank. | Held-out AUC ≤ 0.55. | Stop 3b/3c with a negative result; Aim 4 falls back to the toy model. |
| LLM subgoals drift off-support. | φ_V < 0 on every task; hybrid < Direct. | Aim 2 is killed. Report the harm with its attribution: who broke what. |
| Underpowered comparisons. | Measured PushT p_d > 0.18. | Add eval seeds before any claim, or pool tasks with a pre-registered rule. |
| Goodhart on the energy. | High override rate together with falling success. | Calibrate δ (or map energy to P(success) with isotonic regression); always report the override rate. |
| **Program-level kill.** | Across Aims 1–3, the exact ledgers (Δ_V, φ_V, flip rates) never change a conclusion that naive per-arm accuracy differences would have reached, and never expose a confound. | The "exactly attributable" framing is not worth its cost. Publish the substrate and the negative result, and stop. |

## Open-source plan

**Licence and structure:**
- jepadag is MIT-licensed ([`jepadag/LICENSE`](../jepadag/LICENSE)).
- The core stays standard-library only; adapters stay optional and explicit:
  - `adapters.intact` (torch, lazy);
  - `adapters.dyndag` (read-only, never imports DYNDAG);
  - `adapters.llm` (HTTP clients over the standard library; added in 0.2.0);
  - a future adapter for simulator restore.
- The log format (`LOG_FORMAT = "jepadag.log/2"`; format 1 logs still fold and verify) and the
  selector semantics (`selectors.VERSION`) are versioned. The fold refuses a declared format it
  does not know. A change of selector semantics bumps the version, so old logs refuse to
  resolve to new code.

**Benchmark protocol (proposed).** A reported result is a jepadag log that passes `verify_run`,
together with:
- the activity fingerprints: checkpoint sha256, `model_config_digest`, device, dtype, SDPA
  backend, batch shape, and the evaluator's sha256 added through `fingerprint(**extra)`;
- per-episode or per-problem outcomes;
- the φ basis and validity report of every merge;
- the declared fallback and stripped fields of every verifier ledger.

**To upstream to INTACT,** as pull requests; nothing in INTACT is edited here:
- an opt-in aligned imagination (a `pairing` option on `get_action`);
- per-environment diagnostics returned instead of stored on the model;
- tests I1–I8, and pytest wired into CI next to `tools/check_release.py`;
- Guarded A noise keyed per (episode, solve) instead of a persistent generator;
- per-episode success sidecars;
- rejection of action histories narrower than the block width (`jepa.py:160-161` tiles them
  silently).

**To upstream to DYNDAG:**
- hash-chained events;
- strict serialization with no `str()` fallback;
- output and activity hashes in `verify_replay`, and fail-closed verification inside
  `Scheduler.run`;
- content-addressed activity keys, replays billed at 0, and logged pin manifests;
- natural sort or zero-padded lineage keys;
- logged selector identity, including `norm` and `margin`;
- a validity filter with logged reasons;
- `decided_by_tie` in every φ basis;
- a score-free fallback for verifier-absent coalitions.
