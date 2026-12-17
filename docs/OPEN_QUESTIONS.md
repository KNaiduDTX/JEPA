# Five open questions, resolved as far as the public record allows

The INTACT × DYNDAG analysis ended with open questions that could not be settled from the
repositories alone. This page answers the five main ones. For each question it gives:
1. the **verdict**;
2. the **evidence**, with commit hashes, file:line references and numbers;
3. **what jepadag adds** ([`JEPADAG.md`](JEPADAG.md));
4. the **residual uncertainty**, and the **single experiment** that would close it.

**Sources:**
- Upstream INTACT: `https://github.com/zju3dv/intact-jepa`, local clone
  `/home/user/zju3dv/intact-jepa`, 5 commits:
  - `235b6a3`, 2026-08-06: release;
  - `b4fd028`, 2026-09-13: refresh;
  - `653ee22`, 2026-09-14: "release: correct evaluation and publish updated models";
  - `d6e40c0`, 2026-10-10;
  - `f090746`, 2026-12-01: SADL pointer.
- SADL: `/home/user/zju3dv/sadl`, HEAD `dc19e23` (2026-12-16).
- DYNDAG: `/home/user/plutus-cce/dagengineering`, HEAD `12a3f04`, and the fork
  `/home/user/knaidudtx/dagengineering`.

Evidence marked **MECHANISM** comes from random, untrained tiny models built from INTACT's real
modules. It shows *how* the semantics differ, not how much they matter on trained
checkpoints. Evidence marked **MODEL ESTIMATE** comes from an explicit generative model, not
from the paper's runs.

| # | Question | Verdict |
|---|---|---|
| Q1 | Does the evaluated INTACT code contain the Direct-imagination mis-pairing? | **E5: yes** (the hash-matched file contains it). **E1: the evaluated file is unpublished; every public version has it; most likely yes.** It is a long-standing convention, not a regression. |
| Q2 | Did the unreleased E5 adapter install the causal-history wrapper? | **Almost certainly yes, indirectly.** The published E5 numbers moved under identical weights and model code, so the adapter changed. The public reproduction path is pre-fix. |
| Q3 | Where does the validity filter ("3 of 5 valid", math2) live? | **In no public code.** It must have lived in the unreleased attribution drivers. jepadag implements it explicitly (J7). |
| Q4 | How many of the 41 dilutions are ties? | **Not determinable from public material.** Both dilutions the paper shows are ties. MODEL ESTIMATE: ≈ 26.6 of 41 (18.5 of 30 on MATH), but 15.0 of the 26.6 come from a boundary fit. The exact count needs one audit of the authors' logs. |
| Q5 | What recipe gives SADL's 28.2% at one epoch, against INTACT's 95.61%? | **Not the same recipe.** 28.2% is SADL's joint four-task, shared-core INTACT cell with SIGReg alone. 95.61% is INTACT's task-specific E1 with its own architecture. |

**Status after jepadag 0.2.0.** No verdict above has changed, and none of the five closing
experiments has been run: each still needs the released checkpoints, the authors' stores or
training runs that are not available here. What changed is the tooling. The table says, per
question, what 0.2.0 adds toward the closing experiment and what remains open.

| # | Added in 0.2.0 toward the closing experiment | Still open |
|---|---|---|
| Q1 | `ModelHandle` (checkpoint identity hashed once per run, not per call); `IntactPlanNoiseExecutor` and `GuardedSelect(anchor_by="content")` for recording a Guarded-A-style pool around either anchor; `prefix_energies`; closed-form attribution for 385-candidate pools. | The experiment itself (checkpoints unreachable). Residuals 1 to 3 unchanged. The CEM loop is not ported. |
| Q2 | `InfoSources` records which input supplied the action history and fails closed when two inputs carry an observation. | Unchanged. The evaluation adapter's hash is still not captured automatically. |
| Q3 | `verifier_ledger` separates `excluded_by_s1` from `excluded_by_s2` and keeps a proposal whose verifier failed in the verifier-absent world. | Unchanged. The authors' predicate is unknown until their store is read. |
| Q4 | Nothing. | Unchanged. Needs the authors' logs. |
| Q5 | A node can emit a `model_ref` that downstream executors must use (`model_input`) or fail on (`model_input_ignored`), which is the wiring a recorded 2 × 2 would need. | Unchanged. Nothing was trained; jepadag has no training-run node type. |

---

<a id="q1"></a>
## Q1. Does the evaluated INTACT code contain the Direct-imagination pairing (`rollout_one_step`)?

### Verdict

- **E5: yes.** The file whose hash matches the frozen `evaluated_shared_model_sha256` runs the
  mis-paired imagination in its Direct path, unless the unreleased adapter set an environment
  variable that no public script sets.
- **E1: the evaluated model file is not public.** Every public version of the code, before and
  after the evaluation fix, and SADL's December 2026 copy, contains the byte-identical
  `rollout_one_step`, so the answer is most likely yes.
- **Not a regression.** It is a persistent convention, and it contradicts the training
  pairing.

### Evidence

**The evaluated code is not public.**
- `results/guarded_a_official.json` → `provenance` freezes these evaluated hashes:

  | Artifact | Frozen sha256 (prefix) |
  |---|---|
  | E1 model | `6e4aa18…` |
  | Guarded solver | `49d34be…` |
  | History policy | `f2f00ca…` |
  | E1 eval adapter | `2b33dcfc…` |
  | E5 eval adapter | `28f44839…` |

- The sha256 of every `.py`/`.sh`/`.yaml`/`.json` file in every commit of upstream intact-jepa
  and of SADL (7 commits) matches **none** of them.

**The pairing is the same in every public version.**
- `rollout_one_step` is byte-identical in `jepa.py` at `235b6a3`, `b4fd028` and `653ee22`. The
  last equals this repository's root `jepa.py` (sha256 `8c2c04f…`), where it is at
  `jepa.py:166-183`.
- SADL has the same function at `src/model/jepa.py:254-271` (Dec 2026).

**The E5 evaluated file uses it in Direct.**
- `paper_runtime/jepa.py` (sha256 `e793e10…`) equals the frozen `evaluated_shared_model_sha256`
  and is identical in all 5 upstream commits.
- It has the same `rollout_one_step` (lines 321-336). Its docstring claims the semantics "used
  by LeWM rollout".
- Its Direct path (`get_action`, ~line 873) calls it unless the env var
  `INVERSE_QUERY_BYPASS_PREDICTOR` is truthy (default `"0"`, lines 731-732).
- The public E5 script `scripts/eval_paper_matrix.sh` never sets the variable, and
  `paper_runtime/config/eval/*.yaml` use horizon 5 = receding horizon 5. So all five planned
  blocks are executed open-loop. The predictor contexts of calls 1–4 are mis-paired, and the
  actions of plan steps 2–4 are chosen from latents imagined with those contexts.

**Training and the verifier pair differently.**
- Training pairs `emb[i]` with `action[i]`, the action taken *from* frame i (`train.py:213-224`;
  the actor target is `batch["action"][:, :-1]`, and the previous action is the boundary-aware
  `previous_action`).
- `JEPA.rollout`, the verifier and CEM path (`jepa.py:278-315`), also pairs outgoing actions.
- `rollout_one_step` overwrites only the last action slot. Earlier context latents keep their
  *incoming* action, and a₁ drops out of the context from step 2 on.
- So the docstring's "matches LeWM rollout" is false for every step ≥ 1.

**The effect on real checkpoints cannot be measured here.** Hugging Face is not reachable from
this environment. The mechanism is measured on tiny real-module models.

**MECHANISM: the predictor contexts** (`jepadag.adapters.intact.context_pairing`, one observed
frame, history_size 3):

| Call | legacy (`get_action`) | aligned (training / `rollout`) |
|---|---|---|
| step 0 | (z_t, a0) | (z_t, a0) |
| step 1 | (z_t, h-1) (zhat1, a1) | (z_t, a0) (zhat1, a1) |
| step 2 | (z_t, h-1) (zhat1, a0) (zhat2, a2) | (z_t, a0) (zhat1, a1) (zhat2, a2) |

**MECHANISM: measured gap on 20 random untrained tiny INTACT models.** These use the real
`ARPredictor`/`Embedder`/`IntentActionActor`/`JEPA`, perturbed AdaLN, history_size 3, and 2
layers × 2 heads; CPU, math SDPA, deterministic. Command:
`python -m jepadag.experiments.pairing_gap --models 20 --horizons 1-5 --batch 4 --seed 0` (re-run
for this page; the output is byte-identical to the INTACT agent's saved run).

```
Direct imagination pairing gap: legacy (get_action) vs aligned (training/rollout)
models=20 (seeds 0..19), envs/model=4, horizons=[1, 2, 3, 4, 5], modulation_scale=1.0, torch 2.15.0+cu132, CPU, math SDPA
Random UNTRAINED tiny INTACT models (real modules, perturbed AdaLN, history_size 3, 2 layers x 2 heads): magnitudes characterise the semantics, not trained checkpoints.

Predictor contexts, one observed frame, history_size 3 (latent, paired action):
  legacy   step 0: (z_t,a0)
  legacy   step 1: (z_t,h-1) (zhat1,a1)
  legacy   step 2: (z_t,h-1) (zhat1,a0) (zhat2,a2)
  aligned  step 0: (z_t,a0)
  aligned  step 1: (z_t,a0) (zhat1,a1)
  aligned  step 2: (z_t,a0) (zhat1,a1) (zhat2,a2)

 H    n |      legacy rel gap |  aligned |   legacy latent gap |  aligned |    plan L2 (legacy-aligned) |  plans | aligned<
        |    median       max |      max |    median       min |      max |   median      max   rel med | differ | legacy E
---------------------------------------------------------------------------------------------------------------------------
 1   80 |  1.08e-07  4.76e-07 |  4.8e-07 |  2.58e-07  1.29e-07 |  5.5e-07 | 0.00e+00 0.00e+00  0.00e+00 |     0% |       0%
 2   80 |  8.30e-03  1.05e-01 |  5.2e-07 |  4.63e-02  9.27e-03 |  6.1e-07 | 0.00e+00 0.00e+00  0.00e+00 |     0% |       0%
 3   80 |  7.52e-03  7.50e-02 |  5.2e-07 |  4.08e-02  6.31e-03 |  3.8e-07 | 2.33e-02 1.46e-01  2.18e-02 |   100% |      51%
 4   80 |  4.84e-03  2.57e-02 |  3.8e-07 |  1.72e-02  4.05e-03 |  4.4e-07 | 3.50e-02 1.60e-01  2.81e-02 |   100% |      46%
 5   80 |  3.82e-03  2.62e-02 |  5.2e-07 |  1.37e-02  2.34e-03 |  5.6e-07 | 3.85e-02 1.63e-01  2.97e-02 |   100% |      51%

rel gap = |imagined terminal error^2 - get_cost(plan)| / get_cost(plan); latent gap = ||imagined zhat_H - rollout zhat_H|| / ||rollout zhat_H||;
plan L2 over all steps and action dims (rel = / ||aligned plan||); aligned<legacy E = share of envs where the aligned plan has the lower get_cost.
```

**How to read the table:**
- At H = 1 the two semantics are identical, and both agree with `get_cost` to float32 rounding.
- From H = 2 the legacy imagination's terminal error² departs from the verifier's energy (median
  relative gap 3.8e-3 to 8.3e-3). The aligned one stays at rounding level (≤ 5.2e-7).
- At H = 2 the plans are still identical, because the step-1 action is chosen before the
  mis-paired context matters.
- From H = 3 every plan differs (median relative L2 2.2–3.0%).
- The last column is about 50% at H ≥ 3: on random models, aligning the imagination does not
  systematically lower the verifier energy of the chosen plan. That is expected when neither
  the predictor nor the actor was trained.
- On a trained model, the predictor was trained with the aligned pairing, so aligned imagined
  latents should lie closer to the real latents the actor was trained on (hypothesis,
  untested).
- The 0% at H = 1 and 2 is because the plans are identical, so their energies tie.

Test I3 (`jepadag/tests/test_intact_direct.py`) pins the single-model case: model seed 3,
observation seed 103, horizon 5. Aligned agrees with `get_cost` to ≤ 1e-5 relative (observed
≤ 3.2e-7); legacy is off by ≥ 1e-3 (observed ≈ 1e-2).

### What jepadag adds

- `context_pairing(pairing, horizon=, history_size=, observed=, history=)` writes out both
  semantics symbolically, for any configuration.
- `legacy_direct_plan` is `torch.equal` to `get_action` (tested), without the
  `last_direct_diagnostics` side effect. `aligned_direct_plan` makes the same actor calls with
  training's pairing. Both return per-environment diagnostics.
- `IntactProposerExecutor(pairing=...)` puts the semantics in the recorded activity request, so a
  run's log states which imagination produced every plan.
- The I3 tests and `experiments.pairing_gap`.
- *0.2.0:* `prefix_energies` gives the verifier energy after every plan prefix from one
  rollout (bitwise equal to separate scorings on the tiny CPU test models; not measured
  elsewhere). `ModelHandle` removes the per-call weight hash, which matters for the 900-episode
  runs below. Neither changes the evidence above.

### Residual uncertainty

1. Whether the unpublished E1 model file (`6e4aa18…`) has the same pairing.
2. Whether the unreleased E5 adapter set `INVERSE_QUERY_BYPASS_PREDICTOR`.
3. The effect size on trained checkpoints, and therefore how much of Guarded A's E1 PushT gain
   (+4.12 points) is S2 correcting S1's imagination rather than adding search value. This is
   the question that matters most for reading Guarded A as System 2.

### The experiment that closes it

On the released E1 and E5 checkpoints, run Direct twice under the frozen protocol, once with
the legacy and once with the aligned imagination, recording per-episode outcomes:
- training seeds × eval seeds 0/1/42 × 100 episodes, H = RH = 5, math SDPA;
- that is 900 paired episodes per task and arm.

How to read it:
- If the legacy run reproduces the published per-seed success values and the aligned run does
  not, the evaluated semantics is identified. For E5 these are the per-training-seed Direct
  rows in `docs/PAPER_CHECKPOINTS.md:28-30` (91.67 / 91.33 / 90.67 macro). For E1, whose
  per-seed Direct rows are not committed, compare against the published per-task means.
- The paired per-episode McNemar difference is the effect size.
- Running Guarded A on both anchors in the same pass answers residual 3 (Aim 1 of
  [`RESEARCH_PROGRAM.md`](RESEARCH_PROGRAM.md)).

---

## Q2. Did the unreleased E5 adapter install the causal-history wrapper?

### Verdict

**Almost certainly yes, by elimination.** The E5 checkpoints, the E5 model file and the public
E5 evaluator are identical across the 2026-09-14 fix, yet the published E5 numbers changed and
the manifest's protocol fields started declaring the corrected history boundary. So the
published E5 numbers were produced under a corrected history protocol by the unreleased
adapter `28f44839…`.

The public reproduction path is the pre-fix adapter. It should reproduce about 89.39, not
91.22. That is a testable prediction.

### Evidence

**Nothing public changed across the fix.**
- **Same weights.** All 94 sha256 values in the `653ee22` `PAPER_E5_MATRIX_MANIFEST.json` also
  appear in `b4fd028`'s.
- **Same model code.** `paper_runtime/jepa.py` is identical (`e793e10…`) in all commits.
- **Same public evaluator.** `paper_runtime/eval.py` is identical (`1d88686c…`) in all 5
  commits. It never received the fix and installs no history wrapper: it installs a bare
  `WorldModelPolicy` (`paper_runtime/eval.py:124-141`).

**The published numbers moved anyway.** The E5 `goal_intact` Direct results:

| Commit | Macro | PushT | Cube | Reacher | TwoRoom |
|---|---:|---:|---:|---:|---:|
| `b4fd028` | 89.39 | 80.22 | 99.56 | 95.67 | 82.11 |
| `653ee22` | 91.22 | 86.11 | 100.00 | 97.22 | 81.56 |

**The manifest's protocol fields changed.** At `653ee22` the protocol gained:
- `result_revision: 2026-09-14`;
- `evaluation_protocol: official_expert_continuation_v1`;
- `history_boundary: "strictly pre-start actions only; append each policy-executed action exactly once"`.

**Same weights + same model file + same public evaluator + different numbers ⇒ the evaluation
adapter changed.**

**The public path would insert the target action.** The stable-worldmodel `world.py`
`_extract_init_goal` sets `init_state["action"] = row[t]`, the expert's *target* action.
- The root `history_policy.py:69-70` ignores it on the first call. This is the fixed protocol,
  pinned by `tests/test_eval_action_history.py`.
- `paper_runtime/jepa.py:393-422` zero-fills NaN and tiles whatever `info["action"]` holds 5×.
- So the public E5 path would hand the actor the target action, tiled, as its "previous action"
  on the first solve. That is the insertion the fix removed.

**Caveat: the evaluator also changed.** The August manifest's `evaluator_fingerprint_sha256`
(`1e475a06…`) differs from the frozen `official_evaluator_sha256` (`39318b81…` =
stable-worldmodel 0.1.0 `world.py`). So the +1.83 macro change cannot be credited to the history
fix alone.

### What jepadag adds

- `IntactProposerExecutor` puts the full observation, **including the `action` history tensor**,
  into the content-addressed activity request. A jepadag log therefore records exactly which
  history every plan saw, and two protocols that feed different histories cannot share a cached
  result.
- The fingerprint pins the checkpoint (`checkpoint_fingerprint`), the model configuration and
  the source of the model's defining modules (`model_config_digest`), the SDPA backend, device,
  dtype and batch shape.
- **Limit:** the hash of an *evaluation adapter* is not captured automatically.
  `model_config_digest` covers the model's own modules, not the harness. A harness should add it
  via `fingerprint(**extra)` / `intact_fingerprint(..., **extra)` for its own activities.
- *0.2.0:* with `sources=InfoSources(...)` the executor's output names the input node that
  supplied each of `pixels`, `goal` and `action`, and a node with two inputs carrying an
  observation fails instead of silently using the first. The limit above still holds.

### Residual uncertainty

- The adapter `28f44839…` itself is unseen, so "installed the wrapper" is inferred, not read.
- The evaluator-version change confounds the size of the history effect.

### The experiment that closes it

A 2 × 2 on the released E5 checkpoints:
- **history handling:** bare `WorldModelPolicy` as in `paper_runtime/eval.py`, vs the root
  `history_policy.py` wrapper;
- **evaluator version:** the `1e475a06…` evaluator vs stable-worldmodel 0.1.0 (`39318b81…`);
- training seeds 0/42/3072 × eval seeds 0/1/42 × 100 episodes, per-episode outcomes recorded.

Predictions:
- The (bare, old-evaluator) cell should reproduce about 89.39.
- The (wrapper, 0.1.0) cell should reproduce 91.22.
- The two main effects split the +1.83.

---

## Q3. Where does the validity filter ("3 of 5 valid", math2) live?

### Verdict

**In no public code.**
- It is absent from canonical DAGEngineering HEAD `12a3f04` and from all 13 remote branches of
  the fork (including `gsm8k-eval`, `phase2`, `readme`, `refactor-roles`, `pr1`, `pr11`).
- GitHub code search for `attribution_spine`, `node_variance`, `attr_sweep`, `apex_sweep` and
  `valid_contributors` returns only unrelated repositories (reported in the evidence gathered
  for this page; not re-run here, as this environment has no network access).

The public substrate can express a partial quorum, but the shipped self-consistency φ cannot
use it. The filter that let math2 merge 3 of 5 branches therefore lived in the unreleased
attribution drivers.

### Evidence

- **Partial quorum exists in the substrate.** `ready_joins` materializes a join once
  `len(contributors) >= quorum` (`dyndag/graph.py:184-197`).
- **The shipped `sc` φ cannot use it.**
  - It is statically wired to all K solvers with `params={}` (`dyndag/tasks_gsm8k.py:280-291`).
  - A node runs only when *every* producer is `COMPLETED` (`dyndag/graph.py:160-169`).
  - So one failed or timed-out solver blocks the φ, and the run ends `NO_PROGRESS`. The "3 of 5
    valid" case of paper Fig. 1 cannot occur on public code.

### What jepadag adds

The filter is explicit, logged and attributable (J7):
- **Reaching the filter.** Declaring the φ with `allow_failed_inputs=True` makes failed,
  timed-out, removed and blocked contributors reach the filter as failed-input records with
  their root-cause reason, instead of blocking the merge.
- **The filter itself.** `ValidityFilter(required_fields, finite_fields, timeout_field)` is pure
  data, logged in the φ's params and output.
- **The quorum.** `PhiExecutor(min_valid=...)` enforces it fail-closed.
- **Attribution.** `phi_game` / `verifier_ledger` report `n_valid`, `n_excluded` and the
  per-contributor `excluded` reasons, so the selection effect is part of every attribution
  report.
- **Tested.** The selftest and `test_hybrid_phi.py` reproduce paper Fig. 1 exactly: math2
  `[A, G, X]` with two timed-out branches merges to `A`, with Shapley [−1/2, 1/2, 0] and
  `n_valid = 3`, `n_excluded = 2`, reasons `timed_out`.
- *0.2.0:* in an S1/S2 graph the ledger distinguishes a branch excluded because its proposer
  failed (`excluded_by_s1`) from one excluded because its verifier failed (`excluded_by_s2`);
  the second kind stays in the verifier-absent world. This does not bear on what the authors'
  predicate was.

### Residual uncertainty

- The authors' exact predicate is unknown: timeouts only, or also parse failures and empty
  answers. So is the set of runs it conditioned out.
- If the branch that would have found gold timed out, attribution over the valid contributors
  is silent about it. That is a selection effect any filter has.

### The experiment that closes it

Read the math2 run from the authors' DYNDAG store with `jepadag.adapters.dyndag.read_runs`. This
is read-only and imports no DYNDAG code. Three things settle it:
- The φ node's `node_created.input_ids` and its logged `phi.candidates` show whether the
  exclusion happened in the **wiring** (3 in-edges: a quorum join) or **inside the merge** (5
  in-edges, 3 candidates).
- The excluded solvers' `node_failed` records give the predicate's reasons.
- Running `audit-dyndag` over the whole store then lists every run whose terminal φ saw fewer
  than K candidates.

---

<a id="q4"></a>
## Q4. How many of the 41 dilutions are ties?

### Verdict

**Not determinable from public material.** The paper gives per-sweep dilution counts only, and
both dilutions it shows in detail are ties:
- the APEX math2 three-way 1–1–1 tie among 3 valid branches (paper §5.1, Fig. 1);
- the qwen2.5 MATH-500 math2 2–2 tie `[5,5,13,13,7]` (paper §5.5, Fig. 8).

Under an explicit generative model (**MODEL ESTIMATE**):
- about **26.6 of the 41** are tie-decided (**18.5 of 30** on MATH-500);
- but 15.0 of the 26.6 come from hermes-4-70b, whose observed dilution rate lies outside the
  model's feasible range (a boundary fit with a tie share of 1.000);
- for the other three models the expected tie-decided count is 11.56 of their 26 events (≈ 44%),
  computed here from section [5] below.

The exact count needs one run of `python -m jepadag audit-dyndag` over the authors' stores.

### Evidence

**Per-sweep counts (paper Table 2):**

| Model / benchmark | Dilutions |
|---|---:|
| deepseek / AIME | 0/30 |
| deepseek / MATH | 1/80 |
| qwen3 / MATH | 7/80 |
| hermes / MATH | 9/79 |
| qwen2.5 / MATH | 13/80 |
| qwen3 / AIME | 3/30 |
| deepseek / APEX | 1/12 |
| qwen2.5 / AIME | 1/30 |
| hermes / AIME | 6/30 |
| **Total** | **41** |

**The exact rule** for K = 5 majority vote with the lowest-order tie-break:
- A dilution is **tie-decided** iff gold's vote count equals the largest wrong count. The
  patterns are 2*–2–1 (gold in a pair), 1*–1–1–1–1 (gold present), and 1*–1–1 among 3 valid.
- Otherwise it is a **strict wrong plurality**: 4–1, 3–2, 3–1–1, 2–1–1–1 with gold single, or
  2–2–1 with gold single.

**Exact exchangeable-label probabilities.** These come from enumerating every distinct ordering
in `jepadag.audit`; they are not a model.
- A 2–2 tie breaks to the wrong answer with probability 1/2.
- A five-way all-distinct tie with gold present breaks to wrong with probability 4/5.
- In general, a tie between gold and t equally large wrong groups breaks to wrong with
  probability t/(t+1).

### MODEL ESTIMATE: `python3 -m jepadag.experiments.tie_share_model`

**The generative model** (module docstring):
- K = 5 branches per problem;
- per-problem branch accuracy p ~ Beta(μκ, (1−μ)κ);
- wrong answers from a Chinese-restaurant process with concentration α;
- majority vote with the lowest-order tie-break, over exchangeable positions.

**Calibration, per model, from the paper's numbers:**
- μ is fitted so the model reproduces the MATH-500 merge accuracy (deepseek 96%, qwen3 88%,
  qwen2.5 59%, hermes 65%).
- α is fitted so the model reproduces the Table 3 mean distinct answers (1.13, 2.12, 2.95,
  3.69; Table 3 pools MATH-500 and AIME).
- κ is fitted so the model reproduces the observed MATH dilution rate.

**Why the per-model Beta spread:** a homogeneous p cannot fit deepseek (its minimum feasible
mean distinct is 1.62 > 1.13), and no single κ fits all four models.

Output (re-run for this page; the numbers are identical to the INTACT agent's run; the band
format and the boundary-fit flags in [4]–[6] come from a later fix):

```
MODEL ESTIMATE -- tie-decided vs strict majority-vote dilutions (K = 5 branches)
Everything below except section [1] is a MODEL ESTIMATE under the generative model in
the module docstring (beta-distributed branch accuracy, CRP wrong answers, majority
vote with lowest-order tie-break); it is not a measurement of the paper's runs.

[1] Exact exchangeable-label break-to-wrong probability per tie pattern (no model;
    enumeration of every distinct ordering via jepadag.audit, = t/(t+1))
    pattern      branches  tied wrong t  orderings  P(break to wrong)
    1*-1                2             1          2         1/2 = 0.5000
    1*-1-1              3             2          6         2/3 = 0.6667
    2*-2                4             1          6         1/2 = 0.5000
    1*-1-1-1            4             3         24         3/4 = 0.7500
    2*-2-1              5             1         30         1/2 = 0.5000
    1*-1-1-1-1          5             4        120         4/5 = 0.8000
    Strict patterns (a wrong group strictly larger than gold's) break to wrong with
    probability 1 under any ordering; gold strictly largest never breaks.

[2] Calibration (exact model expectations; targets from the paper, MATH-500)
    model               distinct merge acc MATH dil.     alpha      mu    kappa  note
    deepseek-v4-flash       1.13      0.96      1/80     2.267  0.9532    0.295  all three matched
      achieved            1.1300    0.9600    0.0125
    qwen3-30b-a3b           2.12      0.88      7/80     5.151  0.7353    2.699  all three matched
      achieved            2.1200    0.8800    0.0875
    qwen2.5-72b             2.95      0.59     13/80     6.435  0.4733    1.201  all three matched
      achieved            2.9500    0.5900    0.1625
    hermes-4-70b            3.69      0.65      9/79 9.999e+05  0.4258    3.207  nearest feasible kappa (rate outside model range)
      achieved            3.6900    0.6500    0.1691

[3] MODEL ESTIMATE per model: 200000 simulated problems each (seed 20261217+i), +- = 1 Monte-Carlo SE; [exact model value]
    deepseek-v4-flash  (merge checked against MajorityVote on 2000 problems)
      mean distinct      1.1297 +- 0.0012   [1.1300]   target 1.13
      merge accuracy      96.03% +- 0.04%   [96.00%]   target 96.00%
      P(dilution)          1.26% +- 0.02%   [1.25%]   observed MATH 1/80 = 1.25%
      tie-decided share   25.59% +- 0.87%   [25.76%]
      strict share        74.41% +- 0.87%   [74.24%]
      ties by pattern    2*-2-1 15.86%, 1*-1-1-1-1 9.73% of dilutions   [15.98%, 9.78%]
      E[rescued by a random re-ordering | dilution]  9.88%   [9.95%]
    qwen3-30b-a3b  (merge checked against MajorityVote on 2000 problems)
      mean distinct      2.1198 +- 0.0026   [2.1200]   target 2.12
      merge accuracy      87.93% +- 0.07%   [88.00%]   target 88.00%
      P(dilution)          8.77% +- 0.06%   [8.75%]   observed MATH 7/80 = 8.75%
      tie-decided share   46.08% +- 0.38%   [45.91%]
      strict share        53.92% +- 0.38%   [54.09%]
      ties by pattern    2*-2-1 22.93%, 1*-1-1-1-1 23.15% of dilutions   [22.07%, 23.84%]
      E[rescued by a random re-ordering | dilution]  16.10%   [15.80%]
    qwen2.5-72b  (merge checked against MajorityVote on 2000 problems)
      mean distinct      2.9522 +- 0.0030   [2.9500]   target 2.95
      merge accuracy      58.84% +- 0.11%   [59.00%]   target 59.00%
      P(dilution)         16.30% +- 0.08%   [16.25%]   observed MATH 13/80 = 16.25%
      tie-decided share   46.18% +- 0.28%   [46.08%]
      strict share        53.82% +- 0.28%   [53.92%]
      ties by pattern    2*-2-1 12.56%, 1*-1-1-1-1 33.62% of dilutions   [12.42%, 33.66%]
      E[rescued by a random re-ordering | dilution]  13.00%   [12.94%]
    hermes-4-70b  (merge checked against MajorityVote on 2000 problems)
      mean distinct      3.6861 +- 0.0030   [3.6900]   target 3.69
      merge accuracy      65.01% +- 0.11%   [65.00%]   target 65.00%
      P(dilution)         16.99% +- 0.08%   [16.91%]   observed MATH 9/79 = 11.39%
      tie-decided share   99.99% +- 0.00%   [100.00%]
      strict share         0.01% +- 0.00%   [0.00%]
      ties by pattern    2*-2-1 0.00%, 1*-1-1-1-1 99.99% of dilutions   [0.00%, 100.00%]
      E[rescued by a random re-ordering | dilution]  20.00%   [20.00%]

[4] MODEL ESTIMATE pooled over the four models (weights = MATH problems per sweep)
      P(dilution)         10.81% +- 0.03%   observed MATH 30/319
      tie-decided share   66.50% +- 0.16%   [66.42%]
      strict share        33.50% +- 0.16%   [33.58%]
      includes boundary fits (see [2]): hermes-4-70b

[5] MODEL ESTIMATE of tie-decided events among the observed dilutions
      MATH (30 events): expected tie-decided 18.5, strict 11.5
      all sweeps (41 events; MATH calibration extrapolated to AIME/APEX): expected tie-decided 26.6, strict 14.4
        deepseek-v4-flash    2 events x tie share 0.258  =  0.52
        qwen3-30b-a3b       10 events x tie share 0.459  =  4.59
        qwen2.5-72b         14 events x tie share 0.461  =  6.45
        hermes-4-70b        15 events x tie share 1.000* = 15.00
      (* boundary fit: the observed MATH rate is outside the model's feasible range,
       so kappa is clamped and the share is the boundary fit's: hermes-4-70b)

[6] Sensitivity (exact model): tie-decided share of dilutions vs the difficulty spread
    kappa ('-' = infeasible: no alpha reproduces both targets).  The calibrated band
    re-calibrates kappa at each end of the 95% Wilson interval of the MATH dilution
    rate, listed in rate order as 'rate -> kappa, share'; '*' = that rate is outside
    the feasible range, so kappa is clamped to the nearest feasible value.
    model                   inf      16       8       4       2       1     0.5    0.25
    deepseek-v4-flash         -       -       -       -       -   0.099   0.197   0.279
                       band: rate 0.002 -> kappa 0.0478, share 0.476; rate 0.067 -> kappa 1.47, share 0.000*
    qwen3-30b-a3b         0.293   0.326   0.349   0.394   0.561       -       -       -
                       band: rate 0.043 -> kappa 1.16, share 1.000*; rate 0.170 -> kappa 1e+04, share 0.293*
    qwen2.5-72b           0.306   0.305   0.310   0.329   0.382   0.500   0.706   0.980
                       band: rate 0.097 -> kappa 0.572, share 0.659; rate 0.258 -> kappa 3.54, share 0.335
    hermes-4-70b          0.628   0.695   0.767   0.921       -       -       -       -
                       band: rate 0.061 -> kappa 3.21, share 1.000*; rate 0.203 -> kappa 5.55, share 0.834

MODEL ESTIMATE caveats: branch independence given p, exchangeable positions, exact
answer labels (no normalization artifacts), a single CRP per model, and kappa
calibrated to small dilution counts. Classify the recorded runs with
jepadag.audit.classify_dilution to replace these estimates with measurements.
```

**How to read it:**
- **Section [1] is exact.** Everything else is model-dependent.
- **The bands in [6] are wide.** For example, qwen3's tie share runs from 0.293 to 1.000 across
  the Wilson interval of 7/80. The dilution counts are too small to pin the difficulty spread.
- **Hermes is a boundary fit.** Its observed MATH dilution rate (9/79 = 11.39%) is below
  anything the model can produce together with hermes' other two targets: the nearest feasible
  fit gives 16.91%. Its 100% tie share is therefore an artifact of the boundary, not an
  estimate.
- **The model has no normalization artifacts.** Some recorded dilutions may be artifacts of φ's
  finer answer partition. The judge accepts `"18.9"` vs `"18.90"`, but they split the vote.
  These are a third category the model cannot see.

### What jepadag adds

- **`classify_dilution(answers, gold, judge_equiv=...)`** classifies one recorded merge
  exactly. It returns the kind (`tie_break`, `strict_plurality`, `normalization_artifact`,
  `policy_override`), gold's and the largest wrong vote counts, and the exact relabel-rescue
  probability.
- **`audit_runs`** aggregates `tie_share` as a `Fraction`.
- **`python -m jepadag audit-dyndag STORE --gold GOLD.json`** applies this to DYNDAG stores
  read-only. It reproduces DYNDAG's lexicographic candidate order and checks every recomputed
  merge against the logged one (section 7 of [`JEPADAG.md`](JEPADAG.md)).

### Residual uncertainty

- The model estimate rests on the assumptions listed in its caveats.
- How many of the 41 survive judge-consistent normalization is unknown until the logs are
  audited with the benchmark's own equivalence.

### The experiment that closes it

One command per store, using the authors' DYNDAG stores and a `{problem_id: gold}` file:

```
python -m jepadag audit-dyndag STORE.db --gold GOLD.json --json
```

To also count normalization artifacts, use MATH's `is_equiv` as the judge through
`jepadag.adapters.dyndag.audit_dyndag_store(path, gold, judge=is_equiv)`. The output gives the
exact tie/strict/artifact split of all 41 events, at zero model calls.

---

## Q5. What recipe gives SADL's 28.2% at one epoch, against INTACT's 95.61%?

### Verdict

**They are different recipes.**
- **SADL's 28.2%** is the SADL codebase's **joint four-task, shared-core** INTACT cell, trained
  with SIGReg alone for one epoch (mean of 3 seeds). That is a collapse regime SADL is designed
  to fix.
- **INTACT's 95.61%** is the **task-specific** E1 result: one model per task, INTACT's own
  architecture, SIGReg 0.02.
- The phrase "matched four-task runs with SIGReg" in INTACT's README (`README.md:43`) refers to
  SADL's 4T cells, not to INTACT E1.

### Evidence

**The SADL claim.** SADL `README.md` line 213 and `assets/sadl-epoch1-regularizers.svg`:
- The README says: "INTACT reaches 95.4–95.6% search-free success (from 28.2–54.4%)". The chart
  is titled "Epoch 1 control success (%) · joint four-task training · mean of 3 seeds".
- INTACT under SIGReg goes 28.2 → 95.6 with SADL; under VISReg 54.4 → 95.4; under QQWorld
  38.6 → 95.6.
- LeWM Pure-CEM under 8 regularizers goes from 23.8–47.7 to 62.8–75.3.

**The SADL training recipe.** SADL `docs/TRAINING.md` describes cells `INTACT_4T_S<seed>`:
- PushT, Cube, Reacher and TwoRoom trained **together in one model**, with shared weights and
  normalization (stated in SADL `README.md:202-203`);
- 64 windows per task per global batch of 256; 22,782 steps per epoch;
- "Predictor and actor: shared 2-layer Transformer core (4 heads), MLP actor head";
- SIGReg 0.015, SADL 0.01; AdamW lr 5e-4, wd 1e-3, grad-clip 1.0, cosine to 0 with 1% warmup;
- 1 epoch, BF16, 90/10 split, seeds 3072/3073/3074.

**INTACT's release** uses a 6-block predictor (`config/train/model/intact.yaml:20`), a separate
depth-3 actor (`:38`) and SIGReg 0.02 (`config/train/intact_goal.yaml:43-44`), and is trained per
task (`docs/RESULTS.md:25-27`).

**Consistency check: SADL's own table** (`README.md:239-244`; mean over training seeds
3072/3073/3074, 300 episodes each), with SADL added:

| | Single-task | Four-task |
|---|---:|---:|
| INTACT Direct | 94.9 | 94.8 |
| Guarded A | 95.6 | 95.1 |
| Guarded A vs Direct, PushT | +4.7 | +2.4 |
| Guarded A vs Direct, Reacher | −1.2 | −0.3 |

This is the same Guarded pattern INTACT reports.

### What jepadag adds

Nothing that settles this question; it concerns training recipes, not execution semantics.
jepadag's fingerprints would make the difference explicit in any recorded evaluation:
`model_config_digest` distinguishes a shared 2-layer core from a 6-block predictor even when
the weights are swapped, and `checkpoint_fingerprint` pins the weights.
*0.2.0:* a node can hand a model to downstream executors as a `model_ref`
(`jepadag.adapters.intact.ModelStore`), and an executor that would ignore it fails. Training
itself is still outside jepadag: there is no training-run node, and weights are not logged.

### Residual uncertainty

Nothing here was trained. It remains open whether INTACT's *own* release architecture,
trained jointly on four tasks for one epoch with SIGReg only, also collapses. In other words,
how much of 28.2 vs 95.61 is joint training and how much is architecture.

### The experiment that closes it

A 2 × 2 at one epoch with SIGReg only and no SADL:
- **architecture:** INTACT release vs SADL shared core;
- **training:** task-specific vs joint four-task;
- seeds 3072/3073/3074, Direct evaluated under INTACT's protocol.

The four cells place 28.2 and 95.61 on one grid and split the gap into architecture and
joint-training effects.

---

## One more open item (not among the five)

INTACT's per-episode outcomes (`episode_successes`) are not committed. Without them, no paired
Direct-vs-Guarded test is possible from the repository. The E5 per-seed rows (Direct in
`docs/PAPER_CHECKPOINTS.md:28-30`, Guarded in `results/guarded_a_official.json`) support a
paired t ≈ −4.5 (df = 2, p ≈ 0.047) for Guarded's harm, while the E1 gain rests on an unpaired
Welch test (t ≈ 2.28, p ≈ 0.09). Recording outcomes per episode is a precondition of Aim 1 in
[`RESEARCH_PROGRAM.md`](RESEARCH_PROGRAM.md).
