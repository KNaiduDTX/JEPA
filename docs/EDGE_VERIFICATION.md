# Verifying the proposed edge

This page checks the claims made when the project's direction was narrowed to "exact audits
of planner changes" and "verifier independence", and records what was built and measured as
a result. Everything measured here ran on INTACT's unmodified `GuardedCEMSolver` over
`tiny_intact`, an untrained toy model, in a deterministic toy environment. No trained
checkpoint, GPU or benchmark environment was used: huggingface.co is not reachable from the
environment this was written in.

## 1. Claim by claim

| Claim | Status | Evidence |
|---|---|---|
| Guarded A gains +0.97 macro with task-specific encoders and loses 0.69 with a shared encoder | **Holds** | `docs/RESULTS.md` (96.58 vs 95.61; PushT 91.56 vs 87.44); `RESEARCH_PROGRAM.md:61-62`, which cites `PAPER_CHECKPOINTS.md` and `results/guarded_a_official.json` for the shared-encoder cohort |
| "A JEPA scorer has no sampling" | **Holds in the code, unmeasured on real weights** | `abcd_solvers.py`: scoring is `model.get_cost` under `inference_mode`; the only randomness is `torch.randn(..., generator=self.torch_gen)`. On the toy model 60 solves × 6 environments reproduce byte for byte, actions and costs |
| "A recorded run can be replayed step for step" | **Holds, with a condition found in the code** | The generator is one stream shared by every solve and every environment in a batch. A planner that draws fewer numbers shifts the noise of every later solve. A replay must therefore run the other planner through all solves in order; nothing about it can be read off the recording |
| "Episodes where no decision changes are provably identical" | **Holds** | Checked against real closed-loop runs of the other planner: 8 cases (4 configuration changes × 2 noise layouts). Every certified episode had a byte-identical trajectory, and for every other episode the audit named exactly the first solve at which the real run departed |
| "An exact audit cuts re-evaluation to the episodes that diverge" | **True but nearly empty on the toy** | See section 3. No budget change certified a single episode |
| "The override rate has not been measured" | **Half right** | INTACT's solver already counts it (`selected_reference`, `abcd_solvers.py:208`). The count is not in any file in the repository |
| "No prior work on exact audits by replay" / "none on proposer and checker sharing an encoder" | **Not refuted, weakly verified** | Seven searches found no such work. The papers themselves could not be read (arxiv.org is not reachable here), so every statement about SufficientPlan, "When to Refine", SOAR, Causal Agent Replay and the LeWM reproduction rests on search summaries |
| "LeWM takes about 1 s per plan at 300×30" | **Unverified** | One search summary of one paper; hardware-dependent |

## 2. What was built

`jepadag/adapters/planner_audit.py` (about 450 lines, 17 tests in
`jepadag/tests/test_planner_audit.py`). It wraps any `stable_worldmodel` CEM solver without
modifying it.

- `SolveRecorder`: one hash-chained record per solve, holding the observation, the generator
  state, every round's score vector and best candidate, the reference plan and its cost, and
  the chosen plan.
- `reproducibility_probe`: re-runs the planner on the recorded observations and compares
  actions and costs byte for byte. This is the test of the first kill criterion.
- `replay_audit`: runs another planner configuration on the recorded observations and
  reports, per episode, the first solve whose decision differs. Episodes with none are
  certified identical.
- `early_stop_audit`: what stopping after round `r` (or under a rule on the scores so far)
  would have decided, from the recorded scores, with zero model calls. Exact only for
  recordings made with per-solve keyed noise; it refuses shared-stream recordings.
- `override_summary`: how often the search replaced the reference plan, and by what margin.
- `paired_outcomes`: rescues and harms between two recordings of the same episodes, with an
  exact McNemar test.

## 3. What the toy measurement says

Full planner: 16 samples × 3 rounds, top-4. Three episodes of six environments, five solves
each. Three noise scales were tried (0.25, 0.02, 0.002) with the same result.

| Change | Episodes certified identical | Sequences scored by the audit vs the recording |
|---|---|---|
| 1 round instead of 3 | 0 of 18 | 1,530 vs 4,410 |
| 2 rounds instead of 3 | 0 of 18 | 2,970 vs 4,410 |
| 8 samples instead of 16 | 0 of 18 | 2,250 vs 4,410 |
| top-3 or top-2 instead of top-4 | 0 of 18 | 4,410 vs 4,410 |
| Stop after round 3, skip the final rescoring (zero calls) | 17 or 18 of 18 | 0 |

The search replaced the reference plan at 90 of 90 decisions.

**Why, and why it is not only a toy effect.** Guarded A returns the best *sampled* plan and
accepts any strict improvement. Whenever the search wins, the returned plan is a specific
random draw; change the sample set and a different draw wins, with different bytes. Two
planners can therefore only agree byte for byte where both keep the reference plan, or where
the same early draw wins under both. The certificate's yield is bounded by the share of
episodes in which the reference survives every solve. On an untrained model that share is
zero. On trained checkpoints it is unknown, and it is exactly the unpublished
`selected_reference` count.

## 4. Revised ranking of the edge

1. **Verifier independence stays first.** It does not depend on byte identity. The tools it
   needs exist now (`paired_outcomes`, `override_summary`, the recorder). It needs the two
   released cohorts.
2. **The recorder and the reproducibility probe are the base instrument.** They are sound and
   cheap, and they decide the first kill criterion on real weights.
3. **Exact audits by byte identity are demoted.** The argument is correct and verified, but
   for a planner that returns sampled continuous plans with no acceptance margin the
   certificate is expected to be small. It becomes useful in two cases, both measurable in
   one run on real checkpoints: where the reference plan is usually kept, and for planners
   with an acceptance margin, where the recorded per-solve margins say exactly which solves
   any given margin would leave untouched.
4. **A design finding worth reporting upstream:** the shared generator stream makes Guarded
   A's noise at each solve depend on the batch layout and on every earlier draw. Keyed
   per-solve noise removes that dependence and makes round counts nested, which is what
   allows a zero-call early-stop audit at all.

## 5. The experiment that decides it

On the released task-specific (E1) and shared-encoder (E5) checkpoints, with the recorder
wrapped around the unmodified solver:

1. `reproducibility_probe` on each cohort (pass or fail).
2. `override_summary`: override rate and the share of episodes never overridden, per task.
3. `paired_outcomes` of Direct against Guarded A: rescues and harms per cohort. This is the
   verifier-independence result.
4. `replay_audit` for three cheaper configurations: the share of episodes certified.

If step 1 fails, exact claims are limited to the hardware that passes. If step 2 shows the
reference is almost never kept, item 3 of section 4 is dropped. Step 3 stands on its own
either way.

Needs: huggingface.co for the checkpoints and datasets, the benchmark environments
(`stable-worldmodel[env]`, `ogbench`, `mujoco`), and realistically a GPU.
