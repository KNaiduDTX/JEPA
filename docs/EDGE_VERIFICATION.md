# Verifying the proposed edge

This page checks the claims made when the project's direction was narrowed to "exact audits
of planner changes" and "verifier independence", and records what was built and measured.

Two kinds of measurement appear below and are kept apart:

- **Real**: INTACT's official evaluation (`eval.py`, unmodified) on a released checkpoint,
  the TwoRoom benchmark, 100 episodes, on CPU. One task, one training seed, one evaluation
  seed. Raw numbers: `jepadag/experiments/results_tworoom_e1_seed0.json`.
- **Toy**: INTACT's unmodified `GuardedCEMSolver` over an untrained model in a toy
  environment. This certifies the audit machinery only.

## 1. Claim by claim

| Claim | Status | Evidence |
|---|---|---|
| Guarded A gains +0.97 macro with task-specific encoders and loses 0.69 with a shared encoder | **Holds as published** | `docs/RESULTS.md` (96.58 vs 95.61); `RESEARCH_PROGRAM.md:61-62` citing `PAPER_CHECKPOINTS.md` and `results/guarded_a_official.json` |
| "Scores are bit-reproducible on real checkpoints" (first kill criterion) | **Passes, on CPU** | Real: Guarded A re-run on the recorded observations reproduces 114 of 114 decisions and every reported cost byte for byte, under both noise layouts. Not tested on a GPU |
| "Episodes where no decision changes are provably identical" | **Holds, with a correction** | Toy: 16 closed-loop checks against real runs of the other planner, with and without environments leaving the batch. The correction is the next row |
| "A recorded run can be replayed step for step" | **Holds only with decoupled noise** | The released evaluation uses one generator for all solves and plans only the environments still running. One episode ending at a different time shifts the noise of every other. Under that layout a certificate covers the whole run or nothing. Per-episode certificates need per-environment keyed noise, which the recorder provides |
| "Cheaper configurations may change nearly every episode" (second kill criterion) | **Partly triggered** | Real: 4 to 28 of 100 episodes certified under four budget cuts; 14 and 33 for stopping after one or two rounds (section 3) |
| "The override rate has not been measured" | **Now measured for one cell** | Real: the search replaced the Direct plan at 114 of 114 decisions (113 of 114 with keyed noise) |
| "Verifier independence: compare the task-specific and shared-encoder cohorts" | **Blocked by the release** | The shared-encoder checkpoints load only through `paper_runtime/`, which contains the Direct interface only. Guarded A cannot be run on them with the public code |
| No prior work on exact audits by replay, or on proposer and checker sharing an encoder | **Not refuted, weakly verified** | Seven searches found none. arxiv.org is not reachable here, so every statement about other papers rests on search summaries |

## 2. What was built

- `jepadag/adapters/planner_audit.py` (27 tests): `SolveRecorder` (one hash-chained record
  per solve: observation, generator state, every round's scores and best candidate, the
  reference plan and the chosen plan), `reproducibility_probe`, `replay_audit`,
  `early_stop_audit` (zero model calls; keyed noise only), `override_summary`,
  `paired_outcomes` (exact McNemar test).
- `jepadag/experiments/intact_eval_record.py`: runs INTACT's `eval.py` as is, on CPU, with
  the recorder around its solver. It wraps four library calls from outside and edits no
  INTACT file.

## 3. Real measurement: TwoRoom, task-specific checkpoint, seed 0

Checkpoint `intact_goal_tworoom_s0_p77_v1` from the `intact-goal-e1-single-p77-v1` release
(archive checksum verified). Guarded A as published: 128 samples × 3 rounds, top-16.

| Quantity | Result |
|---|---|
| Direct success | 98 of 100 (the release reports 94.33% for this checkpoint over three evaluation seeds) |
| Guarded A success | 99 of 100, under both noise layouts |
| Paired outcome | 1 rescued, 0 harmed, 98 both succeed, 1 both fail; exact p = 1.0 |
| Decisions where the search replaced the Direct plan | 114 of 114 |
| Model's own estimate of the improvement (cost margin) | median 8.3, minimum 0.33 |
| Sequences scored by Guarded A | 43,890 (Direct: 0) |

**Reading.** On this cell the checker rewrote every plan and changed one outcome in a
hundred. Almost all of its compute bought a different plan with the same result. TwoRoom is
near its ceiling for this checkpoint, so this says little about tasks with headroom. One
rescue is not evidence of benefit.

**Certificates for cheaper planners** (keyed-noise recording, 100 episodes):

| Change | Episodes certified identical | Cost of the audit |
|---|---|---|
| 1 round instead of 3 | 12 | 14,706 sequences |
| 2 rounds instead of 3 | 28 | 29,298 sequences |
| 64 samples instead of 128 | 4 | 22,002 sequences |
| top-8 instead of top-16 | 9 | 43,890 sequences |
| Stop after round 1, read from the recording | 14 | zero model calls |
| Stop after round 2, read from the recording | 33 | zero model calls |
| Stop after round 3, skip the final rescoring | 77 | zero model calls |

The certificate is not empty, as it was on the toy, but it is small. Byte identity is the
wrong grain for this planner: it overrides the reference every time, so any change to the
sample set changes the plan's bytes, while the outcome almost never moves.

## 4. Findings about the released evaluation

1. **Noise is coupled across episodes.** One generator is shared, and terminated
   environments leave the batch (`stable_worldmodel` `WorldModelPolicy.get_action`), so the
   noise an episode receives depends on when other episodes end. Verified in code and by a
   test: removing one environment from a batch changes every other environment's plan under
   the shared stream and none under keyed noise.
2. **The shared-encoder Guarded A result cannot be reproduced from public code.** Those
   checkpoints need `paper_runtime/`, which ships no Guarded A solver.
3. **The task-specific release ships weights without a model config.** It was rebuilt here
   from `config/train/model/intact.yaml`; a strict weight load confirmed it.
4. **`eval.py` requires a GPU** (`model.to("cuda")`), although the planner runs unchanged on
   CPU.

## 5. Revised ranking of the edge

1. **The durable part is the instrument, not the certificate.** A recorder that wraps the
   official evaluation without touching it, a pass-or-fail reproducibility probe, and paired
   per-episode outcomes. All three work on real checkpoints today.
2. **The question worth the instrument is: what does the checker's compute buy?** The first
   real cell says "a different plan every time, a different outcome once in a hundred".
   Repeating that on the task with headroom (PushT: Direct 80.67% for this seed, +4.12 points
   reported for Guarded A) and across seeds is the result to aim for.
3. **Exact certificates by byte identity are demoted to a supporting tool.** Sound, verified,
   and worth 4 to 33 episodes in a hundred here.
4. **Verifier independence needs the authors.** It requires a Guarded A adapter for the
   shared-encoder checkpoints that the release does not contain.

## 6. Next measurements

1. PushT with the same checkpoint family: Direct, Guarded A, paired outcomes, override
   margins. Needs the 13 GB PushT archive; disk space here is tight.
2. The other two training seeds and evaluation seeds for TwoRoom and PushT.
3. An outcome-level audit: for the episodes a cheaper planner does not certify, re-run only
   those and report the paired outcome, so the cost of trusting a cheaper configuration is
   measured directly.
4. The same probe on a GPU.
