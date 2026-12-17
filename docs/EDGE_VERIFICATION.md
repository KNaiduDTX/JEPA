# Verifying the proposed edge

This page checks the claims made when the project's direction was narrowed to "exact audits
of planner changes" and "verifier independence", and records what was built and measured.

Two kinds of measurement appear below and are kept apart:

- **Real**: INTACT's official evaluation (`eval.py`, unmodified) on a released checkpoint,
  the TwoRoom benchmark, 100 episodes, on CPU. One task, one training seed, one evaluation
  seed for the audits, and the full nine-cell TwoRoom grid for outcomes. Raw numbers:
  `jepadag/experiments/results_tworoom_e1_seed0.json` and `results_tworoom_e1_grid.json`.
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
| "The override rate has not been measured" | **Now measured for one task** | Real: the search replaced the Direct plan at 945 of 957 decisions over the nine TwoRoom cells |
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

## 3. Real measurement: TwoRoom, task-specific checkpoints

The full published TwoRoom grid for the `intact-goal-e1-single-p77-v1` release: three
training seeds × three evaluation seeds × 100 episodes, Direct and Guarded A (128 samples × 3
rounds, top-16, official shared-stream noise). Archive checksums verified. Raw numbers:
`jepadag/experiments/results_tworoom_e1_grid.json`.

| Training seed | Direct (of 300) | Guarded A (of 300) | Rescued | Harmed | Decisions overridden | Published Direct |
|---|---|---|---|---|---|---|
| 0 | 289 | 292 | 5 | 2 | 338 of 338 | 283 (94.33%) |
| 42 | 298 | 298 | 0 | 0 | 298 of 308 | 298 (99.33%) |
| 3072 | 294 | 295 | 2 | 1 | 309 of 311 | 295 (98.33%) |
| **Total** | **881 of 900 (97.9%)** | **885 of 900 (98.3%)** | **7** | **3** | **945 of 957 (98.7%)** | 876 |

- **Outcome.** Guarded A changed the outcome of 10 episodes in 900: 7 rescued, 3 harmed, net
  +4. The exact McNemar test on the 10 discordant pairs gives p = 0.34. On this task the
  benefit is not distinguishable from zero.
- **Plans.** The search replaced the Direct plan at 98.7% of decisions. The chosen plan sits
  about one starting noise width from the Direct plan (median root-mean-square displacement
  0.22 to 0.24 per cell; the search starts at 0.25). `docs/RESULTS.md` describes Guarded A as
  "preserving the learned plan"; at the level of the executed plan it does not.
- **The model's own estimate.** At a typical decision the world model scores the chosen plan
  far below the Direct plan (median improvement 1.5 to 8.3 per cell, on a median Direct cost
  of 2.8 to 16.1). Outcomes changed in 1.1% of episodes.
- **Cost.** 368,445 scored sequences for a net gain of 4 episodes. Direct scores none.
- **Agreement with the release.** Direct matches the published count exactly for training
  seed 42, is one episode off for 3072, and six episodes above for seed 0. The seed-0 gap is
  unexplained; CPU versus GPU numerics, the torch version and the rebuilt model config are
  candidates.

TwoRoom is near its ceiling (Direct fails 19 of 900), so it cannot show a large effect in
either direction. It shows that the checker is busy, and that its own score is not a guide to
the outcome.

The remaining tables in this section use training seed 0, evaluation seed 0.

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
2. **The question worth the instrument is: what does the checker's compute buy?** The
   TwoRoom grid says "a different plan at almost every decision, a different outcome in
   about one episode in a hundred, three of ten for the worse". Repeating that on a task
   with headroom (PushT: Direct 80.67% for seed 0, +4.12 points reported for Guarded A) is
   the result to aim for.
3. **Exact certificates by byte identity are demoted to a supporting tool.** Sound, verified,
   and worth 4 to 33 episodes in a hundred here.
4. **Verifier independence needs the authors.** It requires a Guarded A adapter for the
   shared-encoder checkpoints that the release does not contain.

## 6. Next measurements

1. PushT with the same checkpoint family. Set aside for now: its dataset unpacks to 46 GB.
2. An outcome-level audit: for the episodes a cheaper planner does not certify, re-run only
   those and report the paired outcome.
3. The reproducibility probe on a GPU.
4. Explain the six-episode gap from the published Direct count for training seed 0.
