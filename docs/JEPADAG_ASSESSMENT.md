# jepadag: state of main, and what it is for

Assessed at `main` = `7a96974` (the merge of pull request 1; its tree is identical to
`b6d4725`). Every number below was measured on that commit in a clean checkout, or is quoted
from a file in the repository and says so. Nothing here was measured on a trained model, a GPU,
a real LLM or a real robot, because none of those has ever been connected to this code.

## 1. What this is

The repository holds two things.

**INTACT-JEPA** (imported upstream code, untouched): a small JEPA world model with an actor.
It plans in three ways: *Direct* (one actor call), *Guarded A* (the actor's plan plus a sampled
search scored by the world model, keeping the actor's plan unless the search beats it), and
*CEM*.

**jepadag** (our addition, MIT): a recorder and calculator for systems built as *propose,
check, select*. A fast component (an LLM or a policy; "System 1") proposes candidates, a slow
component (a JEPA world model or a judge; "System 2") scores them, and a fixed rule picks one.
jepadag does four things for such a run:

1. **Records it** as a tamper-evident log from which the run can be rebuilt byte for byte.
2. **Reruns it with one thing changed** ("what if proposer 3 had not existed", "what if the
   verifier had scored this differently"), reusing every recorded model call that the change
   does not touch, and refusing to repeat a recorded real-world action.
3. **Splits the credit exactly**: how much of the outcome each proposer and the verifier is
   responsible for, as fractions, with no sampling, from the log alone.
4. **Separates luck from cause**: how often a step's own randomness flips the outcome.

It is the DYNDAG idea (exact attribution by deterministic replay, from the attached paper)
rebuilt for runs that contain a learned verifier, which DYNDAG did not have.

## 2. Inventory of main

| Item | Measured |
|---|---|
| jepadag source | 23 files, 18,710 lines. Largest: `runner.py` 2,405, `adapters/intact.py` 2,090, `hybrid.py` 2,059, `adapters/llm.py` 1,781, `graph.py` 1,490, `selectors.py` 1,392 |
| jepadag tests | 63 files, 17,540 lines; 1,390 pass with torch, 1,226 pass and 9 skip without |
| Documentation | 5 pages, about 35,000 words (`JEPADAG.md`, `S1S2_PORTING.md`, `JEPADAG_BACKLOG.md`, `OPEN_QUESTIONS.md`, `RESEARCH_PROGRAM.md`) |
| Public names | 195 exported from `import jepadag`, plus `games`, `lifecycle` and three adapters |
| Command line | two commands: `selftest`, `audit-dyndag` |
| Dependencies | core: Python standard library only; INTACT adapter: torch |
| INTACT code | 3,694 lines at the repository root, plus configs, scripts and 4 test files; unchanged |
| Model weights in the repo | none; `checkpoints/` holds two manifests of hashes, and the download script points at huggingface.co |
| Backlog status | 60 items: 11 closed, 20 partly closed, 29 not started (`JEPADAG_BACKLOG.md`) |

On the branch but **not on main and not reviewed**: 7 more modules, 8,893 lines (versioned
memory store, blob store, combining merges, a CEM builder, loops and routing, an experiment
layer, read-only views). With them 1,641 tests pass with torch and 1,468 without.

## 3. Capability: what main can and cannot do

**Works and is tested** (on toy models and scripted LLM replies):

- Record, verify by strict replay, resume an interrupted run.
- Counterfactuals: remove, replace or re-draw a step; target steps by address so re-created
  steps are not missed; a change that hits nothing fails loudly.
- Refuse to re-fire steps declared as real-world actions or as unrepeatable (hosted LLM) calls.
- Exact credit at a selection step, including the verifier's own share, for pools up to 20 by
  enumeration and for hundreds of candidates where a closed form exists.
- Credit through re-execution (several steps, grouped players), with intervals when sampled.
- Classify every decision of the verifier: rescued a wrong answer, broke a right one, changed
  nothing, or won on a tie-break.
- LLM clients for OpenAI-compatible, Ollama and Anthropic endpoints; INTACT executors for
  proposing and scoring plans.
- Read a DYNDAG store and audit its vote dilutions.

**Never exercised** (zero runs each):

| Gap | Fact |
|---|---|
| A trained world model | Only `tiny_intact`, an untrained toy, has been run. No released checkpoint has been loaded |
| A GPU | All tests are CPU. Byte-reproducibility of real checkpoints is a hypothesis |
| A real LLM | No provider has been called; all LLM tests use scripted replies or a local stub server |
| The headline combination | No test or example uses the LLM adapter and the INTACT adapter in one run. The LLM proposer emits text; the INTACT verifier needs a plan tensor of shape `[1, H, A]`; nothing converts one into the other |
| A real DYNDAG store | The audit has only read stores built by its own tests |
| A real environment | No simulator or robot; closed-loop control exists only as hand-written toy tests |

**Cost of the recorder itself** (toy executors that return instantly, SQLite log, this
container):

| Candidates | Steps | Events | Log size | Run | Verify | Exact credit | One counterfactual |
|---|---|---|---|---|---|---|---|
| 5 | 11 | 45 | 60 KiB | 31 ms | 2 ms | 3 ms | 36 ms |
| 32 | 65 | 261 | 264 KiB | 162 ms | 6 ms | 12 ms | 247 ms |
| 128 | 257 | 1,029 | 988 KiB | 1.0 s | 38 ms | 66 ms | 1.2 s |
| 385 | 771 | 3,085 | 2.9 MiB | 3.0 s | 101 ms | 201 ms | 3.8 s |

That is 3 to 4 ms per step with no model in it. Verification and credit are cheap. Recording
is not: a pool the size of one Guarded A solve (385 scored plans) costs about 3 s of recorder
time, and a counterfactual that makes zero model calls costs more than the original run. For
LLM calls that take seconds this is noise. For per-step robot planning it is too slow today.

## 4. Usability: what a new user meets on main

| Check | Result |
|---|---|
| Install | No `pyproject.toml` or `setup.py`. It runs only from the repository root or with `PYTHONPATH` set |
| Discoverability | The root `README.md` does not mention jepadag |
| Continuous integration | The one workflow checks release hygiene only. Nothing runs the 1,390 tests on a push |
| First success | `python3 -m jepadag selftest` works in seconds. The 9-line quickstart works |
| Running the thing the project is about | Not possible in one command. The shortest documented hybrid run is a 30-line script with planted numbers |
| LLM adapter | 1,781 lines of code, one table row of documentation, no worked example in the guide |
| Surface area | 195 names and a 13,000-word guide before the first real result |

Verdict: the engineering is careful and heavily tested, but main is a library for its authors.
A stranger cannot yet install it, run the headline example, or see a result on a real model.

## 5. Applicability: where it fits

`S1S2_PORTING.md` sorts hybrid systems into 14 families. On main:

- **Fits now**: propose-verify-select (best-of-N with a scorer) and single-round voting.
- **Fits with hand-written glue**: refinement loops, routing and cascades, draft-and-verify,
  closed-loop control, memory-backed agents.
- **Does not fit yet**: tree search, CEM-style optimisers whose output is a blend of
  candidates, training loops, hidden "thinking" inside one model.

The honest scope today is: **any system that generates several candidates and uses a scorer to
pick one**. That covers best-of-N LLM agents with a judge, and policy-plus-world-model planners
such as Guarded A.

## 6. Why we are doing this, and why it matters

Hybrid systems pay for a slow checker on every decision and report one number at the end:
success rate. That number cannot say whether the checker earned its cost, whether a gain came
from the checker or from a lucky draw, or which component caused a failure. The repository's
own results show the problem: Guarded A scores each solve with 384 sampled plans plus one
rescoring (`results/guarded_a_official.json`) where Direct uses one actor call, and
`RESEARCH_PROGRAM.md` records a gain of 4.12 points on PushT and a *loss* in the shared-encoder
setting. Nobody can currently say on which episodes the extra compute mattered.

JEPA world models are early. The tooling that decides how they are evaluated is not written
yet, and an open, exact method that arrives early can become the default.

## 7. The specific economic application

**Deciding where System-2 compute is worth paying for, per decision, from recorded runs.**

The unit of cost is the verifier call. The buyer is any team running a propose-verify-select
system at volume: a robotics group planning with a world model, or an agent team using best-of-N
with a judge. jepadag gives them three things they cannot get from a success rate:

1. **A per-decision ledger**: for each decision, did the checker rescue, harm, or change
   nothing. Decisions where it changes nothing are spend that can be gated away.
2. **Policy comparison without re-running**: a different selection rule, pool size or
   threshold is evaluated on the recorded candidates with zero new model calls and zero draw
   noise, instead of re-running the benchmark.
3. **Failure attribution without repeating actions**: after an incident, which component was
   responsible, shown by replay, with real-world actions not re-fired.

The number that decides whether this is worth money is the **override rate**: the share of
decisions where the checker changes the outcome, split into rescues and harms. If it is low,
most verifier compute can be gated. If harms are frequent, the selection rule is wrong. That
number has not been measured for any real model. Until it is, the economic case is an argument,
not a result.

## 8. Next steps, in order

1. **Make the headline runnable.** One command, `python -m jepadag run`, where an LLM proposes
   plans and the JEPA scores them, including the missing text-to-plan conversion. Offline by
   default; flags for a real provider and a real checkpoint. In progress on the branch; stopped
   twice by usage limits.
2. **Review and merge round two** (memory store, blob store, loops, routing, merges, views).
   Written and passing its tests, not yet adversarially reviewed.
3. **Make it installable and guarded.** A `pyproject.toml`, a CI job that runs both test
   suites, and a section in the root README.
4. **Get the first real number.** Load the released INTACT checkpoints, confirm scores are
   byte-reproducible, and measure Guarded A's override, rescue and harm rates on PushT. This is
   Aim 1 of `RESEARCH_PROGRAM.md` and the test of section 7. It needs huggingface.co, which
   this environment's network does not allow, and realistically a GPU.
5. **One real LLM run**, against a local Ollama model or a hosted provider with a key.
6. **Cut recorder overhead** from 3 to 4 ms per step, and make a zero-call counterfactual
   cheaper than its source run, before logging every planning step of a robot episode.
7. **Narrow the pitch.** Lead with the per-decision ledger and policy comparison; keep the 14
   families as a roadmap.

Steps 1 to 3 and 6 need nothing from outside. Steps 4 and 5 need access that only the owner can
grant.
