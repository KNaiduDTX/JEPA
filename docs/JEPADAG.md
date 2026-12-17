# jepadag: replay-exact, exactly attributable System 2 for JEPA world models

`jepadag` (version 0.1.0, log format `jepadag.log/1`, MIT licence) is a small, dependency-light
execution substrate in [`jepadag/`](../jepadag/). It gives JEPA world-model systems, and hybrids
with an LLM as System 1 (S1) and a JEPA as System 2 (S2), the four properties DYNDAG gives
multi-agent LLM runs:

1. **Replay-exact execution.** The event log is the only source of truth, and every run is
   re-verified from it.
2. **Exact counterfactual attribution at pure merges.** The merge can be re-evaluated on all
   2^K coalitions with zero model calls, and so can the verifier's own share of the credit.
3. **Per-node variance localization.** One node is resampled while every other node replays
   its recorded activities.
4. **Fail-closed contracts.** Nothing malformed is silently coerced, retried forever, or
   allowed to become a Shapley player.

It also closes every gap this project found in DYNDAG's public code (section 4).

| | |
|---|---|
| Core | Python ≥ 3.10, **standard library only** (no numpy, no torch). `import jepadag` never imports torch. |
| Optional | `jepadag.adapters.intact` imports torch lazily, inside the functions that need it. |
| Tests | 477 passed in the torch venv. With system Python 3.13 and no torch: 355 passed, 7 skipped (four torch-only test modules and three torch-dependent tests). |
| Selftest | `python3 -m jepadag selftest` runs 5 checks and exits 0. |
| Background | [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md) resolves the five open questions; [`RESEARCH_PROGRAM.md`](RESEARCH_PROGRAM.md) is the research plan built on this package. |

All file:line references to DYNDAG are to the canonical checkout
`/home/user/plutus-cce/dagengineering` at HEAD `12a3f04`. That code was read, never imported or
run. INTACT references are to this repository's root files.

---

## 1. What jepadag is, and why

**The problem DYNDAG solved.** A K-branch LLM pipeline merges its branches at a φ node, for
example by majority vote. "Which branch caused the answer?" is a counterfactual, and re-running
the pipeline without branch b re-rolls every sibling, because LLM decoding is not reproducible.
DYNDAG's answer:
- record every model call as an activity in an append-only log;
- pin all non-descendants to their recorded results;
- re-execute only the descendants of the intervention.

When the descendants are pure (φ, formatting), the counterfactual is bit-exact and costs zero
model calls, so exact Shapley values over the merge are a lookup plus a pure function.

**Why JEPA systems need the same discipline, and more.** In a JEPA world-model system the
verifier is itself a neural model call: INTACT's `get_cost` energy, or a JEPA scoring LLM
proposals. In DYNDAG, exactness ends at the first model call. A JEPA S2 also brings problems an
LLM substrate never had to face:
- tensors must enter the log;
- energies depend on the batch composition and the SDPA kernel;
- a checkpoint can change under a pinned counterfactual;
- a solver can keep hidden random state across solves (Guarded A's generator);
- the "verifier absent" baseline can silently see the verifier's scores.

jepadag addresses each of these in turn:
- **Determinism fingerprints in every activity's content address (J8).** A pin can only answer
  the same weights, configuration, kernel and batch shape.
- **A deterministic-model regime.** A probed-deterministic model node is as exact as a pure
  merge, which enables verifier-swap counterfactuals.
- **A bit-exact tensor codec.**
- **The verifier as a Shapley player.** Its fallback is declared, and the fields it wrote are
  stripped from verifier-absent coalitions.

**What it is not.** It is not a re-implementation of DYNDAG's scheduler, roles or providers. It
has no LLM client, no GPU scheduling and no parallel workers (see section 11). It is the
substrate plus the attribution layer that DYNDAG's paper describes but does not publish
(`attribution_spine.py`, `node_variance.py` and the sweeps are absent from every public
branch).

---

## 2. Package layout

| Module | Invariants | Purpose |
|---|---|---|
| `canonical` | J1 | Strict canonical JSON, codec registry (`bytes`, `fraction` built in), `SerializationError`. |
| `log` | J0 | `Event`, `EventLog`, `MemoryLog`, `SQLiteLog`; per-run sha256 hash chain; `ChainError`. |
| `graph` | J0, J2, J3 | `NodeSpec`, `JoinSpec`, SSA ids `key.g<gen>`, natural sort, `Graph.replay` (a pure fold), the structural/output/activity hashes, `descendants`/`cone`. |
| `activities` | J4, J8 | `Context` handed to executors: `ctx.record(kind, request, fn, *, fingerprint, cost)` (content-addressed), `ctx.rng(material)` (keyed). |
| `runner` | J3, J4, J5 | `Runner.run` (fail-closed dispatch, bounded retries, strict replay verification), `Runner.counterfactual` (pins, sealed stores, byte-identity checks), `verify_run`, `load_run`. |
| `determinism` | J8 | `fingerprint`, `probe`, `REGIMES = ("pure", "deterministic_model", "stochastic")`, `rng_for`. |
| `selectors` | J6 | Pure φ policies with identity: `MajorityVote`, `EnergyTieBreakMajority` (b0), `ArgminEnergy` (b1), `EnergyWeightedVote` (b2), `EnergyAnchored` (b3, Guarded-A semantics), `GreedyAnchored` (DYNDAG's), `SelectorRegistry`. |
| `attribution` | — | Exact Shapley/LOO over 2^n coalitions in `Fraction`s, axioms in axiom form, `verifier_player_game`, `argmin_closed_form`, `help_hurt`. |
| `audit` | — | `classify_dilution` (none / tie_break / strict_plurality / normalization_artifact / policy_override), `audit_runs`. |
| `hybrid` | J6, J7 | `ValidityFilter`, `PhiExecutor`, `ProposerExecutor`, `VerifierExecutor`, `build_s1s2`, `reevaluate_phi`, `phi_game`, `verifier_ledger`. |
| `variance` | J8 | `node_flip_rate` (Thesis B). |
| `adapters.dyndag` | — | Read-only DYNDAG SQLite reader and exact dilution audit (stdlib; never imports DYNDAG). |
| `adapters.intact` | J1, J8 | Tensor codec, checkpoint and model-config fingerprints, legacy/aligned Direct imagination, `per_env_energy`, INTACT executors, `GuardedSelect`, `tiny_intact`. |
| `experiments.pairing_gap` | — | Measures the legacy-vs-aligned imagination gap on tiny real-module models (torch). |
| `experiments.tie_share_model` | — | Model estimate of the tie share of majority-vote dilutions (stdlib). |
| `__main__` | — | `python -m jepadag selftest`, `python -m jepadag audit-dyndag`. |

---

## 3. The invariants J0–J8

Each J invariant refines a DYNDAG invariant (INV-0 log is truth, INV-4.2 fail-closed dispatch,
INV-5.1 activity replay, INV-5.2 structural replay-exactness). The "certified by" column names
test files; section 9 maps them to individual tests.

| ID | Invariant, as implemented | DYNDAG gap it closes | Where | Certified by |
|---|---|---|---|---|
| **J0** | **The log is truth.** Every state change is an event, and the graph is a pure fold (`Graph.replay`). Each run is a hash chain: `hash = sha256(canonical({seq, run_id, type, node_id, payload, prev_hash}))`, and the run digest is the last hash. An edit, insertion, reordering or deletion followed by later events raises `ChainError`. Tail truncation is caught against `expected_digest=`, or by the missing `RUN_COMPLETED`/`RUN_ABORTED` that `load_run`/`verify_run` require. No wall-clock time is logged, so identical runs have identical digests. | Events are not chained (`store.py:64-71` has no hash column), so tampering and reordering go undetected. | `log`, `graph` | `test_core_log`, `test_core_graph`, `test_core_regressions` |
| **J1** | **Strict canonical serialization.** JSON with `sort_keys`, compact separators, `allow_nan=False`, `ensure_ascii`; exact JSON types only; floats round-trip exactly; ints are bounded at 4,300 digits. Bytes, `Fraction`s and tensors go through registered codecs (`{"__codec__": name, ...}`); anything else raises `SerializationError`. A forged or non-canonical envelope is refused. | `store.py:118-123` falls back to `str(obj)`, so a tensor becomes its lossy string `"tensor([…])"` in the refold while `verify_replay` still passes. | `canonical`, `adapters.intact` | `test_core_canonical`, `test_intact_codec`, `test_core_regressions` |
| **J2** | **SSA write-once nodes.** The id is `f"{key}.g{gen}"` with gen = max(parent gens) + 1, where the parents include the creator. Outputs are written once (`WriteOnceError`); an edge that does not climb raises `CycleError`. Ordering uses natural sort (`solver_2` < `solver_10`), then generation. Joins materialize at quiescence over each lineage's final generation, so no contribution is orphaned. | Lexicographic id order (`graph.py:169`, `phi.py:168`) puts `solver_10` before `solver_2`, and late join contributions are never wired (`graph.py:104-109, 193`). | `graph`, `selectors` | `test_core_graph`, `test_core_runner`, `test_pure_selectors`, `test_hybrid_phi`, `test_hybrid_replay` |
| **J3** | **Fail-closed dispatch.** A node runs only when all its inputs completed, unless it declares `allow_failed_inputs=True`; it then receives failed-input records that carry the root cause's reason. Its result must be a dict that passes J1 and the optional validator. `TerminalError` is never retried, and other failures are retried at most `max_retries` times. | Kept from DYNDAG (INV-4.2). Only the validity filter is new (J7). | `graph`, `runner` | `test_core_runner`, `test_core_graph` |
| **J4** | **Content-addressed activities.** Each activity's key is `sha256(canonical({kind, request, fingerprint}))`, scoped by `(node_id, key)`. A replay emits `ACTIVITY_REPLAYED` with cost 0, never billed; a fresh call emits `ACTIVITY_RECORDED` with its cost. A counterfactual logs `ACTIVITY_PINNED` for every pin, so its log is self-contained and replayable. | Executor-chosen string keys (`activities.py:42-52`, e.g. `solve_rev{revision}` at `tasks_gsm8k.py:93`). Replays are billed again (`tasks_gsm8k.py:96-101`, `scheduler.py:333-334`). Pins live only in memory (`activities.py:30-41`). | `activities`, `runner` | `test_core_runner`, `test_core_counterfactual`, `test_hybrid_replay` |
| **J5** | **Strict replay verification, fail-closed.** Every `Runner.run` and `Runner.counterfactual` ends by re-reading the log, verifying the chain, re-folding, and comparing the structural hash, **output hash**, activity hash, terminal node and status. A mismatch raises `ReplayMismatch` (`strict_replay=True` is the default). `verify_run` repeats the check offline from the log alone. | The structural hash ignores outputs, scores, params and activities (`graph.py:233-242`). `verify_replay` returns a tuple and fails open (`views.py:59-62`), and `Scheduler.run` never calls it (`scheduler.py:429`; it is only stored as `replay_ok` at `evaluation.py:98`). | `graph`, `runner` | `test_core_runner`, `test_core_regressions` |
| **J6** | **Pure selectors with identity.** A selector has a `name`, canonical `params` (with the declared tie-break), `identity = sha256(canonical({name, params, version}))` and exact rational comparisons. The φ output logs the descriptor, the ordered candidate ids, votes or energies, and `decided_by_tie`. The φ node's params declare the policy, and execution refuses a mismatch. Re-evaluation resolves the selector by identity and refuses on mismatch. | `JoinSpec.policy` is logged (`scheduler.py:209`) but never read: the registry decides (`tasks_gsm8k.py:370-376`). The static `sc` φ has `params={}` (`tasks_gsm8k.py:288`); `norm` is logged nowhere, and `margin` only in `greedy_anchored_select`'s output basis (`phi.py:126-128`). | `selectors`, `hybrid` | `test_pure_selectors`, `test_hybrid_phi`, `test_hybrid_replay` |
| **J7** | **Explicit validity filter at every φ.** A contributor is valid iff it completed, is a JSON object, is not flagged timed out, has every required field (always including the selector's key), has finite numeric fields, and is canonical. Excluded ids and their reasons are logged in the φ output. Attribution reports `n_valid`, `n_excluded` and `excluded`. The quorum `min_valid` may be < K. | The shipped `sc` φ waits for all K (`tasks_gsm8k.py:280-291`, `graph.py:160-169`), so one failed solver gives `NO_PROGRESS`; the math2 "3 of 5 valid" case cannot occur on public code. | `hybrid`, `graph` | `test_hybrid_phi`, `test_hybrid_regressions`, `test_core_counterfactual` |
| **J8** | **Determinism fingerprint and regime.** An activity may carry a fingerprint (library versions, device, dtype, SDPA backend, batch shape, checkpoint sha, model-config digest, seed), which becomes part of its content address. `probe` re-executes and compares canonical bytes. The regime is one of `pure`, `deterministic_model`, `stochastic`, and only the first two are exact. Per-node RNG: `ctx.rng(material)` is a fresh `random.Random` seeded by `sha256(run_seed, node_id, material)`. Hidden executor state is detected by pinned replay (`CounterfactualViolation`). | Exactness ends at the first model call; there is no fingerprint or regime anywhere in `dyndag/`. On the INTACT side, Guarded A's generator persists across solves (`abcd_solvers.py:156`, seeded from the eval seed at `config/eval/solver/guarded_a.yaml:9`). | `determinism`, `activities`, `runner`, `adapters.intact` | `test_core_determinism`, `test_core_counterfactual`, `test_hybrid_variance`, `test_intact_regressions` |

---

## 4. Refinements over DYNDAG and INTACT

### 4.1 DYNDAG behaviour → jepadag fix

| # | DYNDAG behaviour | Evidence (file:line) | jepadag fix | Module |
|---|---|---|---|---|
| 1 | Events carry no hash. Tampering, reordering and deletion are invisible. | `dyndag/store.py:64-71` | Per-run sha256 chain; `verify_chain`, `verify_events(expected_digest=)`; closed-run requirement. | `log` |
| 2 | Unknown objects are `str()`-ed into the log. | `dyndag/store.py:118-123` | Canonical JSON plus a codec registry. Unknown objects raise `SerializationError`; the tensor codec is bit-exact. | `canonical`, `adapters.intact` |
| 3 | Ready set and φ inputs sorted by id string, so `solver_10` precedes `solver_2` (K ≥ 11 hazard). | `dyndag/graph.py:169`, `dyndag/phi.py:168` | Natural sort everywhere; `build_s1s2` zero-pads keys; explicit, logged `tie_break`. | `graph`, `selectors`, `hybrid` |
| 4 | Structural hash covers id, type, generation, state, in-edges and terminal, but not outputs. | `dyndag/graph.py:233-242` | Output hash and activity hash next to the structural hash. | `graph` |
| 5 | `verify_replay` returns `(ok, live, replay)` and nothing raises; `Scheduler.run` never calls it. | `dyndag/views.py:59-62`, `scheduler.py:429`, `evaluation.py:98` | Verification at the end of every run and counterfactual; `ReplayMismatch` by default; `verify_run` offline. | `runner` |
| 6 | Executors choose activity keys, so a changed request can replay a stale result. | `dyndag/activities.py:42-52`, `tasks_gsm8k.py:93` | `key = sha256(kind, request, fingerprint)`, scoped per node. | `activities` |
| 7 | Replays are billed again: `SolverRole` returns the recorded usage and the scheduler charges `usage["cost"]`. | `tasks_gsm8k.py:96-101`, `scheduler.py:333-334` | `ACTIVITY_REPLAYED` carries cost 0. `CallCounts` separates fresh, replayed and pinned calls. | `activities`, `runner` |
| 8 | Prior activities are an in-memory dict, so a curated counterfactual's log lacks its pins and is not itself replayable. | `dyndag/activities.py:30-41` | `ACTIVITY_PINNED` events. Non-descendants re-run against a *sealed* store; an unpinned request or a non-identical output raises `CounterfactualViolation`. | `runner` |
| 9 | The join policy is logged but never read; `norm` is unlogged (`margin` appears only in `greedy_anchored_select`'s output basis); the static φ has `params={}`. | `scheduler.py:209`, `tasks_gsm8k.py:288, 370-376`, `phi.py:126-128` | Selector identity; φ params declare the policy and are checked before the merge; re-evaluation resolves by identity. | `selectors`, `hybrid` |
| 10 | No validity filter: one failed or timed-out branch starves the merge. | `tasks_gsm8k.py:280-291`, `graph.py:160-169` | `allow_failed_inputs` plus a logged `ValidityFilter` with reasons and `min_valid`; the selection effect is reported. | `graph`, `hybrid` |
| 11 | Late join contributions are appended to `contributors` but never become φ in-edges once the φ exists. | `dyndag/graph.py:104-109, 193` | `JoinSpec` materialized at quiescence over the final generation of every lineage. | `graph`, `runner` |
| 12 | `majority_vote` ranks by (count, Σscore), so a verifier that writes `score` leaks into "verifier-absent" coalitions. | `dyndag/phi.py:55-63` | `MajorityVote(score_field=None)` never reads scores. `verifier_player_game` strips `("energy", "score")` and reports `fallback_keys`. | `selectors`, `attribution` |
| 13 | No notion of a deterministic model call: exactness ends at the first model call. | No fingerprint or regime concept in `dyndag/*.py` | Fingerprinted content addresses; `probe`; `REGIMES`; keyed `ctx.rng`. | `determinism`, `activities` |
| 14 | One executor instance per node type, so mutable executor state is undetected. | `dyndag/scheduler.py:248` | Pinned replay of non-descendants turns hidden state into `CounterfactualViolation`. | `runner` |
| 15 | PHI and TESTER fall back to the `local-8b` tier at nominal cost 1.0, so a pure merge is priced as a model call. | `dyndag/executors.py:113-121` | Cost is per activity; pure nodes record none and cost 0. | `activities` |
| 16 | The attribution drivers are not public. | Absent from every branch (`attribution_spine.py`, `node_variance.py`, sweeps) | `Graph.descendants`/`cone`, `phi_game`, `verifier_ledger`, `node_flip_rate`. | `graph`, `hybrid`, `variance` |
| 17 | Dilutions are counted, not classified. | Paper Table 2 (counts only) | `classify_dilution`, `audit_runs`, `audit-dyndag` CLI. | `audit`, `adapters.dyndag` |

### 4.2 INTACT behaviour → jepadag adapter fix

| INTACT behaviour | Evidence | jepadag fix |
|---|---|---|
| Direct's imagination pairs earlier latents with their *incoming* action from plan step 1 on, and drops a₁ from step 2 on. Training and `JEPA.rollout` (the `get_cost` verifier) pair each latent with its *outgoing* action. | `jepa.py:166-183` (`rollout_one_step`), called by `get_action` (`jepa.py:195-276`); training at `train.py:213-222`; `rollout` at `jepa.py:278-315` | `aligned_direct_plan` (same actor calls, outgoing pairing), `context_pairing`, test I3, `experiments.pairing_gap`. |
| Direct stores a batch-mean diagnostic on the model. | `jepa.py:268` (`self.last_direct_diagnostics`) | Per-environment `DirectDiagnostics` are returned and never stored (test I2). |
| Guarded A's generator is seeded from the eval seed and persists across solves and environments. | `abcd_solvers.py:156`, `config/eval/solver/guarded_a.yaml:9` | Noise for candidate pools comes from `ctx.rng(("plan_noise", material))`, keyed per node. |
| Batched scoring: an energy can depend on which other candidates share the call. | Guarded A scores each round's candidates in one `get_cost` call (`abcd_solvers.py:68-72`, called at `:165`) | `per_env_energy` scores one candidate per call by default; batching needs `batched=True`. |
| AdaLN-Zero initialization makes a fresh predictor ignore actions, so alignment tests would pass vacuously. | `module.py:101-102` | `tiny_intact` perturbs the modulation weights *and* biases. |
| No test executes `get_action`, `rollout_one_step` or `get_cost`. | INTACT `tests/` (explainer §1.9 item 4) | `jepadag/tests/test_intact_direct.py` executes all three. |
| A checkpoint or configuration change is invisible to a cache key. | — | `checkpoint_fingerprint` and `model_config_digest` are in every activity fingerprint, so a changed `predict_residual`, `intent_mode` or head split refuses under pin. |

---

## 5. API tour

Every snippet below was executed from the repository root as `PYTHONPATH=. python3 snippet.py`:
system Python 3.13 for the standard-library snippets, and the torch 2.15 CPU venv for the INTACT
ones. The output shown is the real output.

### 5.1 Canonical serialization and the hash chain (J0, J1)

```python
import os, sqlite3, tempfile
from fractions import Fraction
from jepadag import canonical_dumps, roundtrip, SerializationError, SQLiteLog, ChainError

print(canonical_dumps({"b": 0.1, "a": [1, Fraction(1, 3)]}))
assert roundtrip(0.1) == 0.1 and roundtrip(-0.0).hex() == (-0.0).hex()   # exact floats
for bad in (float("nan"), object()):
    try:
        canonical_dumps({"x": bad})
    except SerializationError:
        print("refused:", type(bad).__name__)

path = os.path.join(tempfile.mkdtemp(), "run.db")
log = SQLiteLog(path)
for i in range(3):
    log.append("r1", "ext:demo", None, {"i": i})
print("digest ok:", log.verify_chain("r1") == log.digest("r1"))
db = sqlite3.connect(path)                      # tamper with the middle event
db.execute("UPDATE jepadag_events SET payload = ? WHERE run_id = 'r1' AND seq = 1", ('{"i":99}',))
db.commit()
try:
    log.verify_chain("r1")
except ChainError as exc:
    print("ChainError:", exc)
```
```
{"a":[1,{"__codec__":"fraction","d":3,"n":1}],"b":0.1}
refused: float
refused: object
digest ok: True
ChainError: event 1 (ext:demo None): hash mismatch (content altered)
```

### 5.2 Runner, activities, retries and an exact counterfactual (J2–J5)

An executor is `executor(ctx) -> dict`. Its only nondeterministic steps go through `ctx.record`.

```python
from jepadag import MemoryLog, Runner, NodeSpec, EventType, verify_run

calls = {"llm": 0}

def solver(ctx):                       # executor(ctx) -> dict
    def call():                        # the only nondeterministic step: recorded once
        calls["llm"] += 1
        return {"text": f"answer-{ctx.params['i']}"}
    out = ctx.record("llm", {"prompt": "2+2?", "i": ctx.params["i"]}, call, cost=0.01)
    if ctx.params["i"] == 10 and ctx.attempt == 1:
        raise RuntimeError("transient failure after the call")   # retried; the call replays
    return {"final_answer": out["text"]}

def join(ctx):                         # pure: a function of its inputs only
    return {"answers": [o["final_answer"] for o in ctx.inputs.values()]}

log = MemoryLog()
runner = Runner(log, {"solver": solver, "join": join})
specs = [NodeSpec(f"solver_{i}", "solver", params={"i": i}) for i in (10, 2)]
specs.append(NodeSpec("join", "join", inputs=("solver_2", "solver_10")))
res = runner.run(specs)
print(res.status, res.replay.ok, res.terminal_id, res.terminal_output)
print("dispatch:", [e.node_id for e in log.read(res.run_id) if e.type == EventType.NODE_STARTED])
print("fresh:", dict(res.calls.fresh), "replayed:", dict(res.calls.replayed), "llm calls:", calls["llm"])
print("offline verify:", verify_run(log, res.run_id).ok)

cf = runner.counterfactual(res.run_id, resample=("solver_2.g0",))
print("cone:", sorted(cf.cone))
print("fresh:", dict(cf.calls.fresh), "pinned:", dict(cf.calls.pinned), "llm calls:", calls["llm"])
```
```
completed True join.g1 {'answers': ['answer-2', 'answer-10']}
dispatch: ['solver_2.g0', 'solver_10.g0', 'solver_10.g0', 'join.g1']
fresh: {'solver_2.g0': 1, 'solver_10.g0': 1} replayed: {'solver_10.g0': 1} llm calls: 2
offline verify: True
cone: ['join.g1', 'solver_2.g0']
fresh: {'solver_2.g0': 1} pinned: {'solver_10.g0': 1} llm calls: 3
```

What this shows:
- The specs were declared as (10, 2), but dispatch is natural order.
- The retry replayed the recorded call for free.
- The counterfactual re-executed only the cone {`solver_2.g0`, `join.g1`}.
- `solver_10.g0` was reproduced from its pin with no fresh call.

`Runner.counterfactual` also accepts `remove=`, `replace_outputs=` (do(X = x)) and
`replace_executors=`, plus `pinned_mode="copy"` and `reuse_unchanged=True`.

### 5.3 Selectors and exact attribution (J6)

```python
from jepadag import (Candidate, MajorityVote, EnergyAnchored, SelectorRegistry,
                     game_from_selector, argmin_closed_form, rank_game, verifier_player_game)

def cands(answers, energy=None):
    return [Candidate(f"b{i}", {"answer": a, **({"energy": energy[a]} if energy else {})})
            for i, a in enumerate(answers)]

mv = MajorityVote(key="answer")                        # score_field=None: never reads scores
sel = mv.select(cands([5, 5, 13, 13, 7]))
print(sel.winner, sel.decided_by_tie, sel.basis["tied"])    # 2-2 tie decided by order
print(mv.select(cands([13, 13, 5, 5, 7])).winner)           # same multiset, relabelled
print(mv.identity[:16], mv.params)

game = game_from_selector(cands([17, 17, 17, 42, 42]), mv, gold=42)
print([str(v) for v in game.shapley().values()], game.axioms()["efficiency"])

print([str(v) for v in argmin_closed_form([0, 1, 0, 1])],
      argmin_closed_form([0, 1, 0, 1]) == list(rank_game([0, 1, 0, 1]).shapley().values()))

anch = EnergyAnchored(key="answer", margin=0.5)
pool = [Candidate("a", {"answer": 5, "energy": 0.9, "anchor": True}), Candidate("b", {"answer": 13, "energy": 0.4})]
print(anch.select(pool).winner, anch.select(pool).basis["overridden"])   # 0.4 < 0.9-0.5 is False

res = verifier_player_game(cands([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}),
                           with_v=anch, without_v=mv, gold=13)
print({p: str(v) for p, v in res["shapley"].items()}, "delta_v =", res["delta_v"], res["fallback_keys"])

reg = SelectorRegistry([anch])
print(reg.get(anch.identity) is anch)
```
```
5 True ['5', '13']
13
644a0f6ecdd2eca6 {'key': 'answer', 'norm': None, 'tie_break': 'lowest_order', 'score_field': None}
['-1/5', '-1/5', '-1/5', '3/10', '3/10'] True
['-7/12', '5/12', '-1/12', '1/4'] True
5 False
{'b0': '-3/20', 'b1': '-3/20', 'b2': '13/30', 'b3': '13/30', 'b4': '0', 'V': '13/30'} delta_v = 1 ['answer']
True
```

### 5.4 Dilution audit

```python
from jepadag import classify_dilution, audit_runs, numeric_judge

for answers, gold in [([5, 5, 13, 13, 7], 13),          # paper's qwen2.5 hero: 2*-2-1 tie
                      (["A", "G", "X", None, None], "G"),  # math2: 3 of 5 valid, 1*-1-1 tie
                      ([17, 17, 17, 42, 42], 42),          # strict wrong plurality
                      (["18.9", "18.90", "7", "7", "x"], "18.9")]:
    d = classify_dilution(answers, gold, judge_equiv=numeric_judge)
    print(f"{str(answers):34} {d.kind:22} gold={d.gold_count} wrong={d.max_wrong_count} "
          f"valid={d.n_valid} p_relabel={d.p_correct_under_relabel}")

s = audit_runs([([5, 5, 13, 13, 7], 13), ([17, 17, 17, 42, 42], 42), ([42, 42, 42, 17, 9], 42)])
print({k: s[k] for k in ("runs", "dilutions", "tie_break", "strict_plurality", "tie_share",
                         "expected_rescued_under_relabel")})
```
```
[5, 5, 13, 13, 7]                  tie_break              gold=2 wrong=2 valid=5 p_relabel=1/2
['A', 'G', 'X', None, None]        tie_break              gold=1 wrong=1 valid=3 p_relabel=1/3
[17, 17, 17, 42, 42]               strict_plurality       gold=2 wrong=3 valid=5 p_relabel=0
['18.9', '18.90', '7', '7', 'x']   normalization_artifact gold=1 wrong=2 valid=5 p_relabel=0
{'runs': 3, 'dilutions': 2, 'tie_break': 1, 'strict_plurality': 1, 'tie_share': Fraction(1, 2), 'expected_rescued_under_relabel': Fraction(1, 2)}
```

`p_correct_under_relabel` is the exact fraction of distinct orderings of the valid answers under
which the merge would have been correct. It is computed by enumeration.

### 5.5 An S1/S2 hybrid run (J6, J7), end to end

```python
from jepadag import (MemoryLog, Runner, ProposerExecutor, VerifierExecutor, PhiExecutor,
                     ValidityFilter, EnergyAnchored, MajorityVote, SelectorRegistry, build_s1s2,
                     reevaluate_phi, phi_game, verifier_ledger, node_flip_rate)

plans = [5, 5, 13, 13, 7]                     # S1 proposals (planted); gold is 13
energy = {5: 0.9, 13: 0.2, 7: 0.8}            # S2 energies (planted)
selector = EnergyAnchored(margin=0.5)         # anchor = prop_00; override iff E_alt < E_anchor - 0.5
phi = PhiExecutor(selector, ValidityFilter(finite_fields=("energy",)))
registry = {
    "prop": ProposerExecutor(lambda req: plans[req["params"]["index"]], cost=0.001),
    "wm": VerifierExecutor(lambda req: energy[req["plan"]], checkpoint="sha256:demo-ckpt"),
    "phi": phi,
}
log = MemoryLog()
runner = Runner(log, registry)
src = runner.run(build_s1s2(5, proposer_kind="prop", verifier_kind="wm", selector=phi))
print(src.status, src.replay.ok, src.terminal_id, "->", src.terminal_output["final_answer"])
print("phi basis:", {k: src.terminal_output["phi"]["basis"][k]
                     for k in ("anchor", "best_alternative", "overridden", "decided_by_tie")})

reg = SelectorRegistry([selector])
print("offline re-eval of {wm_00, wm_02}:",
      reevaluate_phi(log, src.run_id, "phi.g2", ["wm_00.g1", "wm_02.g1"], reg).winner)
rep = phi_game(log, src.run_id, "phi.g2", gold=13, registry=reg).report()
print("proposer Shapley:", [str(v) for v in rep["shapley"].values()], "n_valid", rep["n_valid"])
led = verifier_ledger(log, src.run_id, "phi.g2", 13, MajorityVote(), registry=reg)
print("ledger:", led["verdict"], "delta_V =", led["delta_v"], "phi_V =", led["phi_v"],
      "fallback sees", led["fallback_keys"])

rate, fresh, _ = node_flip_rate(runner, src.run_id, "wm_02.g1", 4)
print("verifier flip rate:", rate, "fresh calls:", fresh)
rate, fresh, _ = node_flip_rate(runner, src.run_id, "phi.g2", 4)
print("phi flip rate:", rate, "fresh calls:", fresh)
```
```
completed True phi.g2 -> 13
phi basis: {'anchor': 'wm_00.g1', 'best_alternative': 'wm_02.g1', 'overridden': True, 'decided_by_tie': False}
offline re-eval of {wm_00, wm_02}: 13
proposer Shapley: ['0', '0', '1/2', '1/2', '0'] n_valid 5
ledger: rescued delta_V = 1 phi_V = 13/30 fallback sees ['anchor', 'final_answer']
verifier flip rate: 0 fresh calls: 4
phi flip rate: 0 fresh calls: 0
```

How to read this:
- `build_s1s2` writes `prop_00..prop_04` (generation 0), one verifier per lineage
  `wm_00..wm_04` (generation 1), and `phi.g2`.
- The proposer vector is over the *anchored energy merge*: a coalition is correct iff it
  contains `wm_02` or `wm_03`.
- The ledger's verifier game uses the declared fallback `MajorityVote()` over outputs stripped
  of `energy`/`score`. That reproduces the explainer's T2.5 value φ_V = 13/30.
- Resampling the deterministic verifier four times costs 4 fresh verifier calls and never flips
  the outcome. Resampling the pure φ costs nothing.

### 5.6 The DYNDAG audit CLI

See section 7 for a full walkthrough against a synthetic store in DYNDAG's schema.

```
python3 -m jepadag audit-dyndag STORE --gold GOLD.json [--norm none|strip|casefold|numeric] [--judge none|numeric] [--json]
```

### 5.7 The INTACT adapter (torch)

```python
import torch
from jepadag.adapters.intact import (tiny_intact, tiny_info, legacy_direct_plan, aligned_direct_plan,
                                     per_env_energy, sdpa_context, context_pairing,
                                     checkpoint_fingerprint)
from jepadag import roundtrip

for row in context_pairing("legacy", horizon=3, history_size=3):
    print("legacy ", row)
for row in context_pairing("aligned", horizon=3, history_size=3):
    print("aligned", row)

model = tiny_intact(3)                       # real ARPredictor/Embedder/IntentActionActor/JEPA, eval mode
info = tiny_info(103, batch=2)               # pixels [2,1,...], goal [2,1,...], action history [2,1,4]
with sdpa_context("math"):
    legacy, dl = legacy_direct_plan(model, info, 5)
    aligned, da = aligned_direct_plan(model, info, 5)
    assert torch.equal(legacy, model.get_action(dict(info), 5))   # legacy == get_action, bit for bit
    e_legacy = per_env_energy(model, info, legacy)                 # get_cost, one candidate per call
    e_aligned = per_env_energy(model, info, aligned)
for name, diag, energy in (("legacy", dl, e_legacy), ("aligned", da, e_aligned)):
    rel = [abs(s - float(e)) / float(e) for s, e in zip(diag.terminal_sq_error, energy)]
    print(f"{name:8} imagined err^2 vs get_cost, relative gap per env: {[f'{r:.1e}' for r in rel]}")
print("plans differ:", not torch.equal(legacy, aligned),
      "| codec round trip exact:", torch.equal(roundtrip(aligned), aligned),
      "| ckpt", checkpoint_fingerprint(model)[:12])
```
```
legacy  [('z_t', 'a0')]
legacy  [('z_t', 'h-1'), ('zhat1', 'a1')]
legacy  [('z_t', 'h-1'), ('zhat1', 'a0'), ('zhat2', 'a2')]
aligned [('z_t', 'a0')]
aligned [('z_t', 'a0'), ('zhat1', 'a1')]
aligned [('z_t', 'a0'), ('zhat1', 'a1'), ('zhat2', 'a2')]
legacy   imagined err^2 vs get_cost, relative gap per env: ['9.7e-03', '1.0e-02']
aligned  imagined err^2 vs get_cost, relative gap per env: ['3.2e-07', '2.6e-07']
plans differ: True | codec round trip exact: True | ckpt ef398c8703f5
```

The INTACT executors in a recorded run, merged by Guarded A's rule:

```python
from jepadag import MemoryLog, Runner, NodeSpec, PhiExecutor, ValidityFilter, verify_run
from jepadag.adapters.intact import (tiny_intact, tiny_info, IntactProposerExecutor,
                                     IntactVerifierExecutor, GuardedSelect)

model, info = tiny_intact(0), tiny_info(50, batch=1)
proposer = IntactProposerExecutor(model, horizon=4)           # aligned imagination by default
verifier = IntactVerifierExecutor(model)                      # get_cost, batch 1
phi = PhiExecutor(GuardedSelect(), ValidityFilter(finite_fields=("energy",)))
runner = Runner(MemoryLog(), {"prop": proposer, "wm": verifier, "phi": phi}, run_seed=7)
K = 3
specs = [NodeSpec(f"prop_{i:02d}", "prop", params={"info": info, "anchor": i == 0,
                  "noise_std": 0.0 if i == 0 else 0.3, "noise_material": f"m{i}"}) for i in range(K)]
specs += [NodeSpec(f"wm_{i:02d}", "wm", inputs=(f"prop_{i:02d}",), params={"info": info}) for i in range(K)]
specs.append(NodeSpec("phi", "phi", inputs=tuple(f"wm_{i:02d}" for i in range(K)),
                      params=phi.node_params, allow_failed_inputs=True))
res = runner.run(specs)
basis = res.terminal_output["phi"]["basis"]
print(res.status, res.replay.ok, "model calls:", proposer.model_calls, verifier.model_calls)
print("energies:", {k: round(v, 4) for k, v in basis["energies"].items()})
print("anchor:", basis["anchor"], "chosen:", res.terminal_output["selected_from"], "overridden:", basis["overridden"])
print("offline verify:", verify_run(runner.log, res.run_id).ok)

cf = runner.counterfactual(res.run_id, remove=("prop_01.g0",))
print("after removing prop_01: fresh model calls", cf.calls.total_fresh,
      "| excluded:", cf.terminal_output["phi"]["validity"]["excluded"])
```
```
completed True model calls: 3 3
energies: {'wm_00.g1': 2.5053, 'wm_01.g1': 2.5326, 'wm_02.g1': 2.5642}
anchor: wm_00.g1 chosen: wm_00.g1 overridden: False
offline verify: True
after removing prop_01: fresh model calls 0 | excluded: {'wm_01.g1': 'removed'}
```

Removing a proposer re-executes only its lineage. Here the removed node's verifier is *blocked*
and reaches φ with the root-cause reason `"removed"`, so the counterfactual makes zero model
calls.

---

## 6. How to attribute an S1/S2 run

### 6.1 Build the graph so that attribution stays exact

1. **One verifier per lineage.** `build_s1s2(k, ..., per_lineage=True)` (the default) wires
   `wm_i` to `prop_i` only, so desc(`prop_i`) = {`wm_i`, `phi`}. Removing or resampling a
   proposal re-executes only its own verifier.
   - `per_lineage=False` reproduces a batched verifier's dependency structure. Every verifier
     then descends from every proposal (tested in
     `test_build_s1s2_batched_dependency_structure_widens_the_cone`), and attribution leaves
     the exact regime unless batch invariance is shown.
2. **Record S2 as an activity with a checkpoint fingerprint.** `VerifierExecutor(energy_fn,
   checkpoint=sha)` or `IntactVerifierExecutor(model)` does this. A changed checkpoint under a
   pin refuses instead of silently re-scoring (T2.7). A non-finite energy is a `TerminalError`,
   is never retried, and records nothing.
3. **Put the energy in φ's inputs and make φ pure.** `PhiExecutor(selector, ValidityFilter(...),
   min_valid=...)`, declared with `allow_failed_inputs=True` and `params=phi.node_params`.
   `build_s1s2` does both. The φ output logs:
   - the selector descriptor (name, params, version, identity, tie-break);
   - the basis (ordered candidate ids, votes or energies, `decided_by_tie`, `anchor`,
     `overridden`);
   - the validity report (`valid`, `excluded` with reasons, `n_valid`, `n_excluded`).
4. **Never let S2 write `score`** unless you intend a b0 merge. `VerifierExecutor(score_field=...)`
   exists only to reproduce the leak.

### 6.2 The two exact games, both at zero model calls

**Proposer game** (`phi_game(log, run_id, phi_id, gold, value="corr"|"ans", registry=...)`):
- The players are φ's **valid** contributors. v(∅) = 0, and v(S) = 1[π(S) correct], where π is
  the logged selector resolved by identity and re-evaluated over S.
- `value="ans"` uses v(S) = 1[winner(S) = winner(N)].
- A coalition below the quorum has value 0.
- `game.report()` returns the exact Shapley vector, LOO, the three axioms (efficiency, symmetry
  *in axiom form*, null player) and the selection effect (`n_valid`, `n_excluded`, `excluded`).

**Verifier game** (`verifier_ledger(log, run_id, phi_id, gold, fallback_selector, strip_fields=("energy", "score"))`):
- The players are the valid contributors plus `V`.
- With V in the coalition, the merge is the logged selector over the recorded outputs. Without
  V, it is the **declared fallback** over the outputs **stripped** of `strip_fields`. A
  fallback that needs a stripped field fails closed.
- The ledger returns:
  - **Δ_V = v(N) − v(N∖{V}) ∈ {−1, 0, +1}.** This is 1[merge with S2 correct] −
    1[fallback merge correct]. `verdict` is `"rescued"` (+1, S2 turned a dilution into a
    rescue), `"broke"` (−1, S2 broke a correct merge) or `"neutral"`.
  - **φ_V**, the verifier's exact Shapley share, and `loo_v`.
  - The full proposer vector in the presence of V.
  - `fallback` (descriptor), `strip_fields` and `fallback_keys` (what the fallback could see).

**Always report the fallback and the stripped fields with φ_V**, because both change it. The
planted T2.5 case (plans `[5, 5, 13, 13, 7]`, gold 13, E = {5: .9, 13: .2, 7: .8}, margin 0.5)
shows how much:

| Verifier-absent coalitions see | Proposers b0..b4 | φ_V | Δ_V |
|---|---|---|---|
| no energies and no scores (clean; default stripping) | [−3/20, −3/20, 13/30, 13/30, 0] | **13/30** | +1 |
| `score = −E` read by a score-using majority (leaky) | [−1/15, −1/15, 31/60, 31/60, 0] | **1/10** | 0 |

T2.6 is the verifier failure case (plans `[13, 13, 13, 5, 7]`, gold 13, E = {13: .8, 5: .5,
7: .1}, margin 0.5). The clean game gives proposers [3/10, 3/10, 3/10, 0, −9/20], **φ_V = −9/20**
and Δ_V = −1. Blame is shared exactly between the out-of-distribution proposal (b4) and the
verifier. The control (E[13] = 0.3, so the anchor survives because 0.1 < 0.3 − 0.5 is false)
gives [1/3, 1/3, 1/3, 0, 0] and φ_V = 0. All of these are asserted in
`test_pure_attribution.py`, and through the log in `test_hybrid_attribution.py`.

### 6.3 The argmin closed form

Under an argmin-energy merge (`ArgminEnergy`, the explainer's φ variant b1; not a DYNDAG policy), order the branches by energy
(rank 1 = lowest) and let c_r = 1[the rank-r branch is correct]. Then

> φ₍ᵣ₎ = c_r / r − Σ_{j>r} c_j / (j(j−1)),  with Σ_r φ₍ᵣ₎ = c₁ = v(N).

`argmin_closed_form(c)` computes it in O(K). `rank_game(c).shapley()` is the brute force, and the
selftest checks the two agree for all 126 vectors c ∈ {0,1}^K with K ≤ 6. `phi_game` over a
stored `ArgminEnergy` φ matches the closed form (`test_phi_game_under_argmin_matches_the_closed_form`).

**How to read it:**
- It depends only on ranks and correctness, so vote-splitting dilution cannot occur.
- With exactly one correct branch, at rank r: that branch gets 1/r, each better-ranked wrong
  branch gets −1/(r(r−1)), and everything ranked below it is a null player.
- The negative mass lands exactly on the over-ranked wrong branches, so the Shapley vector is a
  per-run audit of verifier mis-ranking.
- Under majority, negative mass lands on the wrong *plurality* instead.
- Always report the basis (votes or energies) next to the vector: at K = 3 with distinct
  answers the two signatures coincide numerically.

The verifier as a player under argmin, with the explicit rankings asserted in
`test_argmin_verifier_games_with_explicit_rankings`:

| Case (gold) | Energy ranking, best first | Proposers | φ_V |
|---|---|---|---|
| Dilution `[17,17,17,42,42]` (42) | b3, b4, b0, b1, b2 | [−1/10, −1/10, −1/10, 23/60, 23/60] | **+8/15** |
| same | b3, b0, b1, b2, b4 | [−7/60, −7/60, −7/60, 7/10, 1/4] | +2/5 |
| Vote correct `[42,42,42,17,9]` (42), verifier over-ranks the 17 | b3, b0, b1, b2, b4 | [3/10, 3/10, 3/10, −9/20, 0] | **−9/20** |

### 6.4 What to report for every S1/S2 run

- Δ_V, φ_V, `loo_v`; the fallback descriptor, `strip_fields` and `fallback_keys`.
- The proposer Shapley vector, with the φ basis (votes or energies, `decided_by_tie`, `anchor`,
  `overridden`).
- The selector identity, `n_valid`, `n_excluded` and the exclusion reasons.
- The **override rate**: the share of runs with `overridden == True`.
- For variance: `node_flip_rate(runner, run_id, node_id, S)` per node. `localize=True` is the
  default; `S` and `seeds` should be stated.
- For a verifier swap in the deterministic-model regime:
  `runner.counterfactual(run_id, replace_executors={"wm_02.g1": other_verifier})`. This pins
  every proposal and re-runs only the swapped verifiers and φ.

---

## 7. How to audit a DYNDAG store

`audit-dyndag` reads a DYNDAG SQLite event store **read-only** and without importing DYNDAG. For
each run it does the following:
1. Takes the terminal φ: the goal-satisfying φ, else the last completed φ.
2. Rebuilds the φ's candidates **in the order DYNDAG's merge saw them**. This is the logged
   `phi.candidates`, which is in lexicographic id order.
3. Rebuilds the merge policy as a jepadag selector. Supported policies are `majority_vote`,
   `confidence_weighted_vote` and `greedy_anchored_select` (with its logged margin).
4. Reads `problem_id` from the GOAL payload.
5. Classifies the run with `classify_dilution` against `gold[problem_id]`.

The recomputed merge is checked against the logged `selected_from`, and any disagreement is
reported (`consistent == no`), never hidden. DYNDAG does not log `norm`, and it sums scores in
floating point where jepadag sums exactly.

The walkthrough below was executed as shown. The store is synthetic, written in DYNDAG's exact
schema by the test fixture `jepadag/tests/_dyndag_fixtures.py`, which re-implements DYNDAG's
merge policies from `dyndag/phi.py` without importing it.

```bash
export PYTHONPATH=$PWD            # from the repository root
cd "$(mktemp -d)"
python3 - <<'EOF'
# A synthetic store in DYNDAG's exact schema, written by the test fixture (DYNDAG is never imported).
import json
from jepadag.tests._dyndag_fixtures import DyndagStoreWriter, FOUR_RUNS
w = DyndagStoreWriter("dyndag.db")
for run_id, (pid, answers, _) in FOUR_RUNS.items():   # tie, strict, clean, normalization artifact
    w.sc_run(run_id, pid, answers)
w.close()
json.dump({str(pid): g for pid, _, g in FOUR_RUNS.values()}, open("gold.json", "w"))
EOF
python3 -m jepadag audit-dyndag dyndag.db --gold gold.json --judge numeric
```
```
run_id       problem  K  answers             gold  merged  kind                    p_relabel  consistent
run-tie      0        5  [5,5,13,13,7]       13    5       tie_break               1/2        yes
run-strict   1        5  [17,17,17,42,42]    42    17      strict_plurality        0          yes
run-clean    2        5  [42,42,42,17,9]     42    42      none                    1          yes
run-normart  3        5  [18.9,18.90,7,7,x]  18.9  7       normalization_artifact  0          yes

store dyndag.db: 4 run(s), 4 audited, 0 skipped, 0 inconsistent with the log
dilutions 3: tie_break 1, strict_plurality 1, normalization_artifact 1, policy_override 0; none 1; tie_share 1/3; expected rescued under relabel 1/2
```

**Inputs and options:**
- `GOLD.json` maps `problem_id` (as a string key) to the gold answer.
- `--norm` applies a jepadag normalizer in the rebuilt merge. The default `none` matches
  DYNDAG's default `majority_vote`.
- `--judge numeric` decides correctness with `numeric_judge`, a strict reference judge: equality
  after whitespace stripping, or exact decimal equality, so `"18.9" == "18.90"` and
  `"1,024" == "1024"`. It also enables the `normalization_artifact` check.
- For a real MATH audit, pass your benchmark's own equivalence through the Python API:
  `jepadag.adapters.dyndag.audit_dyndag_store(path, gold, judge=is_equiv)`.
- `--json` prints the rows and summary as JSON.
- Exit status is 0 on success and 1 if the store or gold file is unreadable.

**Kinds:**
- `tie_break`: gold's count equals the largest wrong count.
- `strict_plurality`: a wrong answer strictly out-voted gold.
- `normalization_artifact`: a judge-consistent regrouping would have made the merge correct.
- `policy_override`: gold strictly out-voted every wrong answer but a non-voting rule chose
  wrong. Plain majority vote never produces it.

**Skipped runs** carry a reason code: `no_problem_id`, `problem_id_conflict`, `no_gold`,
`no_completed_phi`, `unsupported_policy`, `no_candidates`, `candidate_not_completed`,
`malformed_candidate` or `too_many_orderings`.

---

## 8. The INTACT adapter and aligned imagination

### 8.1 The pairing question

Training pairs each latent `emb[i]` with `action[i]`, the action taken **from** frame i
(`train.py:213-222`). `JEPA.rollout`, the path `get_cost` scores, does the same.

At evaluation, `info["action"]` is the **incoming** history block, which the actor correctly
consumes as a_{t−1}. `rollout_one_step` (`jepa.py:166-183`) overwrites only the **last** slot of
the action context. With one observed frame and predictor context 3, this table is produced by
`context_pairing`:

| Predictor call | legacy (`get_action`) | aligned (training / `rollout`) |
|---|---|---|
| step 0 | (z_t, a0) | (z_t, a0) |
| step 1 | (z_t, **h-1**) (zhat1, a1) | (z_t, a0) (zhat1, a1) |
| step 2 | (z_t, **h-1**) (zhat1, **a0**) (zhat2, a2) | (z_t, a0) (zhat1, a1) (zhat2, a2) |

So, inside INTACT, S1's imagination and S2's scoring use different forward semantics.

### 8.2 What the adapter provides

**The two Direct planners.**
- `legacy_direct_plan(model, info, horizon, *, prefix_actions=None)` performs exactly
  `get_action`'s operations in the same order, so its plan is `torch.equal` to `get_action`'s
  (tested for horizons 1, 2 and 5, both intent modes, and with prefixes). It returns
  per-environment `DirectDiagnostics` instead of writing `last_direct_diagnostics`.
- `aligned_direct_plan(...)` makes the **same actor calls**: the same
  `goal_intent(z, z_goal, horizon − step)`, and the same previous-action semantics. Only the
  predictor context differs: each latent is paired with its outgoing action.
- With one observed frame, aligned `terminal_sq_error` equals `get_cost(plan)` up to float32
  rounding. With `prefix_actions` it equals `get_cost(cat(prefix, plan))`.
- Both planners require eval mode, run under `inference_mode`, and never mutate the model.

**Scoring and fingerprints.**
- `per_env_energy(model, info, plans, *, batched=False)` computes `get_cost` with one candidate
  per call by default. A non-finite energy raises `FloatingPointError`. More than one observed
  frame is refused unless `allow_multi_frame=True`, because `get_cost` reads the first T
  candidate actions as the outgoing actions of the T observed frames.
- `checkpoint_fingerprint(model)` is a sha256 over the `state_dict` in sorted key order.
- `model_config_digest(model)` covers the module classes, their scalar configuration and the
  model source. `intact_fingerprint` combines both with the device, dtype, SDPA backend and
  batch shape. Every INTACT activity carries it.

**Executors and the merge rule.**
- `IntactProposerExecutor` records `"intact.direct_plan"` and `IntactVerifierExecutor` records
  `"intact.energy"`, both via `ctx.record`.
- Deterministic contract violations fail the node terminally and are never retried:
  `bad_inputs`, `model_not_eval` and `bad_params` *before* any model call (`bad_inputs` also
  when INTACT rejects its inputs while scoring); `non_finite_energy` after the scoring call,
  with nothing recorded.
- Candidate-pool noise is keyed by `ctx.rng`.
- `GuardedSelect` is Guarded A's merge rule as a φ selector: `EnergyAnchored(margin=0)`, under
  its own name `intact_guarded_select`, keyed on `plan_sha256`. It is never worse than the
  anchor in energy, and ties keep the anchor.

**Test models.**
- `tiny_intact(seed)` builds a CPU model from INTACT's **real** `module.ARPredictor`,
  `module.Embedder`, `module.IntentActionActor`, `module.MLP` and `jepa.JEPA`, plus a linear
  stand-in encoder.
- The AdaLN modulation weights and biases are perturbed. The zero init at `module.py:101-102`
  would otherwise make the predictor ignore actions, and every alignment test would pass
  vacuously.

### 8.3 What is measured (mechanism, not effect size)

Test I3 (`test_intact_direct.py`) uses model seed 3, observation seed 103, horizon 5:
- **Aligned:** terminal error² agrees with `get_cost` to ≤ 1e-5 relative (observed ≤ 3.2e-7).
- **Legacy:** it differs by ≥ 1e-3 relative (observed ≈ 1e-2).
- The aligned agreement holds for 5 seeds × horizons 1..5.
- At horizons 1 and 2 the two plans are bitwise equal, even though the horizon-2 terminal
  latents already differ. They differ from step 2 on at horizon 5.

`python -m jepadag.experiments.pairing_gap` repeats the measurement over 20 random models. Its
full table is in [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md#q1). The summary:
- the legacy relative energy gap has a median of 3.8e-3 to 8.3e-3 for H = 2..5;
- the aligned relative energy gap stays ≤ 5.2e-7 and the aligned latent gap ≤ 6.1e-7
  everywhere;
- plans differ in 100% of environments for H ≥ 3.

These are **random untrained** models. The magnitudes characterise the two semantics; they say
nothing about trained checkpoints.

---

## 9. Test map

Run with `cd /home/user/JEPA && <venv>/bin/python -m pytest -q jepadag/tests`: 477 passed. With
system `python3`, the torch-dependent tests skip via `pytest.importorskip`: 355 passed, 7 skipped.

| Invariant or claim | Certifying tests (file :: test) |
|---|---|
| J0 tamper detection | `test_core_log` :: `test_verify_events_detects_every_kind_of_tampering`, `test_sqlite_tampering_is_detected`, `test_sqlite_swapped_rows_are_detected`; `test_core_regressions` :: `test_tail_truncation_is_caught_by_expected_digest_and_load_run_memory`, `..._sqlite` |
| J0 pure fold | `test_core_graph` :: `test_replay_reconstructs_identical_hashes`, `test_incremental_readiness_matches_brute_force_on_every_prefix`; `test_core_runner` :: `test_identical_runs_have_identical_digests_and_deterministic_ids` |
| J1 strict serialization | `test_core_canonical` :: `test_unknown_objects_raise_instead_of_being_stringified`, `test_floats_round_trip_bit_exactly`, `test_non_finite_floats_are_refused`, `test_reserved_codec_key_in_user_dict_is_refused`; `test_core_regressions` :: `test_forged_or_non_canonical_codec_envelopes_are_refused`, `test_integers_beyond_the_fixed_digit_bound_are_refused_at_encode_time` |
| J1 tensor codec (I8) | `test_intact_codec` :: `test_tensor_round_trip_is_bit_exact_for_every_dtype`, `test_special_float_values_survive_exactly`, `test_unsupported_tensors_are_refused_not_stringified`, `test_malformed_envelopes_fail_closed`; `test_intact_regressions` :: `test_tensor_envelope_base64_must_be_canonical` |
| J2 SSA, write-once, cycles, natural sort | `test_core_graph` :: `test_generation_rule_and_write_once_creation`, `test_completion_is_write_once`, `test_edges_that_do_not_climb_are_cycle_errors`, `test_natural_sort_orders_digit_runs_numerically`; `test_core_runner` :: `test_dispatch_order_is_natural_not_lexicographic`; `test_pure_selectors` / `test_hybrid_phi` :: `..._solver_2_before_solver_10` |
| J2 joins, no orphans (T1.12) | `test_core_runner` :: `test_refinement_lineages_and_join_at_quiescence_have_no_orphans`; `test_hybrid_replay` :: `test_t112_join_wires_every_lineage_final_contributor_no_orphans` |
| J3 fail-closed, retry vs terminal | `test_core_runner` :: `test_terminal_error_is_never_retried`, `test_retries_are_bounded`, `test_bad_results_fail_the_node_and_are_never_logged`, `test_failed_input_blocks_fail_closed_consumers_transitively`; `test_core_graph` :: `test_fold_enforces_fail_closed_dispatch` |
| J4 content addressing, free replay | `test_core_runner` :: `test_activity_keys_are_content_addresses_and_identical_requests_replay`, `test_transient_failure_is_retried_and_activities_replay_for_free`, `test_activities_are_scoped_per_node` |
| J4 pins, only the cone re-executes (T1.8) | `test_core_counterfactual` :: `test_t18_replay_mode_reexecutes_only_the_cone_and_bills_nothing_else`, `test_unpinned_activity_request_is_a_counterfactual_violation`, `test_counterfactual_of_a_counterfactual_chains_pins`; `test_hybrid_replay` :: `test_t18_curated_counterfactual_in_an_s1s2_graph` |
| J5 strict replay | `test_core_runner` :: `test_strict_replay_mismatch_raises`, `test_output_hash_catches_what_a_structural_hash_misses`, `test_offline_verification_and_reload_call_no_executor`; `test_core_regressions` :: `test_non_strict_run_with_failed_verification_reports_the_live_outputs` |
| J6 identity, resolve by identity | `test_pure_selectors` :: `test_identity_formula_and_sensitivity`, `test_registry_resolves_by_identity_and_refuses_mismatch`, `test_selector_from_spec_round_trip_and_refusals`; `test_hybrid_replay` :: `test_reevaluation_resolves_by_identity_and_refuses_mismatches`; `test_hybrid_phi` :: `test_phi_node_declaring_another_selector_is_refused_without_retry` |
| J7 validity filter, "3 of 5" → [−1/2, 1/2, 0] (T1.2) | `test_hybrid_phi` :: `test_math2_three_of_five_valid_gives_minus_half_half_zero`, `test_validity_filter_reasons_in_documented_order`; `test_hybrid_regressions` :: `test_three_of_five_with_timed_out_lineages_reports_timed_out`, `test_removed_proposer_reaches_the_phi_with_reason_removed` |
| J8 fingerprints, regimes, keyed RNG | `test_core_determinism` (all); `test_core_counterfactual` :: `test_changed_checkpoint_fingerprint_under_pin_refuses`, `test_hidden_executor_state_is_a_counterfactual_violation`, `test_keyed_rng_resample_reproduces_exactly`; `test_intact_regressions` :: `test_configuration_change_with_identical_weights_refuses_pinned_replay`, `test_head_split_with_identical_state_dict_has_a_different_fingerprint` |
| Planted Shapley vectors, LOO, relabel (T1.4, T1.5) | `test_pure_attribution` :: `test_planted_majority_shapley_exact_with_axioms`, `test_loo_certificate_and_label_sensitivity`, `test_relabelled_hero_majority_is_correct`, `test_same_answer_does_not_imply_axiom_symmetry` |
| Argmin closed form | `test_pure_attribution` :: `test_argmin_closed_form_equals_brute_force_for_all_binary_c`, `test_argmin_selector_game_matches_closed_form`; `test_hybrid_attribution` :: `test_phi_game_under_argmin_matches_the_closed_form` |
| Verifier as a player (T2.5, T2.6, 8/15) | `test_pure_attribution` :: `test_t25_clean_verifier_game`, `test_t25_leaky_verifier_game_two_ways`, `test_t26_verifier_failure_and_margin_control`, `test_dilution_rescue_ledger_8_15`, `test_argmin_verifier_games_with_explicit_rankings`; `test_hybrid_attribution` :: `test_t25_clean_verifier_player_through_the_log`, `test_t25_leaky_verifier_writing_score_is_visible_in_the_attribution`, `test_t26_verifier_failure_and_the_margin_control` |
| Help/hurt ledger identity | `test_pure_attribution` :: `test_net_identity_exact`, `test_help_hurt_outcomes` |
| Dilution audit | `test_pure_audit` :: `test_hero_2_2_1_is_a_tie_break_with_half_relabel_probability`, `test_math2_three_way_tie_one_third`, `test_strict_wrong_plurality_has_zero_relabel_probability`, `test_normalization_artifact_judge_consistent_grouping_repairs_the_merge`, `test_relabel_probability_matches_brute_force_and_closed_form`; `test_pure_regressions` (policy_override) |
| DYNDAG reader and CLI | `test_hybrid_dyndag` (all, incl. `test_reader_does_not_modify_the_store`, `test_lexicographic_candidate_order_is_reproduced_faithfully`); `test_hybrid_cli` (all) |
| T2.1 verifier recorded and replayed | `test_hybrid_replay` :: `test_t21a_...`, `test_t21b_...`, `test_t21c_...`; `test_intact_executors` :: `test_verifier_activity_replays_free_on_retry`, `test_s1_s2_run_records_every_model_call_once` |
| T2.3 φ purity over all 31 coalitions | `test_hybrid_replay` :: `test_t23_phi_purity_over_all_31_coalitions_with_exploding_executors`, `test_t23_reevaluation_agrees_with_counterfactual_removal`; `test_pure_selectors` :: `test_selectors_are_pure_on_every_subset` |
| T2.4 anchor preservation, never worse than the anchor | `test_hybrid_phi` :: `test_t24_*`; `test_pure_selectors` :: `test_energy_anchored_margin_boundary_is_strict_and_exact`, `test_energy_anchored_never_worse_than_anchor`; `test_intact_executors` :: `test_guarded_select_is_never_worse_than_the_anchor_on_random_pools`, `test_guarded_select_over_a_scored_pool_of_real_plans` |
| T2.7 fail-closed (NaN, checkpoint change under pin) | `test_hybrid_failclosed` :: `test_t27_*`; `test_intact_executors` :: `test_non_finite_energy_fails_the_node_without_retry`, `test_checkpoint_change_under_pin_refuses`; `test_intact_regressions` :: `test_executor_contract_violations_are_terminal_and_make_no_model_call` |
| T2.9 deterministic order | `test_hybrid_replay` :: `test_t29_execution_order_is_deterministic_and_independent_of_spec_order` (no parallel workers exist) |
| T1.9 / T2.10 flip rates | `test_hybrid_variance` :: `test_t19_majority_node_variance_is_positional_in_a_tie_regime`, `test_t210_deterministic_verifier_has_flip_rate_exactly_zero`, `test_t210_history_dependent_verifier_flips`, `test_t210_keyed_rng_verifier_has_flip_rate_zero_and_fresh_seeds_resample_it`, `test_t210_phi_resample_is_free_and_never_flips`; `test_hybrid_regressions` :: `test_deterministic_node_has_zero_flip_rate_despite_a_stochastic_descendant` |
| I1 Direct determinism | `test_intact_direct` :: `test_i1_direct_is_deterministic_under_math_sdpa`, `test_i1_fresh_instance_from_state_dict_reproduces_plans`, `test_i1_batch_position_invariance_is_measured_to_tolerance` |
| I2 pure function, history live, A-B-A | `test_intact_direct` :: `test_i2_history_slot_is_live`, `test_i2_plan_is_a_pure_function_with_aba_order`, `test_i2_diagnostics_are_returned_never_stored` |
| I3 imagination vs verifier | `test_intact_direct` :: `test_i3_legacy_terminal_error_differs_from_get_cost_by_a_clear_margin`, `test_i3_aligned_terminal_error_equals_get_cost`, `test_i3_aligned_terminal_latent_is_rollouts_terminal_latent`, `test_i3_aligned_agreement_holds_for_every_model_and_horizon`, `test_i3_explainer_sketch_single_environment` |
| legacy = `get_action` bit for bit | `test_intact_direct` :: `test_legacy_plan_is_get_action_bit_for_bit`, `test_legacy_prefix_actions_match_get_action` |
| Experiments | `test_intact_experiments` (pairing-gap separation; tie-share calibration, exact limits, Monte-Carlo agreement, exchangeable break probabilities, band pairing) |
| Stdlib-only core, lazy torch | `test_core_imports`, `test_pure_imports`, `test_hybrid_imports`, `test_core_determinism` :: `test_core_never_imports_torch_implicitly`, `test_intact_codec` :: `test_importing_the_adapter_does_not_import_torch` |

Per-file counts: core 163, pure 98, hybrid 83, intact 133.

---

## 10. Deviations from the design spec

Each deviation is deliberate, and each is covered by tests.

1. **A fifth dilution kind, `policy_override`.** It applies when gold strictly out-voted every
   wrong answer yet a non-voting selector chose a wrong one. The spec's four kinds cannot
   describe that case truthfully. It counts as a dilution, so the `tie_share` denominator is
   unchanged.
2. **`fingerprint()` includes torch details only with `include_torch=True`.** Including them
   whenever torch happened to be imported would make content addresses depend on import order.
   The INTACT adapter opts in.
3. **`PhiExecutor` always extends its filter with the selector's answer key.** With no filter,
   it uses `ValidityFilter(required_fields=(key,), timeout_field="timed_out")`. The
   `ValidityFilter` class defaults are those of the spec.
4. **Keyword-only extras beyond the spec signatures:**
   - `Runner.counterfactual(run_seed=, pinned_mode=, reuse_unchanged=)` and `RunResult.reused`;
   - `node_flip_rate(outcome=, pinned_mode=, seeds=, localize=True)`;
   - `load_run(expected_digest=, require_closed=)` and `verify_events(expected_digest=)`;
   - `canonical.MAX_INT_DIGITS` and the built-in `fraction` codec;
   - `intact.model_config_digest`, `context_pairing`, `rollout_terminal_latent`, the executor
     `noise_std`/`anchor` params and `model_calls` counters.
5. **INTACT adapter choices:**
   - `legacy_direct_plan` re-implements `get_action` instead of calling it, to avoid its side
     effect. Bitwise equality is tested.
   - Planning and scoring require eval mode.
   - `per_env_energy` refuses more than one observed frame unless asked.
   - `checkpoint_fingerprint` hashes keys in sorted order.
   - `GuardedSelect` has its own selector name and defaults to `key="plan_sha256"`.
6. **`tie_share_model` fits a per-model Beta difficulty spread κ** instead of a homogeneous p.
   A homogeneous p cannot reach deepseek's 1.13 mean distinct answers: its minimum feasible
   value is 1.62.

---

## 11. Limitations

**Execution.**
- **Sequential execution.** The runner dispatches one node at a time in a deterministic
  topological order. There are no worker pools or async executors. Throughput comes from the
  model calls, not the substrate.
- **Integrity, not authenticity.** The hash chain is unkeyed. A party able to rewrite a whole
  run can recompute a valid chain; it is detected only against a digest recorded elsewhere
  (`expected_digest=`).

**Exactness scope.**
- **Exact attribution covers pure merges.** Shapley over 2^n coalitions is capped at
  `MAX_PLAYERS = 20`. Attribution on upstream model nodes is in the controlled regime and
  needs resamples (`node_flip_rate`).
- **The deterministic-model regime is measured, not guaranteed.** `probe` compares canonical
  bytes on the hardware it runs on. Fingerprints fail closed on any change (a changed library
  version unpins everything); they do not prove equivalence. Bit-exactness of real
  checkpoints on GPU was not measured here.

**Embodied and audit coverage.**
- **Embodied v_corr needs simulator-state restore,** which jepadag does not provide. Without
  executing unselected plans, only v_ans (agreement with the full merge) is exact for embodied
  tasks.
- **The DYNDAG adapter** supports three merge policies and assumes no normalization unless
  `--norm` is given (DYNDAG does not log it). `numeric_judge` is deliberately strict; a MATH
  `is_equiv` must be supplied through the API. The CLI has been run only on synthetic stores in
  DYNDAG's schema, not on the authors' stores, which are not available here.
- **Verifier/proposer independence (explainer T2.11) is not enforced.** `VerifierExecutor`'s
  request is `{plan, params}` only, but nothing stops a caller from putting gold into `params`.

**INTACT adapter scope.**
- **Tested only on tiny random CPU models.** Released checkpoints were not run (Hugging Face is
  unreachable from this environment). The pairing-gap magnitudes are mechanism evidence, not
  real-checkpoint effect sizes.
- **Guarded A's CEM loop is not ported.** `GuardedSelect` is its merge rule over a recorded
  pool. The explainer's I4 and I5 (Guarded A on planted costs, solver RNG isolation) remain
  INTACT-side tests to write.
- **INTACT's silent history tiling is not guarded.** `_coerce_action_history` tiles a narrower
  action history to the block width (`jepa.py:160-161`), and the adapter's observation check
  does not reject it. Callers must pass full-width history blocks.

**Other.**
- **The tie-share numbers are model estimates.** Measuring the 41 dilutions needs the authors'
  logs (see [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md#q4)).
- **Equivalence to the paper's unpublished drivers is unverified.** jepadag reproduces every
  planted value the paper and the explainer state, exactly, but the drivers themselves are not
  public.
