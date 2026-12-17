# jepadag

`jepadag` is a replay-exact, event-sourced DAG substrate for JEPA world-model systems and for
hybrids with an LLM as System 1 and a JEPA as System 2. It provides:
- a hash-chained log;
- strict canonical serialization;
- content-addressed, fingerprinted model calls;
- fail-closed dispatch and strict replay verification;
- exact counterfactuals and exact Shapley attribution at pure merges (including the verifier's
  own share);
- per-node flip rates, with intervals;
- an exact dilution audit for DYNDAG stores.

Added in 0.2.0:
- logical node addresses, and interventions targeted by address, key or kind that fail closed
  when they bind nothing;
- declared activity effects: a counterfactual refuses to re-execute a robot step or a hosted
  model call unless the caller opts in;
- re-execution games (`jepadag.games.CounterfactualGame`) and run resume
  (`jepadag.lifecycle.resume_run`);
- threshold and first-accept selectors with abstention, closed-form exact Shapley for pools of
  hundreds of candidates, sampling estimates with intervals;
- a lineage-correct verifier ledger and a separability gate on stored-merge games;
- an LLM adapter (`jepadag.adapters.llm`, standard library only);
- INTACT adapter hardening: declared observation sources, model handles, models as dataflow,
  one actor call per noise pool, prefix energies.

Version 0.2.0, MIT licence ([`LICENSE`](LICENSE)). The full guide is
[`docs/JEPADAG.md`](../docs/JEPADAG.md). Which kinds of hybrid S1/S2 system are covered today,
and how far, is in [`docs/S1S2_PORTING.md`](../docs/S1S2_PORTING.md); what is deferred is in
[`docs/JEPADAG_BACKLOG.md`](../docs/JEPADAG_BACKLOG.md). It writes log format `jepadag.log/2` and
still reads `jepadag.log/1`.

## Install-free

- **Core:** Python ≥ 3.10, standard library only. There is nothing to install: run from the
  repository root, or put it on `PYTHONPATH`. `import jepadag` never imports torch.
- **Optional INTACT adapter:** `jepadag.adapters.intact` needs torch (it is imported lazily)
  and INTACT's `jepa.py`/`module.py` from this repository.
- **Namespace:** `import jepadag` re-exports the public names of the core, selector,
  attribution, audit, hybrid and variance modules. `jepadag.games`, `jepadag.lifecycle` and the
  adapters are imported explicitly.

## Quickstart

Run from the repository root as `PYTHONPATH=. python3 quickstart.py`:

```python
from jepadag import Candidate, MajorityVote, game_from_selector, classify_dilution

cands = [Candidate(f"b{i}", {"answer": a}) for i, a in enumerate([5, 5, 13, 13, 7])]
mv = MajorityVote(key="answer")
print(mv.select(cands).winner)                                   # a 2-2 tie, decided by order
print([str(v) for v in game_from_selector(cands, mv, gold=13).shapley().values()])
print(classify_dilution([5, 5, 13, 13, 7], 13).kind)
```
```
5
['-5/12', '-5/12', '5/12', '5/12', '0']
tie_break
```

For a full LLM-S1 / JEPA-S2 run (record, verify, re-evaluate, attribute, resample), see
section 5 of [`docs/JEPADAG.md`](../docs/JEPADAG.md). Sections 5.8 to 5.15 cover the 0.2.0
additions, each with an executed example.

## Selftest

```bash
python3 -m jepadag selftest
```
```
PASS  planted majority vectors (7 planted vectors + math2 LOO + relabel)
PASS  argmin closed form == brute force (126 vectors, K <= 6)
PASS  verifier-player game (T2.5 clean/leaky + argmin dilution)
PASS  hybrid S1/S2 run with replay verification (run + verify + re-evaluate + Shapley + ledger + counterfactual)
PASS  validity filter (J7) (math2 3 of 5 valid -> [-1/2, 1/2, 0])
selftest passed: 5 checks (jepadag 0.2.0)
```

## Audit a DYNDAG store

```bash
python3 -m jepadag audit-dyndag STORE.db --gold GOLD.json [--norm strip] [--judge numeric] [--json]
```

This opens the store read-only and never imports DYNDAG. Each run's terminal merge is classified
as `none`, `tie_break`, `strict_plurality`, `normalization_artifact` or `policy_override`,
together with the exact probability that a random re-ordering of its branches would make the
merge correct.

## Tests

```bash
cd /path/to/JEPA
python -m pytest -q jepadag/tests          # with torch: 1390 passed
python3 -m pytest -q jepadag/tests         # without torch: 1226 passed, 9 skipped
```

## Experiments

```bash
python -m jepadag.experiments.pairing_gap --models 20 --horizons 1-5 --batch 4 --seed 0   # needs torch
python3 -m jepadag.experiments.tie_share_model                                             # MODEL ESTIMATES
```
