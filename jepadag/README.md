# jepadag

`jepadag` is a replay-exact, event-sourced DAG substrate for JEPA world-model systems and for
hybrids with an LLM as System 1 and a JEPA as System 2. It provides:
- a hash-chained log;
- strict canonical serialization;
- content-addressed, fingerprinted model calls;
- fail-closed dispatch and strict replay verification;
- exact counterfactuals and exact Shapley attribution at pure merges (including the verifier's
  own share);
- per-node flip rates;
- an exact dilution audit for DYNDAG stores.

Version 0.1.0, MIT licence ([`LICENSE`](LICENSE)). The full guide is
[`docs/JEPADAG.md`](../docs/JEPADAG.md).

## Install-free

- **Core:** Python ≥ 3.10, standard library only. There is nothing to install: run from the
  repository root, or put it on `PYTHONPATH`. `import jepadag` never imports torch.
- **Optional INTACT adapter:** `jepadag.adapters.intact` needs torch (it is imported lazily)
  and INTACT's `jepa.py`/`module.py` from this repository.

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
section 5 of [`docs/JEPADAG.md`](../docs/JEPADAG.md).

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
selftest passed: 5 checks (jepadag 0.1.0)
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
python -m pytest -q jepadag/tests          # with torch: 477 passed
python3 -m pytest -q jepadag/tests         # without torch: 355 passed, 7 skipped
```

## Experiments

```bash
python -m jepadag.experiments.pairing_gap --models 20 --horizons 1-5 --batch 4 --seed 0   # needs torch
python3 -m jepadag.experiments.tie_share_model                                             # MODEL ESTIMATES
```
