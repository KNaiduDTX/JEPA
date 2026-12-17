"""Command-line entry point: ``python -m jepadag <command>``.

Commands
  ``selftest``
      Re-derives the planted attribution vectors exactly (Fractions), checks the argmin
      closed form against brute-force Shapley for every ``c in {0,1}^K, K <= 6``, checks the
      verifier-player game, and runs a System-1/System-2 hybrid end to end on an in-memory
      log: strict replay verification, offline phi re-evaluation (zero executor calls),
      exact attribution, the J7 validity filter ("3 of 5 valid") and a pinned
      counterfactual.  Prints one line per check; exit status 0 iff every check passes.
  ``audit-dyndag STORE --gold GOLD.json [--norm strip|none|casefold|numeric]
  [--judge numeric|none] [--json]``
      Reads a DYNDAG SQLite event store (read-only, without importing DYNDAG), rebuilds
      each run's terminal phi merge and classifies its dilution exactly
      (:mod:`jepadag.adapters.dyndag`).  Prints a table and summary, or JSON with
      ``--json``.  Exit status 0 on success, 1 if the store or gold file is unreadable.

Standard library only; importing this module never imports torch.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from itertools import product
from typing import Callable, Sequence

from ._version import __version__
from .adapters.dyndag import DyndagStoreError, audit_dyndag_store
from .attribution import argmin_closed_form, game_from_selector, rank_game, verifier_player_game
from .audit import numeric_judge
from .canonical import canonical_dumps
from .hybrid import (
    PhiExecutor,
    ProposerExecutor,
    ValidityFilter,
    VerifierExecutor,
    build_s1s2,
    phi_game,
    reevaluate_phi,
    verifier_ledger,
)
from .log import MemoryLog
from .runner import Runner, TerminalError, verify_run
from .selectors import ArgminEnergy, Candidate, EnergyAnchored, MajorityVote, SelectorRegistry, normalizer_names

__all__ = ["main", "selftest_checks", "run_selftest"]

F = Fraction


class SelftestFailure(AssertionError):
    """A selftest check produced a value different from the expected one."""


def _expect(observed: object, expected: object, what: str) -> None:
    if observed != expected:
        raise SelftestFailure(f"{what}: expected {expected!r}, got {observed!r}")


def _cands(answers: Sequence[object], energies: Sequence[float] | None = None) -> list[Candidate]:
    out = []
    for i, a in enumerate(answers):
        payload: dict = {"answer": a}
        if energies is not None:
            payload["energy"] = energies[i]
        out.append(Candidate(f"b{i}", payload))
    return out


def _shapley_list(candidates: list[Candidate], selector, gold, value: str = "corr") -> list[Fraction]:
    game = game_from_selector(candidates, selector, gold, value)
    phi = game.shapley()
    return [phi[c.id] for c in candidates]


# ----------------------------------------------------------------------------- checks


def _check_planted_majority() -> str:
    mv = MajorityVote(key="answer")
    planted = [
        ([17, 17, 17, 42, 42], 42, [F(-1, 5)] * 3 + [F(3, 10)] * 2, [F(2, 5)] * 3 + [F(-1, 10)] * 2),
        ([42, 42, 42, 17, 9], 42, [F(1, 3)] * 3 + [F(0)] * 2, None),
        ([5, 5, 13, 13, 7], 13, [F(-5, 12), F(-5, 12), F(5, 12), F(5, 12), F(0)],
         [F(2, 3), F(2, 3), F(-1, 6), F(-1, 6), F(0)]),
        ([42, 42, 17, 17, 17], 42, [F(1, 2), F(1, 2), F(-1, 3), F(-1, 3), F(-1, 3)], None),
        ([17, 42, 42, 17, 9], 42, [F(-7, 12), F(5, 12), F(5, 12), F(-1, 4), F(0)], None),
        (["A", "G", "X"], "G", [F(-1, 2), F(1, 2), F(0)], None),
        (["A", "X", "G"], "G", [F(-1, 6), F(-1, 6), F(1, 3)], None),
    ]
    for answers, gold, corr, ans in planted:
        cands = _cands(answers)
        _expect(_shapley_list(cands, mv, gold), corr, f"v_corr {answers}")
        if ans is not None:
            _expect(_shapley_list(cands, mv, gold, "ans"), ans, f"v_ans {answers}")
    loo = game_from_selector(_cands(["A", "G", "X"]), mv, "G").loo()
    _expect(loo, {"b0": F(1), "b1": F(0), "b2": F(0)}, "math2 LOO")
    _expect(mv.select(_cands([13, 13, 5, 5, 7])).basis["winner"], "13", "relabelled [13,13,5,5,7]")
    return f"{len(planted)} planted vectors + math2 LOO + relabel"


def _check_closed_form() -> str:
    checked = 0
    for k in range(1, 7):
        for bits in product((0, 1), repeat=k):
            game = rank_game(list(bits))
            brute = game.shapley()
            _expect([brute[r] for r in range(1, k + 1)], argmin_closed_form(list(bits)), f"argmin c={bits}")
            checked += 1
    _expect(checked, 126, "closed-form vectors checked")
    return "126 vectors, K <= 6"


def _check_verifier_game() -> str:
    plans, energy = [5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}
    clean = [Candidate(f"b{i}", {"answer": a, "energy": energy[a]}) for i, a in enumerate(plans)]
    res = verifier_player_game(clean, EnergyAnchored(key="answer", margin=0.5), MajorityVote(key="answer"), 13)
    _expect([res["shapley"][f"b{i}"] for i in range(5)] + [res["shapley"]["V"]],
            [F(-3, 20), F(-3, 20), F(13, 30), F(13, 30), F(0), F(13, 30)], "T2.5 clean")
    leaky = [Candidate(c.id, {**c.output, "score": -c.output["energy"]}) for c in clean]
    res = verifier_player_game(leaky, EnergyAnchored(key="answer", margin=0.5),
                               MajorityVote(key="answer", score_field="score"), 13, strip_fields=("energy",))
    _expect([res["shapley"][f"b{i}"] for i in range(5)] + [res["shapley"]["V"]],
            [F(-1, 15), F(-1, 15), F(31, 60), F(31, 60), F(0), F(1, 10)], "T2.5 leaky")
    ranks = {3: 0.1, 4: 0.2, 0: 0.3, 1: 0.4, 2: 0.5}
    dil = [Candidate(f"b{i}", {"answer": a, "energy": ranks[i]}) for i, a in enumerate([17, 17, 17, 42, 42])]
    res = verifier_player_game(dil, ArgminEnergy(key="answer"), MajorityVote(key="answer"), 42)
    _expect(res["shapley"]["V"], F(8, 15), "dilution V under argmin")
    return "T2.5 clean/leaky + argmin dilution"


def _hybrid_registry(plans, energy, phi: PhiExecutor, *, timeouts=()):
    def propose(request):
        index = request["params"]["index"]
        if index in timeouts:
            raise TerminalError(f"branch {index} timed out", reason="timed_out")
        return plans[index]

    return {
        "prop": ProposerExecutor(propose, cost=0.001),
        "wm": VerifierExecutor(lambda request: energy[request["plan"]], checkpoint="selftest-ckpt"),
        "phi": phi,
    }


def _check_hybrid_run() -> str:
    plans, energy = [5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}
    selector = EnergyAnchored(margin=0.5)
    phi = PhiExecutor(selector, ValidityFilter(required_fields=("final_answer",), finite_fields=("energy",)))
    log = MemoryLog()
    runner = Runner(log, _hybrid_registry(plans, energy, phi))
    src = runner.run(build_s1s2(5, proposer_kind="prop", verifier_kind="wm", selector=phi))
    _expect((src.status, src.replay.ok), ("completed", True), "hybrid run status / strict replay")
    _expect(verify_run(log, src.run_id).ok, True, "offline verify_run")
    _expect(src.terminal_output["final_answer"], 13, "verifier repairs the 2-2-1 dilution")
    registry = SelectorRegistry([selector])
    full = reevaluate_phi(log, src.run_id, "phi.g2", src.graph.nodes["phi.g2"].inputs, registry)
    _expect(full.chosen_id, src.terminal_output["selected_from"], "offline phi re-evaluation")
    report = phi_game(log, src.run_id, "phi.g2", 13, registry=registry).report()
    _expect(report["efficiency"] and report["symmetry"] and report["null_player"], True, "Shapley axioms")
    ledger = verifier_ledger(log, src.run_id, "phi.g2", 13, MajorityVote(), registry=registry)
    _expect((ledger["delta_v"], ledger["phi_v"]), (F(1), F(13, 30)), "verifier ledger")
    cf = runner.counterfactual(src.run_id, resample=("prop_00.g0",))
    _expect(sorted(cf.cone), ["phi.g2", "prop_00.g0", "wm_00.g1"], "counterfactual cone")
    _expect(cf.calls.fresh, {"prop_00.g0": 1, "wm_00.g1": 1}, "fresh calls only in the cone")
    _expect(canonical_dumps(cf.outputs["wm_03.g1"]), canonical_dumps(src.outputs["wm_03.g1"]),
            "pinned non-descendant byte-identical")
    return "run + verify + re-evaluate + Shapley + ledger + counterfactual"


def _check_validity_filter() -> str:
    phi = PhiExecutor(MajorityVote(), ValidityFilter(required_fields=("final_answer",)))
    log = MemoryLog()
    runner = Runner(log, _hybrid_registry(["A", "G", "X", "G", "G"], {}, phi, timeouts=(3, 4)))
    src = runner.run(build_s1s2(5, proposer_kind="prop", verifier_kind=None, selector=phi))
    _expect(src.terminal_output["final_answer"], "A", "math2 merge of 3 valid branches")
    game = phi_game(log, src.run_id, "phi.g1", "G")
    phi_values = game.shapley()
    _expect([phi_values[p] for p in game.players], [F(-1, 2), F(1, 2), F(0)], "math2 3-of-5 Shapley")
    _expect((game.n_valid, game.n_excluded), (3, 2), "selection-effect report")
    _expect(set(game.excluded.values()), {"timed_out"}, "exclusion reasons")
    return "math2 3 of 5 valid -> [-1/2, 1/2, 0]"


def selftest_checks() -> list[tuple[str, Callable[[], str]]]:
    """The ordered ``(name, check)`` list run by ``python -m jepadag selftest``; each check
    returns a short detail string or raises."""
    return [
        ("planted majority vectors", _check_planted_majority),
        ("argmin closed form == brute force", _check_closed_form),
        ("verifier-player game", _check_verifier_game),
        ("hybrid S1/S2 run with replay verification", _check_hybrid_run),
        ("validity filter (J7)", _check_validity_filter),
    ]


def run_selftest(*, out=None, quiet: bool = False) -> int:
    """Run every selftest check, print ``PASS``/``FAIL`` lines to ``out`` (default
    stdout) and return 0 iff all passed (1 otherwise)."""
    stream = sys.stdout if out is None else out
    failures = 0
    checks = selftest_checks()
    for name, check in checks:
        try:
            detail = check()
        except Exception as exc:  # report every failing check, then fail the command
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}", file=stream)
            continue
        if not quiet:
            print(f"PASS  {name} ({detail})", file=stream)
    if failures:
        print(f"selftest FAILED: {failures} of {len(checks)} checks", file=stream)
        return 1
    print(f"selftest passed: {len(checks)} checks (jepadag {__version__})", file=stream)
    return 0


# ------------------------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m jepadag", description="jepadag command-line tools")
    parser.add_argument("--version", action="version", version=f"jepadag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("selftest", help="re-derive planted values and run a hybrid run end to end")
    st.add_argument("-q", "--quiet", action="store_true", help="print only failures and the verdict")
    au = sub.add_parser("audit-dyndag", help="exact dilution audit of a DYNDAG SQLite event store")
    au.add_argument("store", help="path of the DYNDAG SQLite store (opened read-only)")
    au.add_argument("--gold", required=True, help="JSON file {problem_id: gold answer}")
    au.add_argument("--norm", default="none", choices=["none", *normalizer_names()],
                    help="answer normalizer applied by the rebuilt merge (default: none, as DYNDAG)")
    au.add_argument("--judge", default="none", choices=["none", "numeric"],
                    help="correctness judge; 'numeric' also enables the normalization-artifact check")
    au.add_argument("--json", action="store_true", help="print the audit as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI with ``argv`` (default ``sys.argv[1:]``) and return the exit status."""
    args = _build_parser().parse_args(argv)
    if args.command == "selftest":
        return run_selftest(quiet=args.quiet)
    norm = None if args.norm == "none" else args.norm
    judge = numeric_judge if args.judge == "numeric" else None
    try:
        audit = audit_dyndag_store(args.store, args.gold, norm=norm, judge=judge)
    except (DyndagStoreError, OSError, ValueError) as exc:
        print(f"audit-dyndag: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(audit.to_dict(), indent=2, sort_keys=True))
    else:
        print(audit.format_table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
