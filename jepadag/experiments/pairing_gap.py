"""Measure the Direct-imagination pairing gap on random tiny INTACT models.

For ``--models`` random tiny models (:func:`jepadag.adapters.intact.tiny_intact`: INTACT's
real ``ARPredictor``/``Embedder``/``IntentActionActor``/``JEPA`` with perturbed AdaLN
modulation and a linear stand-in encoder) and horizons ``1..H``, each environment of a
random observation batch is planned twice:

* ``legacy``  -- ``JEPA.get_action``'s imagination (``rollout_one_step`` pairing);
* ``aligned`` -- the same actor calls, latents paired with their outgoing actions.

and compared with the verifier ``JEPA.get_cost`` (``JEPA.rollout``):

* ``rel gap`` -- ``|imagined terminal error^2 - get_cost(plan)| / get_cost(plan)``;
* ``latent gap`` -- ``||imagined zhat_H - rollout zhat_H|| / ||rollout zhat_H||``;
* ``plan L2`` -- ``||legacy plan - aligned plan||_2`` over all steps and action dims;
* ``aligned<legacy`` -- share of environments where the aligned plan has the lower
  verifier energy.

Everything runs on CPU under math SDPA and is deterministic.  The models are random and
untrained: the magnitudes characterise the two semantics on context-sensitive predictors,
not the size of the effect on trained INTACT checkpoints.

Run from the INTACT repository root: ``python -m jepadag.experiments.pairing_gap``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from typing import Sequence

__all__ = ["EnvMeasure", "HorizonSummary", "measure", "summarize", "parse_horizons", "main"]


@dataclass(frozen=True)
class EnvMeasure:
    """Metrics of one (model, horizon, environment)."""

    model_seed: int
    horizon: int
    env: int
    legacy_rel_gap: float
    aligned_rel_gap: float
    legacy_latent_gap: float
    aligned_latent_gap: float
    plan_l2: float
    plan_rel_l2: float
    legacy_energy: float
    aligned_energy: float


@dataclass(frozen=True)
class HorizonSummary:
    """Aggregates over every model and environment at one horizon."""

    horizon: int
    n: int
    legacy_rel_gap_median: float
    legacy_rel_gap_max: float
    aligned_rel_gap_max: float
    legacy_latent_gap_median: float
    legacy_latent_gap_min: float
    aligned_latent_gap_max: float
    plan_l2_median: float
    plan_l2_max: float
    plan_rel_l2_median: float
    plans_differ: float
    aligned_lower_energy: float


def measure(
    models: int,
    horizons: Sequence[int],
    *,
    batch: int = 4,
    seed: int = 0,
    modulation_scale: float = 1.0,
) -> list[EnvMeasure]:
    """Return one :class:`EnvMeasure` per (model, horizon, environment).

    Model ``i`` is ``tiny_intact(seed + i, modulation_scale=...)`` and its observation batch
    ``tiny_info(10_000 + seed + i, batch=batch)``.  Energies are ``get_cost`` per
    environment (batch 1).  Requires torch and INTACT's top-level modules.
    """
    import torch

    from ..adapters.intact import (
        aligned_direct_plan,
        legacy_direct_plan,
        per_env_energy,
        rollout_terminal_latent,
        sdpa_context,
        tiny_info,
        tiny_intact,
    )

    rows: list[EnvMeasure] = []
    with sdpa_context("math"):
        for index in range(models):
            model_seed = seed + index
            model = tiny_intact(model_seed, modulation_scale=modulation_scale)
            info = tiny_info(10_000 + model_seed, batch=batch)
            for horizon in horizons:
                legacy, l_diag = legacy_direct_plan(model, info, horizon)
                aligned, a_diag = aligned_direct_plan(model, info, horizon)
                l_cost = per_env_energy(model, info, legacy)
                a_cost = per_env_energy(model, info, aligned)
                l_roll = rollout_terminal_latent(model, info, legacy)
                a_roll = rollout_terminal_latent(model, info, aligned)
                l_img = torch.tensor(l_diag.terminal_latent, dtype=l_roll.dtype)
                a_img = torch.tensor(a_diag.terminal_latent, dtype=a_roll.dtype)
                for env in range(batch):
                    lc, ac = float(l_cost[env]), float(a_cost[env])
                    diff = float((legacy[env] - aligned[env]).norm())
                    rows.append(
                        EnvMeasure(
                            model_seed=model_seed,
                            horizon=horizon,
                            env=env,
                            legacy_rel_gap=abs(l_diag.terminal_sq_error[env] - lc) / lc,
                            aligned_rel_gap=abs(a_diag.terminal_sq_error[env] - ac) / ac,
                            legacy_latent_gap=float((l_img[env] - l_roll[env]).norm() / l_roll[env].norm()),
                            aligned_latent_gap=float((a_img[env] - a_roll[env]).norm() / a_roll[env].norm()),
                            plan_l2=diff,
                            plan_rel_l2=diff / float(aligned[env].norm()),
                            legacy_energy=lc,
                            aligned_energy=ac,
                        )
                    )
    return rows


def summarize(rows: Sequence[EnvMeasure]) -> list[HorizonSummary]:
    """Aggregate :func:`measure` rows per horizon (medians, extremes, shares)."""
    out = []
    for horizon in sorted({r.horizon for r in rows}):
        group = [r for r in rows if r.horizon == horizon]
        out.append(
            HorizonSummary(
                horizon=horizon,
                n=len(group),
                legacy_rel_gap_median=statistics.median(r.legacy_rel_gap for r in group),
                legacy_rel_gap_max=max(r.legacy_rel_gap for r in group),
                aligned_rel_gap_max=max(r.aligned_rel_gap for r in group),
                legacy_latent_gap_median=statistics.median(r.legacy_latent_gap for r in group),
                legacy_latent_gap_min=min(r.legacy_latent_gap for r in group),
                aligned_latent_gap_max=max(r.aligned_latent_gap for r in group),
                plan_l2_median=statistics.median(r.plan_l2 for r in group),
                plan_l2_max=max(r.plan_l2 for r in group),
                plan_rel_l2_median=statistics.median(r.plan_rel_l2 for r in group),
                plans_differ=sum(r.plan_l2 > 0 for r in group) / len(group),
                aligned_lower_energy=sum(r.aligned_energy < r.legacy_energy for r in group) / len(group),
            )
        )
    return out


def parse_horizons(text: str) -> list[int]:
    """Parse ``"1-5"`` or ``"1,3,5"`` into a sorted list of distinct positive ints."""
    values: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-", 1))
            values.update(range(lo, hi + 1))
        elif part:
            values.add(int(part))
    if not values or min(values) < 1:
        raise ValueError(f"horizons must be positive ints, got {text!r}")
    return sorted(values)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the measurement and print the pairing tables and the per-horizon summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=int, default=20, help="random tiny models (default 20)")
    parser.add_argument("--horizons", default="1-5", help="e.g. 1-5 or 1,3,5 (default 1-5)")
    parser.add_argument("--batch", type=int, default=4, help="environments per model (default 4)")
    parser.add_argument("--seed", type=int, default=0, help="first model seed (default 0)")
    parser.add_argument("--modulation-scale", type=float, default=1.0,
                        help="std of the AdaLN modulation perturbation (default 1.0)")
    args = parser.parse_args(argv)
    horizons = parse_horizons(args.horizons)
    if args.models < 1 or args.batch < 1:
        parser.error("--models and --batch must be >= 1")

    from ..adapters.intact import context_pairing

    import torch

    out = sys.stdout.write
    out("Direct imagination pairing gap: legacy (get_action) vs aligned (training/rollout)\n")
    out(f"models={args.models} (seeds {args.seed}..{args.seed + args.models - 1}), "
        f"envs/model={args.batch}, horizons={horizons}, modulation_scale={args.modulation_scale}, "
        f"torch {torch.__version__}, CPU, math SDPA\n")
    out("Random UNTRAINED tiny INTACT models (real modules, perturbed AdaLN, history_size 3, "
        "2 layers x 2 heads): magnitudes characterise the semantics, not trained checkpoints.\n\n")
    out("Predictor contexts, one observed frame, history_size 3 (latent, paired action):\n")
    for pairing in ("legacy", "aligned"):
        for step, call in enumerate(context_pairing(pairing, horizon=3, history_size=3)):
            pairs = " ".join(f"({z},{a})" for z, a in call)
            out(f"  {pairing:<8} step {step}: {pairs}\n")
    out("\n")

    rows = measure(args.models, horizons, batch=args.batch, seed=args.seed,
                   modulation_scale=args.modulation_scale)
    header = (f"{'H':>2} {'n':>4} | {'legacy rel gap':>19} | {'aligned':>8} | "
              f"{'legacy latent gap':>19} | {'aligned':>8} | {'plan L2 (legacy-aligned)':>27} | "
              f"{'plans':>6} | {'aligned<':>8}\n")
    sub = (f"{'':>2} {'':>4} | {'median':>9} {'max':>9} | {'max':>8} | "
           f"{'median':>9} {'min':>9} | {'max':>8} | {'median':>8} {'max':>8} {'rel med':>9} | "
           f"{'differ':>6} | {'legacy E':>8}\n")
    out(header)
    out(sub)
    out("-" * (len(header) - 1) + "\n")
    for s in summarize(rows):
        out(f"{s.horizon:>2} {s.n:>4} | {s.legacy_rel_gap_median:>9.2e} {s.legacy_rel_gap_max:>9.2e} | "
            f"{s.aligned_rel_gap_max:>8.1e} | {s.legacy_latent_gap_median:>9.2e} "
            f"{s.legacy_latent_gap_min:>9.2e} | {s.aligned_latent_gap_max:>8.1e} | "
            f"{s.plan_l2_median:>8.2e} {s.plan_l2_max:>8.2e} {s.plan_rel_l2_median:>9.2e} | "
            f"{100 * s.plans_differ:>5.0f}% | {100 * s.aligned_lower_energy:>7.0f}%\n")
    out("\nrel gap = |imagined terminal error^2 - get_cost(plan)| / get_cost(plan); latent gap = "
        "||imagined zhat_H - rollout zhat_H|| / ||rollout zhat_H||;\nplan L2 over all steps and "
        "action dims (rel = / ||aligned plan||); aligned<legacy E = share of envs where the aligned "
        "plan has the lower get_cost.\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
