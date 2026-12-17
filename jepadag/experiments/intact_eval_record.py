"""Run INTACT's official evaluation, unmodified, with a recorder around its solver.

    python -m jepadag.experiments.intact_eval_record --out RUN.pt [--noise stream|keyed]
        [--device cpu] -- --config-name=tworoom solver=guarded_a policy=CKPT seed=0 ...

Everything after ``--`` is passed to ``eval.py`` (hydra).  ``eval.py`` is imported and its
``run`` is called as is; three library calls are wrapped from the outside:

* ``stable_worldmodel.wm.utils.load_pretrained``: the returned model ignores
  ``.to("cuda")`` when ``--device cpu`` (``eval.py`` hard-codes the GPU);
* ``hydra.utils.instantiate``: a solver it returns is wrapped in a
  :class:`~jepadag.adapters.planner_audit.SolveRecorder`;
* ``WorldModelPolicy.get_action`` and ``World.evaluate``: to tell the recorder which
  environments each solve plans for, and to store the per-episode outcomes.

With ``--noise stream`` the planner's computation is exactly the official one.  With
``--noise keyed`` each environment is planned with its own keyed generator: the same
planner under a different, decoupled random layout (not the published numbers).

The recorded log is written to ``--out`` and a one-line JSON summary is printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(prog="python -m jepadag.experiments.intact_eval_record")
    parser.add_argument("--out", required=True)
    parser.add_argument("--noise", choices=("stream", "keyed"), default="stream")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args(own)

    sys.path.insert(0, args.repo)
    import hydra
    import numpy as np
    import stable_worldmodel as swm

    import eval as intact_eval  # INTACT's own file

    from ..adapters.planner_audit import SolveRecorder

    state: dict = {"recorder": None, "metrics": None}

    load = swm.wm.utils.load_pretrained

    def load_on_device(*a, **k):
        model = load(*a, **k)
        if args.device == "cpu":
            real_to = model.to
            model.__dict__["to"] = lambda *x, **y: model if (x and x[0] == "cuda") else real_to(*x, **y)
        return model

    instantiate = hydra.utils.instantiate

    def instantiate_recorded(cfg, *a, **k):
        obj = instantiate(cfg, *a, **k)
        if hasattr(obj, "solve") and hasattr(obj, "torch_gen") and state["recorder"] is None:
            seed = int(getattr(cfg, "seed", 0))
            state["recorder"] = SolveRecorder(obj, noise=args.noise, seed=seed)
            return state["recorder"]
        return obj

    get_action = swm.policy.WorldModelPolicy.get_action

    def get_action_with_ids(self, info_dict, **kwargs):
        recorder = state["recorder"]
        if recorder is not None:
            n = self.env.num_envs
            flush = info_dict.get("_needs_flush")
            dead = info_dict.get("terminated")
            dead = np.asarray(dead, dtype=bool) if dead is not None else np.zeros(n, dtype=bool)
            recorder.next_env_ids = [i for i in range(n) if not dead[i] and (
                len(self._action_buffer[i]) == 0 or (flush is not None and bool(flush[i])))]
        return get_action(self, info_dict, **kwargs)

    evaluate = swm.World.evaluate

    def evaluate_recorded(self, *a, **k):
        metrics = evaluate(self, *a, **k)
        state["metrics"] = metrics
        return metrics

    swm.wm.utils.load_pretrained = load_on_device
    hydra.utils.instantiate = instantiate_recorded
    swm.policy.WorldModelPolicy.get_action = get_action_with_ids
    swm.World.evaluate = evaluate_recorded
    sys.argv = ["eval.py", f"--config-path={Path(args.repo) / 'config' / 'eval'}", *rest,
                f"solver.device={args.device}"]
    try:
        intact_eval.run()
    finally:
        swm.wm.utils.load_pretrained, hydra.utils.instantiate = load, instantiate
        swm.policy.WorldModelPolicy.get_action, swm.World.evaluate = get_action, evaluate

    recorder, metrics = state["recorder"], state["metrics"] or {}
    if recorder is None:
        print("no solver was instantiated; nothing recorded", file=sys.stderr)
        return 1
    success = metrics.get("episode_successes")
    if success is not None:
        recorder.set_outcomes([bool(s) for s in np.asarray(success).tolist()])
    recorder.log.save(args.out)
    summary = {"out": args.out, "solves": len(recorder.log.solves()), "digest": recorder.log.digest,
               "noise": args.noise, "success_rate": metrics.get("success_rate"),
               "outcomes_recorded": success is not None,
               "metric_keys": sorted(k for k in metrics if isinstance(k, str))}
    print("PLANNER_AUDIT_RECORD=" + json.dumps(summary, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
