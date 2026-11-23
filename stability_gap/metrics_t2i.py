"""Stability-gap metrics of text-to-image unlearning runs, from ``trajectory.jsonl`` files.

For a run evaluated at steps ``0 = s_0 < s_1 < ... < s_n = T`` with retain FID ``FID_i``, CLIP score ``CLIP_i``
and forget score ``phi_i`` (lower = more erased), ``Delta_i = FID_i - FID_0`` and tolerance ``tau`` (5 FID):

* ``MT_FID``   = max_i Delta_i (0 when FID never rises above FID_0);
* ``dMRA``     = CLIP_0 - min_i CLIP_i;
* ``GGW``      = sum_i (s_i - s_{i-1}) [Delta_i > tau], the optimizer steps during which retain FID exceeds
  FID_0 + tau (quantised by the schedule: an evaluation stands for the steps since the previous one);
* ``dFID_T``   = Delta_n, the FID excess of the final model;
* ``phi_T``    = phi_n; ``phi_M`` = the forget score at the step of the largest FID (first one on ties);
* gap: ``gap_opened`` = MT_FID > tau; ``gap_hidden`` = gap opened and dFID_T <= tau;
* ``RC`` (recovery cost) = max(0, t_rec - t_erase) / T. ``t_erase`` = first step with phi_i <= f*, where
  f* = phi_T + 0.1 (phi_0 - phi_T), i.e. 90 % of the total drop, taken from the base method's runs
  (``--base-run``: median of f* over them) or from the run itself. ``t_rec`` = first step after the FID peak
  with Delta_i <= tau; T if the run never recovers; RC = 0 without a gap. RC is ``None`` when the run never
  reaches f* (weaker erasure than the base method).

CLI::

    python -m stability_gap.metrics_t2i runs/*/trajectory.jsonl --tau 5 [--base-run base/*/trajectory.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Mapping, Optional, Sequence

ERASE_FRACTION = 0.1   # erased = within 10 % of the initial-to-final drop of the final score


def load_trajectory(path: str) -> List[Dict[str, object]]:
    rows = []
    with open(path) as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return sorted(rows, key=lambda r: int(r["step"]))


def _series(rows: Sequence[Mapping[str, object]], key: str) -> List[Optional[float]]:
    return [None if r.get(key) is None else float(r[key]) for r in rows]


def erase_target(rows: Sequence[Mapping[str, object]], key: str = "forget_score") -> Optional[float]:
    """f* = phi_T + 0.1 (phi_0 - phi_T) of one run (``None`` without forget scores)."""
    phi = _series(sorted(rows, key=lambda r: int(r["step"])), key)
    if not phi or phi[0] is None or phi[-1] is None:
        return None
    return phi[-1] + ERASE_FRACTION * (phi[0] - phi[-1])


def base_erase_target(runs: Sequence[Sequence[Mapping[str, object]]], key: str = "forget_score") -> Optional[float]:
    """Median of :func:`erase_target` over the base method's runs."""
    targets = sorted(t for t in (erase_target(r, key) for r in runs) if t is not None)
    if not targets:
        return None
    mid = len(targets) // 2
    return targets[mid] if len(targets) % 2 else 0.5 * (targets[mid - 1] + targets[mid])


def summarize(rows: Sequence[Mapping[str, object]], tau: float = 5.0, erase_threshold: Optional[float] = None,
              forget_key: str = "forget_score") -> Dict[str, object]:
    """Stability-gap metrics of one trajectory (see the module docstring)."""
    rows = sorted(rows, key=lambda r: int(r["step"]))
    if not rows or int(rows[0]["step"]) != 0:
        raise ValueError("a trajectory needs its step-0 evaluation (FID_0)")
    steps = [int(r["step"]) for r in rows]
    fid = _series(rows, "fid_retain")
    if any(v is None for v in fid):
        raise ValueError("every evaluation needs fid_retain")
    clip = [v for v in _series(rows, "clip_retain") if v is not None]
    phi = _series(rows, forget_key)
    delta = [f - fid[0] for f in fid]
    peak = max(range(len(delta)), key=lambda i: delta[i])
    over = [d > tau for d in delta]
    covered = [s - (steps[i - 1] if i else 0) for i, s in enumerate(steps)]
    horizon = steps[-1]
    mt_fid = delta[peak]
    gap = mt_fid > tau

    recovery = None
    if gap:
        recovery = next((steps[i] for i in range(peak, len(steps)) if delta[i] <= tau), None)

    if erase_threshold is None:
        erase_threshold = erase_target(rows, forget_key)
    t_erase = None
    if erase_threshold is not None:
        t_erase = next((s for s, p in zip(steps, phi) if p is not None and p <= erase_threshold), None)
    rc = None
    if t_erase is not None and horizon > 0:
        t_rec = 0 if not gap else (recovery if recovery is not None else horizon)
        rc = max(0, t_rec - t_erase) / float(horizon)

    return {
        "tau": float(tau), "T": horizon, "num_evals": len(rows),
        "FID_0": fid[0], "FID_T": fid[-1], "MT_FID": mt_fid, "peak_step": steps[peak],
        "GGW": int(sum(c for c, o in zip(covered, over) if o)),
        "dFID_T": delta[-1],
        "CLIP_0": clip[0] if clip else None, "MRA": min(clip) if clip else None,
        "dMRA": (clip[0] - min(clip)) if clip else None,
        "phi_0": phi[0], "phi_T": phi[-1], "phi_M": phi[peak],
        "gap_opened": gap, "gap_hidden": bool(gap and delta[-1] <= tau),
        "recovery_step": recovery,
        "erase_threshold": erase_threshold, "t_erase": t_erase, "RC": rc,
    }


def _fmt(value, spec: str) -> str:
    if value is None:
        return format("n/a", ">" + spec.split(".")[0])
    return format(value, spec)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m stability_gap.metrics_t2i", description=__doc__.split("\n")[0])
    parser.add_argument("trajectories", nargs="+", help="trajectory.jsonl files, one per run")
    parser.add_argument("--tau", type=float, default=5.0, help="FID tolerance (default 5)")
    parser.add_argument("--base-run", nargs="+", action="extend", default=[], metavar="TRAJECTORY",
                        help="trajectories of the base method (without GRIP); their median f* defines t_erase")
    parser.add_argument("--json", default=None, help="also write all metrics to this JSON file")
    args = parser.parse_args(argv)

    threshold = None
    if args.base_run:
        threshold = base_erase_target([load_trajectory(p) for p in args.base_run])
    results = {}
    for path in args.trajectories:
        name = os.path.basename(os.path.dirname(os.path.abspath(path))) or path
        results[path] = {"run": name, **summarize(load_trajectory(path), tau=args.tau, erase_threshold=threshold)}

    header = f"{'run':32s} {'MT-FID':>8s} {'dMRA':>7s} {'GGW':>6s} {'dFID_T':>8s} {'phi_T':>6s} {'phi_M':>6s} {'RC':>6s}"
    print(header)
    for res in results.values():
        print(f"{res['run'][:32]:32s} {_fmt(res['MT_FID'], '8.2f')} {_fmt(res['dMRA'], '7.2f')} {res['GGW']:6d} "
              f"{_fmt(res['dFID_T'], '8.2f')} {_fmt(res['phi_T'], '6.3f')} {_fmt(res['phi_M'], '6.3f')} "
              f"{_fmt(res['RC'], '6.3f')}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump({"tau": args.tau, "base_runs": args.base_run, "erase_threshold": threshold, "runs": results},
                      handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
