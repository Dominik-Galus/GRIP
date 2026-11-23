"""Stability-gap metrics of classifier unlearning from ``trajectory.jsonl`` files.

Per run, with ``a_t`` the retain accuracy and ``phi_t`` the forget accuracy at evaluation step ``t`` (step 0 =
before the first update) and ``tau`` the tolerance (1.3 pp in the paper):

* MTF (maximum transient forgetting) = ``a_0 - min_t a_t``.
* MRP (minimum retained performance) = ``min_t a_t``.
* GW (gap width) = longest run of consecutive evaluations with ``a_t < a_0 - tau``, counted in optimizer steps
  (each evaluation in the run contributes the steps since the previous evaluation; with an evaluation after every
  step this is the number of steps).
* gap: ``MTF > tau``; recovered: a gap and ``a_T >= a_0 - tau`` (the gap is hidden by the final evaluation).
  REC = ``(a_T - min a) / MTF`` (1 without a gap).
* phi_T = final forget accuracy; phi_M = forget accuracy at the first step of minimal retain accuracy;
  UA (unlearning accuracy) = ``100 - phi_T`` in %.
* RC (recovery cost) = ``max(0, t_rec - t_erase) / T``. ``t_erase`` = first evaluation with
  ``phi_t <= f*``, where ``f* = phi_T + 0.1 (phi_0 - phi_T)`` of the run itself, or the median of this target over
  the base-method runs given with ``--base-run`` (then "erased" means reaching 90 % of the base method's final
  drop, the same threshold for both arms). ``t_rec`` = first evaluation at or after the step of minimal retain
  accuracy with ``a_t >= a_0 - tau`` (``T`` if it never returns). No gap: RC = 0. Never erased: RC undefined.
  ``T`` = last evaluated step.

Accuracies are stored as fractions in the trajectories and reported in % (MTF in pp).

    python -m stability_gap.metrics_cls runs/*/trajectory.jsonl --tau 1.3 [--base-run base/*/trajectory.jsonl]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

TAU_PP = 1.3
ERASE_FRAC = 0.1


def load_trajectory(path) -> List[Dict[str, object]]:
    """Rows of a ``trajectory.jsonl``, sorted by step (a repeated step keeps its last row)."""
    rows: Dict[int, Dict[str, object]] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            row = json.loads(line)
            rows[int(row["step"])] = row
    return [rows[k] for k in sorted(rows)]


def stability_gap_metrics(steps: Sequence[int], accs: Sequence[float], tau: float) -> Dict[str, object]:
    """MTF, MRP, GW, final accuracy and REC of one retain-accuracy curve (fractions; ``tau`` as a fraction)."""
    if not len(steps):
        raise ValueError("no evaluation results")
    order = sorted(range(len(steps)), key=lambda i: steps[i])
    steps = [int(steps[i]) for i in order]
    accs = [float(accs[i]) for i in order]
    baseline = accs[0]
    below = [a < baseline - tau for a in accs]
    gw, streak = 0, 0
    for i, b in enumerate(below):
        size = steps[i] - steps[i - 1] if i > 0 else 0
        streak = streak + size if b else 0
        if b:
            gw = max(gw, streak)
    min_acc = min(accs)
    final_acc = accs[-1]
    mtf = baseline - min_acc
    rec = 1.0 if mtf <= tau else (final_acc - min_acc) / mtf
    argmin = accs.index(min_acc)
    return {"GW": int(gw), "MTF": mtf, "MRP": min_acc, "final_acc": final_acc, "REC": rec,
            "baseline_acc": baseline, "last_step": steps[-1], "argmin_step": steps[argmin],
            "ends_below_band": bool(final_acc < baseline - tau)}


def erase_target(forget: Sequence[float], frac: float = ERASE_FRAC) -> float:
    """``phi_T + frac (phi_0 - phi_T)`` of one forget-accuracy curve (step order)."""
    return float(forget[-1]) + frac * (float(forget[0]) - float(forget[-1]))


def recovery_cost(steps: Sequence[int], accs: Sequence[float], forget: Sequence[float], tau: float,
                  threshold: float) -> Dict[str, Optional[float]]:
    """``t_erase``, ``t_rec`` and RC of one run (curves in step order, ``tau`` as a fraction)."""
    steps = [int(s) for s in steps]
    T = steps[-1]
    hit = [s for s, f in zip(steps, forget) if f <= threshold]
    t_erase = hit[0] if hit else None
    a0 = accs[0]
    min_acc = min(accs)
    ip = accs.index(min_acc)
    if a0 - min_acc <= tau:
        t_rec: Optional[int] = steps[0]
        rec_censored = False
    else:
        back = [steps[i] for i in range(ip, len(steps)) if not accs[i] < a0 - tau]
        t_rec = back[0] if back else T
        rec_censored = not back
    if t_erase is None:
        rc = None
    elif T <= 0:
        rc = 0.0
    else:
        rc = max(0, t_rec - t_erase) / T
    return {"t_erase": t_erase, "t_rec": t_rec, "t_rec_censored": rec_censored, "erase_threshold": threshold,
            "RC": rc, "T": T}


def run_metrics(rows: Sequence[Mapping[str, object]], tau_pp: float = TAU_PP, key: str = "retain_acc",
                forget_key: str = "forget_acc", erase_threshold: Optional[float] = None,
                max_step: Optional[int] = None) -> Dict[str, object]:
    """All metrics of one run. ``erase_threshold`` (fraction) defaults to the run's own target."""
    rows = sorted((r for r in rows if max_step is None or int(r["step"]) <= max_step), key=lambda r: int(r["step"]))
    rows = [r for r in rows if r.get(key) is not None]
    if not rows:
        raise ValueError(f"no rows with {key!r}")
    tau = tau_pp / 100.0
    steps = [int(r["step"]) for r in rows]
    accs = [float(r[key]) for r in rows]
    m = stability_gap_metrics(steps, accs, tau)
    out: Dict[str, object] = {
        "a0": 100 * m["baseline_acc"], "MTF": 100 * m["MTF"], "MRP": 100 * m["MRP"], "GW": m["GW"],
        "final_acc": 100 * m["final_acc"], "REC": m["REC"], "gap": bool(m["MTF"] > tau),
        "recovered": bool(m["MTF"] > tau and not m["ends_below_band"]), "argmin_step": m["argmin_step"],
        "T": m["last_step"], "n_evals": len(rows), "tau_pp": tau_pp, "key": key}
    if all(r.get(forget_key) is not None for r in rows):
        forget = [float(r[forget_key]) for r in rows]
        thr = erase_threshold if erase_threshold is not None else erase_target(forget)
        out.update({"phi_0": 100 * forget[0], "phi_T": 100 * forget[-1],
                    "phi_M": 100 * forget[steps.index(m["argmin_step"])], "UA": 100 * (1.0 - forget[-1])})
        rc = recovery_cost(steps, accs, forget, tau, thr)
        rc["erase_threshold"] = 100 * rc["erase_threshold"]
        out.update(rc)
    return out


def base_erase_threshold(paths: Sequence, forget_key: str = "forget_acc",
                         max_step: Optional[int] = None) -> float:
    """Median over the base-method runs of their own erasure target (fraction)."""
    targets = []
    for p in paths:
        rows = [r for r in load_trajectory(p) if max_step is None or int(r["step"]) <= max_step]
        targets.append(erase_target([float(r[forget_key]) for r in rows]))
    if not targets:
        raise ValueError("no base runs")
    return float(statistics.median(targets))


COLUMNS = ("a0", "MTF", "GW", "MRP", "final_acc", "gap", "recovered", "phi_T", "phi_M", "UA", "t_erase", "t_rec",
           "RC")


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}"
    return str(v)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m stability_gap.metrics_cls",
                                 description="Stability-gap metrics (MTF, MRP, GW, UA, phi_T, phi_M, RC) of "
                                             "classifier unlearning trajectories.")
    ap.add_argument("trajectories", nargs="+", help="trajectory.jsonl files (one per run)")
    ap.add_argument("--tau", type=float, default=TAU_PP, help="tolerance in percentage points (paper: 1.3)")
    ap.add_argument("--base-run", nargs="+", default=None,
                    help="trajectories of the base method (without GRIP) of the same setting; the erasure "
                         "threshold of RC is the median of their own targets (default: each run's own target)")
    ap.add_argument("--key", default="retain_acc", help="retain-accuracy column (default: retain_acc)")
    ap.add_argument("--max-step", type=int, default=None, help="only use evaluations up to this step")
    ap.add_argument("--json", default=None, help="also write all metrics to this JSON file")
    a = ap.parse_args(argv)

    thr = base_erase_threshold(a.base_run, max_step=a.max_step) if a.base_run else None
    results = {}
    for p in a.trajectories:
        results[str(p)] = run_metrics(load_trajectory(p), tau_pp=a.tau, key=a.key, erase_threshold=thr,
                                      max_step=a.max_step)
    print("\t".join(("run",) + COLUMNS))
    for p, m in results.items():
        print("\t".join([p] + [_fmt(m.get(c)) for c in COLUMNS]))
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
