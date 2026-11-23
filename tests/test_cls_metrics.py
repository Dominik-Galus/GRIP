"""Tests of stability_gap.metrics_cls on hand-computed trajectories."""
from __future__ import annotations

import json

import pytest

from stability_gap import metrics_cls as mc

RETAIN = [0.90, 0.88, 0.85, 0.86, 0.895, 0.90]
FORGET = [0.80, 0.60, 0.30, 0.20, 0.10, 0.10]


def rows(retain, forget, steps=None):
    steps = steps or list(range(len(retain)))
    return [{"step": s, "retain_acc": a, "forget_acc": f} for s, a, f in zip(steps, retain, forget)]


def write(path, rs):
    path.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return path


def test_gap_metrics_by_hand():
    m = mc.run_metrics(rows(RETAIN, FORGET), tau_pp=1.3)
    # band: a < 0.90 - 0.013 = 0.887 at steps 1, 2, 3 (0.895 at step 4 is back within tau)
    assert m["a0"] == pytest.approx(90.0)
    assert m["MTF"] == pytest.approx(5.0) and m["MRP"] == pytest.approx(85.0) and m["GW"] == 3
    assert m["final_acc"] == pytest.approx(90.0) and m["REC"] == pytest.approx(1.0)
    assert m["gap"] and m["recovered"] and m["argmin_step"] == 2 and m["T"] == 5
    assert m["phi_0"] == pytest.approx(80.0) and m["phi_T"] == pytest.approx(10.0)
    assert m["phi_M"] == pytest.approx(30.0) and m["UA"] == pytest.approx(90.0)
    # own target 0.10 + 0.1 * (0.80 - 0.10) = 0.17 -> erased at step 4, back within tau at step 4: RC = 0
    assert m["erase_threshold"] == pytest.approx(17.0)
    assert (m["t_erase"], m["t_rec"], m["RC"]) == (4, 4, 0.0)


def test_recovery_cost_with_early_erasure_and_shared_threshold():
    m = mc.run_metrics(rows(RETAIN, [0.8, 0.1, 0.1, 0.1, 0.1, 0.1]), erase_threshold=0.15)
    assert (m["t_erase"], m["t_rec"]) == (1, 4)
    assert m["RC"] == pytest.approx(3 / 5)


def test_never_recovers_and_never_erased():
    m = mc.run_metrics(rows([0.9, 0.8, 0.7, 0.75], [0.5, 0.1, 0.1, 0.1]))
    assert not m["recovered"] and m["gap"]
    assert m["t_rec"] == 3 and m["t_rec_censored"]           # censored at T
    assert m["RC"] == pytest.approx((3 - 1) / 3)
    m = mc.run_metrics(rows([0.9, 0.8, 0.9], [0.5, 0.4, 0.3]), erase_threshold=0.1)
    assert m["t_erase"] is None and m["RC"] is None


def test_no_gap_has_zero_cost_and_rec_one():
    m = mc.run_metrics(rows([0.90, 0.895, 0.889, 0.90], [0.9, 0.1, 0.1, 0.1]))
    assert m["MTF"] == pytest.approx(1.1) and m["GW"] == 0 and not m["gap"] and not m["recovered"]
    assert m["REC"] == 1.0 and m["RC"] == 0.0


def test_gw_counts_optimizer_steps_and_takes_the_longest_streak():
    # evaluations at 0, 10, 20, 40, 50, 60: streaks below band = {10, 20} (10 + 10 steps) and {50} (10 steps)
    m = mc.stability_gap_metrics([0, 10, 20, 40, 50, 60], [0.9, 0.8, 0.8, 0.9, 0.7, 0.9], 0.013)
    assert m["GW"] == 20
    m = mc.stability_gap_metrics([0, 10, 20, 40, 50], [0.9, 0.8, 0.9, 0.8, 0.8], 0.013)
    assert m["GW"] == 30                                       # streak {40, 50}: 20 + 10 steps
    assert mc.stability_gap_metrics([0, 1], [0.9, 0.9], 0.013)["GW"] == 0


def test_unsorted_rows_and_window(tmp_path):
    rs = rows(RETAIN, FORGET)
    p = write(tmp_path / "trajectory.jsonl", list(reversed(rs)))
    loaded = mc.load_trajectory(p)
    assert [r["step"] for r in loaded] == list(range(6))
    m = mc.run_metrics(loaded, max_step=2)
    assert m["T"] == 2 and m["final_acc"] == pytest.approx(85.0) and not m["recovered"]


def test_base_threshold_is_the_median_of_own_targets(tmp_path):
    paths = [write(tmp_path / f"b{i}.jsonl", rows([0.9, 0.9], [f0, fT])) for i, (f0, fT) in
             enumerate([(1.0, 0.0), (0.5, 0.3), (0.9, 0.1)])]
    # own targets: 0.1, 0.32, 0.18 -> median 0.18
    assert mc.base_erase_threshold(paths) == pytest.approx(0.18)


def test_cli(tmp_path, capsys):
    run = write(tmp_path / "run.jsonl", rows(RETAIN, FORGET))
    base = write(tmp_path / "base.jsonl", rows(RETAIN, [0.8, 0.5, 0.2, 0.2, 0.2, 0.2]))
    out = tmp_path / "m.json"
    assert mc.main([str(run), "--tau", "1.3", "--base-run", str(base), "--json", str(out)]) == 0
    text = capsys.readouterr().out.splitlines()
    assert text[0].split("\t")[:4] == ["run", "a0", "MTF", "GW"]
    res = json.loads(out.read_text())[str(run)]
    # base target 0.2 + 0.1 * 0.6 = 0.26 -> this run is erased at step 3 (0.20), back within tau at step 4
    assert (res["t_erase"], res["t_rec"]) == (3, 4) and res["RC"] == pytest.approx(1 / 5)
    assert res["GW"] == 3 and res["MTF"] == pytest.approx(5.0)
