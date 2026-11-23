"""Stability-gap metrics on synthetic trajectories with hand-computed values, and the CLI."""
from __future__ import annotations

import json

import pytest

from stability_gap.metrics_t2i import base_erase_target, erase_target, main, summarize


def rows(steps, fid, clip, forget):
    return [{"step": s, "fid_retain": f, "clip_retain": c, "forget_score": p}
            for s, f, c, p in zip(steps, fid, clip, forget)]


HIDDEN = rows([0, 2, 4, 10, 20], [20, 22, 30, 24, 21], [30, 29.5, 27, 28, 29.8], [0.9, 0.8, 0.5, 0.2, 0.1])
NEVER = rows([0, 5, 10, 15], [20, 30, 28, 27], [30, 30, 30, 30], [1.0, 0.4, 0.3, 0.2])


def test_hidden_gap():
    m = summarize(list(reversed(HIDDEN)), tau=5)                       # row order does not matter
    assert m["FID_0"] == 20 and m["MT_FID"] == 10 and m["peak_step"] == 4
    assert m["GGW"] == 2                                                # only step 4 (covers steps 3..4) above tau
    assert m["dFID_T"] == 1 and m["dMRA"] == pytest.approx(3.0)
    assert m["phi_T"] == 0.1 and m["phi_M"] == 0.5 and m["phi_0"] == 0.9
    assert m["gap_opened"] and m["gap_hidden"] and m["recovery_step"] == 10
    # own target f* = 0.1 + 0.1 * 0.8 = 0.18 is reached at step 20, after the recovery: RC = 0
    assert m["erase_threshold"] == pytest.approx(0.18) and m["t_erase"] == 20 and m["RC"] == 0
    m = summarize(HIDDEN, tau=5, erase_threshold=0.5)
    assert m["t_erase"] == 4 and m["RC"] == pytest.approx((10 - 4) / 20)


def test_gap_that_never_recovers():
    m = summarize(NEVER, tau=5)
    assert m["MT_FID"] == 10 and m["GGW"] == 15 and m["dFID_T"] == 7
    assert m["gap_opened"] and not m["gap_hidden"] and m["recovery_step"] is None
    assert m["t_erase"] == 15 and m["RC"] == 0                          # erased only at the end
    m = summarize(NEVER, tau=5, erase_threshold=0.5)
    assert m["t_erase"] == 5 and m["RC"] == pytest.approx((15 - 5) / 15)   # t_rec = T
    m = summarize(NEVER, tau=5, erase_threshold=0.05)
    assert m["t_erase"] is None and m["RC"] is None                      # never as erased as the base method


def test_no_gap_and_strict_threshold():
    r = rows([0, 10, 20], [20, 25, 24], [30, 31, 29], [0.9, 0.5, 0.1])
    m = summarize(r, tau=5)
    assert m["MT_FID"] == 5 and m["GGW"] == 0 and not m["gap_opened"]   # Delta = tau is not above tau
    assert m["recovery_step"] is None and m["RC"] == 0
    assert m["dMRA"] == 1


def test_requires_step_zero():
    with pytest.raises(ValueError):
        summarize(HIDDEN[1:], tau=5)


def test_erase_targets():
    assert erase_target(HIDDEN) == pytest.approx(0.18)
    assert erase_target(NEVER) == pytest.approx(0.28)
    third = rows([0, 1], [1, 1], [1, 1], [0.5, 0.0])                    # f* = 0.05
    assert base_erase_target([HIDDEN, NEVER, third]) == pytest.approx(0.18)
    assert base_erase_target([HIDDEN, NEVER]) == pytest.approx(0.23)


def test_cli(tmp_path, capsys):
    paths = []
    for name, data in (("grip_run", HIDDEN), ("base_run", NEVER)):
        (tmp_path / name).mkdir()
        path = tmp_path / name / "trajectory.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in data))
        paths.append(str(path))
    out_json = tmp_path / "metrics.json"
    assert main([paths[0], "--tau", "5", "--base-run", paths[1], "--json", str(out_json)]) == 0
    printed = capsys.readouterr().out
    assert "grip_run" in printed and "MT-FID" in printed
    result = json.loads(out_json.read_text())
    assert result["erase_threshold"] == pytest.approx(0.28)
    metrics = result["runs"][paths[0]]
    assert metrics["t_erase"] == 10 and metrics["RC"] == 0 and metrics["MT_FID"] == 10
