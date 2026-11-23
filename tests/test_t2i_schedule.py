"""Evaluation schedule, per-image seeds and the prompt round robin."""
from __future__ import annotations

import pytest

from stability_gap.t2i.prompts import CONCEPTS_BUCKET, PromptItem, PromptSet, bucket_counts
from stability_gap.t2i.schedule import EvalSchedule
from stability_gap.t2i.seeds import SeedTable

# eval_steps of the paper's SD1.5 ESD-x runs (2x30,5x100,10x200,25 over 300 updates)
ESDX_SD_STEPS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80,
                 85, 90, 95, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 225, 250, 275, 300]


def test_paper_schedule_steps():
    sched = EvalSchedule.parse("2x30,5x100,10x200,25", total_steps=300)
    assert sched.eval_steps() == ESDX_SD_STEPS
    assert sched.spec() == "2x30,5x100,10x200,25"


def test_steps_covered_sum_to_total():
    for spec, total in (("2x30,5x100,10x200,25", 300), ("10", 590), ("1x24,2x60,3", 78), ("2x30,10@150", 600),
                        ("10x150,50x600,200", 4000), ("2x40,5x100,25x300,50x600,100x1000", 1000)):
        sched = EvalSchedule.parse(spec, total_steps=total)
        steps = sched.eval_steps()
        assert steps[0] == 0 and steps[-1] == total
        assert sched.steps_covered(0) == 0
        assert sum(sched.steps_covered(s) for s in steps) == total


def test_final_step_always_evaluated_and_nothing_after():
    sched = EvalSchedule.parse("10", total_steps=595)
    assert sched.should_eval(595) and sched.should_eval(590) and not sched.should_eval(593)
    assert not sched.should_eval(600)
    assert sched.steps_covered(595) == 5


def test_periodic_schedule():
    sched = EvalSchedule.parse("2x30,10@150", total_steps=600)
    steps = sched.eval_steps()
    assert steps[:4] == [0, 2, 4, 6]
    assert 40 in steps and 42 not in steps and 150 in steps
    assert 152 in steps and 182 not in steps and 190 in steps
    assert len(steps) == 16 + 12 + 3 * (15 + 12)


def test_closed_last_phase_keeps_cadence_and_bad_specs():
    assert EvalSchedule.parse("1x10,2x60", total_steps=70).eval_steps()[-4:] == [64, 66, 68, 70]
    for bad in ("x5", "0", "5x10,3x10", "2x10@0"):
        with pytest.raises(ValueError):
            EvalSchedule.parse(bad)


def test_seed_table_values_are_fixed():
    table = SeedTable(42)
    assert table.seed("eval", 0, 0) == 7245531772225234269
    assert table.seed("eval", 3, 1) == 7216902660852565816
    assert table.seed("eval", 1999, 0) == 3582375371066666074
    assert table.seed("eval", 0, 0) != SeedTable(43).seed("eval", 0, 0)


def _coco_like(n_captions: int, celebrities: int = 0) -> PromptSet:
    items = [PromptItem(f"caption {i}", "coco_car_free", "retain", "coco_car_free") for i in range(n_captions)]
    items += [PromptItem(f"A portrait of person {i}", f"person {i}", "retain", None) for i in range(celebrities)]
    return PromptSet(items)


def test_round_robin_over_prompts_of_one_concept():
    prompts = _coco_like(20)
    reqs = prompts.allocate({"coco_car_free": 15}, SeedTable(42))
    assert [r.prompt_idx for r in reqs] == list(range(15))          # first 15 captions once, the rest never
    reqs = prompts.allocate({"coco_car_free": 30}, SeedTable(42))
    counts = {}
    for r in reqs:
        counts[r.prompt_idx] = counts.get(r.prompt_idx, 0) + 1
    assert all(counts[i] == 2 for i in range(10)) and all(counts[i] == 1 for i in range(10, 20))
    assert all(r.seed == SeedTable(42).seed("eval", r.prompt_idx, r.image_idx) for r in reqs)


def test_round_robin_over_concepts_and_buckets():
    prompts = _coco_like(20, celebrities=5)
    reqs = prompts.allocate({"coco_car_free": 15, CONCEPTS_BUCKET: 5}, SeedTable(42))
    assert bucket_counts(reqs) == {"coco_car_free": 15, CONCEPTS_BUCKET: 5}
    forget = PromptSet(PromptItem(f"A sketch of name {i}", f"name {i}", "forget") for i in range(4))
    reqs = forget.allocate({CONCEPTS_BUCKET: 12}, SeedTable(42))
    per = {}
    for r in reqs:
        per[r.prompt.concept] = per.get(r.prompt.concept, 0) + 1
    assert set(per.values()) == {3}
    nine = PromptSet(PromptItem(f"an image of a c{i}", f"c{i}", "retain", "imagenette") for i in range(9))
    per = {}
    for r in nine.allocate({"imagenette": 3000}, SeedTable(42)):
        per[r.prompt.concept] = per.get(r.prompt.concept, 0) + 1
    assert sorted(per.values()) == [333] * 6 + [334] * 3
