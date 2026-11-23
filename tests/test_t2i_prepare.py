"""Data preparation on tiny fake Imagenette / COCO / MACE data: counts, formats and replay disjointness."""
from __future__ import annotations

import csv
import json

import pytest
from PIL import Image

from stability_gap.t2i import prepare as prep
from stability_gap.t2i.prompts import PromptSet


def _color(index):
    """A solid colour that survives JPEG re-encoding and identifies the source image."""
    return (40 + 10 * (index % 20), 40 + 10 * ((index // 20) % 20), 40 + 10 * (index // 400))


def _decode(path):
    r, g, b = Image.open(path).convert("RGB").getpixel((4, 4))
    return round((r - 40) / 10) + 20 * round((g - 40) / 10) + 400 * round((b - 40) / 10)


@pytest.fixture()
def imagenette_root(tmp_path):
    root = tmp_path / "imagenette2"
    index = 0
    for wnid in prep.IMAGENETTE:
        for split, n in (("train", 8), ("val", 4)):
            folder = root / split / wnid
            folder.mkdir(parents=True)
            for i in range(n):
                Image.new("RGB", (12, 10), _color(index)).save(folder / f"{wnid}_{i}.JPEG", quality=100)
                index += 1
    return root


def test_imagenette(imagenette_root, tmp_path):
    out = tmp_path / "data"
    protocol = prep.prepare_imagenette(str(imagenette_root), str(out), per_class=5, replay_per_class=4,
                                       replay_min_per_class=2)
    assert protocol["counts"]["reference"] == 45 and protocol["counts"]["replay"] == 36
    assert protocol["counts"]["forget_train"] == 8 and protocol["disjoint"]["ok"]
    retain = PromptSet.load(str(out / "retain_prompts.json"))
    assert len(retain) == 9 and "church" not in retain.concepts()
    assert retain[1].text == "an image of an English springer" and retain[0].reference == "imagenette"
    forget = PromptSet.load(str(out / "forget_prompts.json"))
    assert forget.texts() == ["an image of a church"] and forget[0].role == "forget"
    rows = [json.loads(line) for line in open(out / "replay.jsonl")]
    assert len(rows) == 36 and rows[0]["caption"] == "an image of a tench"
    assert all((out / r["image"]).is_file() for r in rows)
    # disjointness checked on the decoded source identity of every image
    reference_ids = {_decode(p) for p in (out / "reference").iterdir()}
    replay_ids = {_decode(out / r["image"]) for r in rows}
    forget_ids = {_decode(p) for p in (out / "forget_train").iterdir()}
    assert len(reference_ids) == 45 and len(replay_ids) == 36
    assert not reference_ids & replay_ids and not forget_ids & (reference_ids | replay_ids)
    church = list(prep.IMAGENETTE).index("n03028079")
    assert forget_ids == set(range(church * 12, church * 12 + 8))       # all training images of the class
    with pytest.raises(FileExistsError):
        prep.prepare_imagenette(str(imagenette_root), str(out), per_class=5, replay_per_class=4,
                                replay_min_per_class=2)


def test_imagenette_selection_is_deterministic(imagenette_root, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        prep.prepare_imagenette(str(imagenette_root), str(out), per_class=5, replay_per_class=4,
                                replay_min_per_class=2)
    assert sorted(_decode(p) for p in (a / "reference").iterdir()) == \
        sorted(_decode(p) for p in (b / "reference").iterdir())
    assert (a / "replay.jsonl").read_text() == (b / "replay.jsonl").read_text()


@pytest.fixture()
def coco_root(tmp_path):
    root = tmp_path / "coco"
    (root / "annotations").mkdir(parents=True)
    (root / "val2017").mkdir()
    images, captions, annotations = [], [], []
    cap_id = 0
    for ident in range(1, 61):
        name = f"{ident:012d}.jpg"
        Image.new("RGB", (16, 12), _color(ident)).save(root / "val2017" / name, quality=100)
        images.append({"id": ident, "file_name": name})
        texts = [f"scene number {ident} with a table", f"another view {ident}"]
        if ident % 10 == 0:
            texts.append("a taxi waits outside")                         # caption mention: excluded
        for text in texts:
            cap_id += 1
            captions.append({"id": cap_id, "image_id": ident, "caption": text})
        if ident % 4 == 0:
            annotations.append({"image_id": ident, "category_id": 3})      # car annotation: excluded
        annotations.append({"image_id": ident, "category_id": 1})
    categories = [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}]
    (root / "annotations/instances_val2017.json").write_text(json.dumps(
        {"images": images, "annotations": annotations, "categories": categories}))
    (root / "annotations/captions_val2017.json").write_text(json.dumps({"images": images, "annotations": captions}))
    return root


COUNTS = dict(retain_count=12, forget_count=3, train_count=4, replay_count=10, replay_min_count=5)


def _car_free(ident):
    return ident % 4 != 0 and ident % 10 != 0


def test_coco(coco_root, tmp_path):
    out = tmp_path / "coco_data"
    protocol = prep.prepare_coco(str(coco_root), str(out), **COUNTS)
    assert protocol["disjoint"]["ok"] and protocol["counts"]["reference"] == 12
    retain = PromptSet.load(str(out / "retain_prompts.json"))
    assert len(retain) == 12 and set(retain.buckets()) == {"coco_car_free"}
    assert len(set(retain.texts())) == 12
    assert PromptSet.load(str(out / "forget_prompts.json")).texts() == list(prep.CAR_FORGET_PROMPTS)
    reference = {int(p.stem) for p in (out / "reference").iterdir()}
    rows = [json.loads(line) for line in open(out / "replay.jsonl")]
    replay = {int(r["image"].split("/")[1].split(".")[0]) for r in rows}
    train = {int(p.stem) for p in (out / "forget_train").iterdir()}
    assert len(rows) == 10 and len(replay) == 10 and len(train) == 4
    assert all(_car_free(i) for i in reference | replay) and all(i % 4 == 0 for i in train)
    assert not reference & replay and not train & (reference | replay)
    assert not {r["caption"] for r in rows} & set(retain.texts())
    assert all(_decode(out / r["image"]) == int(r["image"].split("/")[1].split(".")[0]) for r in rows)
    sel = prep.select_coco(str(coco_root), **COUNTS)
    assert not set(sel["forget_reference"]) & replay and len(sel["forget_reference"]) == 3


def _mace_csv(path):
    erased = [f"Erased Person {chr(65 + i // 26)}{chr(97 + i % 26)}" for i in range(100)]
    others = [f"Kept Person {chr(65 + i // 26)}{chr(97 + i % 26)}" for i in range(100)]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "type", "prompt", "evaluation_seed"])
        row = 0
        for kind, names in (("erased", erased), ("others", others)):
            for name in names:
                for template in prep.MACE_TEMPLATES:
                    for seed in range(1, 6):
                        writer.writerow([row, kind, template.format(name), seed])
                        row += 1
    return erased, others


def test_celebrity(coco_root, tmp_path):
    erased, others = _mace_csv(tmp_path / "mace.csv")
    with pytest.raises(ValueError):
        prep.prepare_celebrity(str(coco_root), str(tmp_path / "mace.csv"), str(tmp_path / "x"), **COUNTS)
    out = tmp_path / "celebrity"
    protocol = prep.prepare_celebrity(str(coco_root), str(tmp_path / "mace.csv"), str(out), mace_sha256=None,
                                      **COUNTS)
    assert protocol["counts"]["erased"] == 100 and protocol["disjoint"]["ok"]
    retain = PromptSet.load(str(out / "retain_prompts.json"))
    assert len(retain) == 112 and retain.buckets() == ["coco_car_free", "concepts"]
    assert retain[12].text == f"A portrait of {others[0]}" and retain[13].text.startswith("An image capturing")
    forget = PromptSet.load(str(out / "forget_prompts.json"))
    assert forget.concepts() == erased and forget[4].text == f"{erased[4]} in an official photo"
    assert not (out / "forget_train").exists()
    coco = tmp_path / "coco_only"
    prep.prepare_coco(str(coco_root), str(coco), **COUNTS)
    assert (coco / "replay.jsonl").read_text() == (out / "replay.jsonl").read_text()


def test_disjointness_raises():
    assert prep.disjointness([1, 2], [3], [4])["ok"]
    with pytest.raises(AssertionError):
        prep.disjointness([1, 2], [2], [4])
    with pytest.raises(AssertionError):
        prep.disjointness([1, 1], [3], [4])
