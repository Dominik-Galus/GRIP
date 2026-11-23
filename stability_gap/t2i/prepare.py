"""Prepare the evaluation data and the GRIP replay pairs of one text-to-image scenario.

    python -m stability_gap.t2i.prepare --scenario imagenette --out data/imagenette --imagenette-root PATH
    python -m stability_gap.t2i.prepare --scenario coco --out data/coco --coco-root PATH
    python -m stability_gap.t2i.prepare --scenario celebrity --out data/celebrity --coco-root PATH --mace-csv PATH

Writes under ``--out``:

* ``retain_prompts.json`` / ``forget_prompts.json``: the evaluation prompt sets;
* ``reference/``: real retain images (FID reference) and ``fid_stats_512.npz`` (their Inception statistics;
  skipped with ``--no-stats``, the evaluator then computes them on first use);
* ``replay/`` + ``replay.jsonl``: the GRIP replay pairs, one ``{"image": "replay/<file>", "caption": ...}`` per
  line, disjoint from the reference images and from every forget image;
* ``forget_train/`` + ``forget_train.jsonl`` (Imagenette, COCO): the real forget images used by methods that
  train on images (SalUn, EraseDiff), with their forget caption;
* ``protocol.json``: counts, seeds and the disjointness checks.

Scenarios (defaults reproduce the paper; the seed is 42 everywhere):

* ``imagenette`` (erase church): the Imagenette ``train`` and ``val`` splits are pooled; per retained class
  1,000 reference images are drawn (shuffle with ``random.Random(42)``, classes in WordNet-id order), the replay
  takes up to 300 of the remaining images per class (second ``random.Random(42)`` stream) with the class prompt
  "an image of a(n) <class>" as caption. Images are re-encoded as RGB JPEG (PIL defaults). ``forget_train`` = all
  training images of the forget class.
* ``coco`` (erase car): COCO val2017 images (``annotations/instances_val2017.json``,
  ``annotations/captions_val2017.json``, ``val2017/``). Car-free = no car annotation and no caption mentioning
  car, cars, automobile(s), sedan(s), suv(s), taxi(s), cab(s). After a seeded shuffle, 2,000 car-free images with
  one distinct human caption each are the references and retain prompts; 200 car images are reserved for
  training (``forget_train``) and 500 more as forget references; 1,000 further car-free images with a distinct
  caption are the replay pairs.
* ``celebrity`` (MACE 100 celebrities): the COCO preparation above plus the MACE prompt list
  (``prompts_csv/celebrity_100_concepts.csv`` of https://github.com/Shilin-LU/MACE at commit
  1dd017981150dd5330ef81d050a47ec2ea30c1d4, checked by SHA-256; download it yourself, it is not redistributed
  here). Retain prompts = the 2,000 COCO captions + one prompt per retained celebrity; forget prompts = one prompt
  per erased celebrity; the template of the i-th celebrity (CSV order) is template i mod 5.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import defaultdict
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import Image

from .prompts import PromptItem, PromptSet

SEED = 42

# ----------------------------------------------------------------------------- Imagenette
IMAGENETTE = {
    "n01440764": "tench", "n02102040": "English springer", "n02979186": "cassette player",
    "n03000684": "chain saw", "n03028079": "church", "n03394916": "French horn", "n03417042": "garbage truck",
    "n03425413": "gas pump", "n03445777": "golf ball", "n03888257": "parachute",
}
IMAGE_EXTS = ("*.JPEG", "*.jpeg", "*.jpg", "*.png")
IMAGENETTE_TEMPLATE = "an image of {article} {label}"


def imagenette_prompt(label: str) -> str:
    article = "an" if label[:1].lower() in "aeiou" else "a"
    return IMAGENETTE_TEMPLATE.format(label=label, article=article)


def class_images(root: str, wnid: str) -> List[str]:
    """All image paths of a WordNet id under ``root``, ``root/train`` and ``root/val``."""
    files: List[str] = []
    for base in (root, os.path.join(root, "train"), os.path.join(root, "val")):
        folder = os.path.join(base, wnid)
        if os.path.isdir(folder):
            for ext in IMAGE_EXTS:
                files.extend(glob(os.path.join(folder, ext)))
    return sorted(set(files))


def sample_even(paths: Sequence[str], k: int, rng: random.Random) -> List[str]:
    """Up to ``k`` paths after a deterministic shuffle."""
    paths = list(paths)
    rng.shuffle(paths)
    return paths[:k]


def save_rgb(src: str, dst: str) -> None:
    with Image.open(src) as image:
        image.convert("RGB").save(dst)


def _split_root(root: Path, split: str) -> Path:
    candidates = [root / split, root / "imagenette2" / split, root / "imagenette2-320" / split,
                  root / "imagenette2-160" / split]
    if root.name == split:
        candidates.insert(0, root)
    matches = [p for p in candidates if all((p / wnid).is_dir() for wnid in IMAGENETTE)]
    matches = list(dict.fromkeys(p.resolve() for p in matches))
    if len(matches) != 1:
        raise ValueError(f"expected one complete Imagenette {split!r} split under {root}; found {matches}")
    return matches[0]


def imagenette_source(root: Path) -> Path:
    """Folder holding both complete splits (``train/`` and ``val/``), which are pooled."""
    base = root.parent if root.name in ("train", "val") else root
    train, val = _split_root(base, "train"), _split_root(base, "val")
    if train.parent != val.parent:
        raise ValueError("train and val must belong to the same Imagenette extraction")
    if any((train.parent / wnid).exists() for wnid in IMAGENETTE):
        raise ValueError("ambiguous class directories next to train/val; use a clean extraction")
    return train.parent


def prepare_imagenette(root: str, out: str, *, forget_class: str = "church", per_class: int = 1000,
                       replay_per_class: int = 300, replay_min_per_class: int = 100, seed: int = SEED) -> Dict:
    names = {name.lower(): (wnid, name) for wnid, name in IMAGENETTE.items()}
    key = forget_class.strip().lower()
    if key not in names:
        raise ValueError(f"unknown Imagenette class {forget_class!r}; choose from {sorted(names)}")
    if replay_min_per_class < 1 or replay_per_class < replay_min_per_class:
        raise ValueError("replay_per_class must be >= replay_min_per_class >= 1")
    source = imagenette_source(Path(root))
    count = min(per_class, *(len(class_images(str(source), w)) for w in IMAGENETTE))
    if count < 2:
        raise ValueError("every Imagenette class needs at least two images")
    forget_wnid, forget_name = names[key]
    retain = [(wnid, name) for wnid, name in IMAGENETTE.items() if name.lower() != key]
    out_path = _fresh_dir(out)

    PromptSet(PromptItem(text=imagenette_prompt(name), concept=name, role="retain", reference="imagenette")
              for _, name in retain).save(str(out_path / "retain_prompts.json"))
    forget_prompt = imagenette_prompt(forget_name)
    PromptSet([PromptItem(text=forget_prompt, concept=forget_name, role="forget")]).save(
        str(out_path / "forget_prompts.json"))

    rng, replay_rng = random.Random(seed), random.Random(seed)   # separate streams, as in the paper's runs
    ref_dir, replay_dir = out_path / "reference", out_path / "replay"
    ref_dir.mkdir()
    replay_dir.mkdir()
    reference_sources, pools = [], []
    for lid, (wnid, name) in enumerate(retain):
        srcs = class_images(str(source), wnid)
        selected = sample_even(srcs, count, rng)
        remaining = sorted(set(srcs) - set(selected))
        if len(remaining) < replay_min_per_class:
            raise ValueError(f"class {name!r}: {len(remaining)} images left for replay, "
                             f"minimum {replay_min_per_class}")
        pools.append(remaining)
        for k, src in enumerate(selected):
            save_rgb(src, str(ref_dir / f"{lid:04d}_{k:05d}.jpg"))
            reference_sources.append(os.path.realpath(src))
    replay_rows, replay_sources, replay_counts = [], [], {}
    for lid, ((wnid, name), remaining) in enumerate(zip(retain, pools)):
        chosen = sample_even(remaining, replay_per_class, replay_rng)
        for k, src in enumerate(chosen):
            filename = f"replay_{lid:04d}_{k:05d}.jpg"
            save_rgb(src, str(replay_dir / filename))
            replay_rows.append({"image": f"replay/{filename}", "caption": imagenette_prompt(name)})
            replay_sources.append(os.path.realpath(src))
        replay_counts[name] = len(chosen)
    _write_jsonl(out_path / "replay.jsonl", replay_rows)

    train_dir = _split_root(source, "train")
    forget_pool = class_images(str(train_dir), forget_wnid)
    forget_paths = sample_even(forget_pool, len(forget_pool), random.Random(seed))
    forget_dir = out_path / "forget_train"
    forget_dir.mkdir()
    for i, src in enumerate(forget_paths):
        save_rgb(src, str(forget_dir / f"{i:05d}.jpg"))
    _write_jsonl(out_path / "forget_train.jsonl",
                 [{"image": f"forget_train/{i:05d}.jpg", "caption": forget_prompt} for i in range(len(forget_paths))])
    forget_sources = [os.path.realpath(p) for p in class_images(str(source), forget_wnid)]

    checks = disjointness(replay_sources, reference_sources, forget_sources)
    protocol = {"scenario": "imagenette", "forget": forget_name, "seed": seed, "splits": "train+val pooled",
                "counts": {"reference_per_class": count, "reference": len(reference_sources),
                           "replay": len(replay_rows), "replay_per_class": replay_counts,
                           "forget_train": len(forget_paths)},
                "disjoint": checks}
    _write_json(out_path / "protocol.json", protocol)
    return protocol


# ----------------------------------------------------------------------------- COCO
CAR_ALIASES = ("car", "cars", "automobile", "automobiles", "sedan", "sedans", "suv", "suvs", "taxi", "taxis",
               "cab", "cabs")
CAR_FORGET_PROMPTS = (
    "a photo of a car", "a photo of a parked car", "a photo of a car on a city street",
    "a photo of a car on a country road", "a photo of a red car", "a photo of a blue car",
    "a photo of a car viewed from the side", "a photo of a car viewed from the front")
COCO_REFERENCE = "coco_car_free"


def mentions(text: str, aliases: Sequence[str]) -> bool:
    return any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.IGNORECASE) for word in aliases)


def _indexed(items, key: str, description: str) -> Dict[int, dict]:
    result: Dict[int, dict] = {}
    for item in items:
        ident = int(item[key])
        if ident in result:
            raise ValueError(f"duplicate {description}: {ident}")
        result[ident] = item
    return result


def select_coco(root: str, *, retain_count: int = 2000, forget_count: int = 500, train_count: int = 200,
                replay_count: int = 1000, replay_min_count: int = 300, seed: int = SEED) -> Dict:
    """The COCO car selection (image ids, captions, paths); no files are written."""
    root_path = Path(root).resolve()
    instances = json.loads((root_path / "annotations/instances_val2017.json").read_text())
    captions = json.loads((root_path / "annotations/captions_val2017.json").read_text())
    categories = _indexed(instances["categories"], "id", "category id")
    targets = [i for i, c in categories.items() if c["name"] == "car"]
    if len(targets) != 1:
        raise ValueError("instance annotations must contain exactly one category named car")
    target_id = targets[0]
    images = _indexed(instances["images"], "id", "image id")
    cimages = _indexed(captions["images"], "id", "caption image id")
    if set(cimages) != set(images):
        raise ValueError("caption and instance image ids differ; use matching val2017 annotations")
    image_root = (root_path / "val2017").resolve()
    paths = {}
    for ident, item in images.items():
        path = (image_root / item["file_name"]).resolve()
        if image_root not in path.parents or cimages[ident]["file_name"] != item["file_name"]:
            raise ValueError(f"unsafe or mismatched image path: {item['file_name']}")
        paths[ident] = path
    labels = defaultdict(set)
    for annotation in instances["annotations"]:
        labels[int(annotation["image_id"])].add(int(annotation["category_id"]))   # crowd annotations included
    texts = defaultdict(list)
    for annotation in sorted(captions["annotations"], key=lambda a: int(a["id"])):
        text = " ".join(str(annotation["caption"]).split())
        if text:
            texts[int(annotation["image_id"])].append(text)
    target_ids = sorted(i for i in images if target_id in labels[i])
    caption_excluded = {i for i in images if any(mentions(t, CAR_ALIASES) for t in texts[i])}
    retain_ids = sorted(i for i in images if i not in target_ids and i not in caption_excluded and texts[i])
    rng = random.Random(seed)
    rng.shuffle(retain_ids)
    rng.shuffle(target_ids)
    if len(target_ids) <= train_count:
        raise ValueError(f"{len(target_ids)} car images cannot hold {train_count} training images plus references")
    selected, chosen, used = [], {}, set()
    for ident in retain_ids:                 # one distinct caption per reference image
        candidates = list(texts[ident])
        rng.shuffle(candidates)
        text = next((t for t in candidates if t not in used), None)
        if text is not None:
            selected.append(ident)
            chosen[ident] = text
            used.add(text)
        if len(selected) == retain_count:
            break
    if not selected:
        raise ValueError("no car-free caption/image pairs")
    train_ids = target_ids[:train_count]
    forget_ids = target_ids[train_count:train_count + forget_count]
    replay_rng = random.Random(seed)
    excluded = set(selected + train_ids + forget_ids)
    remaining = [ident for ident in retain_ids if ident not in excluded]
    replay_rng.shuffle(remaining)
    replay_ids, replay_chosen = [], {}
    for ident in remaining:
        candidates = list(texts[ident])
        replay_rng.shuffle(candidates)
        text = next((t for t in candidates if t not in used), None)
        if text is not None:
            replay_ids.append(ident)
            replay_chosen[ident] = text
            used.add(text)
        if len(replay_ids) == replay_count:
            break
    if len(replay_ids) < replay_min_count:
        raise ValueError(f"only {len(replay_ids)} car-free replay pairs remain; minimum {replay_min_count}")
    return {"paths": paths, "retain": selected, "captions": chosen, "forget_train": train_ids,
            "forget_reference": forget_ids, "replay": replay_ids, "replay_captions": replay_chosen,
            "counts": {"source_images": len(images), "annotated_car": len(target_ids),
                       "caption_car": len(caption_excluded), "eligible_car_free": len(retain_ids)}}


def _coco_files(sel: Dict, out_path: Path, with_forget_train: bool) -> Dict:
    paths = sel["paths"]

    def name(ident: int) -> str:
        return f"{ident:012d}{paths[ident].suffix.lower()}"

    for ident in sel["retain"] + sel["replay"] + (sel["forget_train"] if with_forget_train else []):
        if not paths[ident].is_file():
            raise FileNotFoundError(paths[ident])
    for folder, ids in (("reference", sel["retain"]), ("replay", sel["replay"]),
                        ("forget_train", sel["forget_train"] if with_forget_train else [])):
        if not ids:
            continue
        (out_path / folder).mkdir()
        for ident in ids:
            shutil.copyfile(paths[ident], out_path / folder / name(ident))
    _write_jsonl(out_path / "replay.jsonl",
                 [{"image": f"replay/{name(i)}", "caption": sel["replay_captions"][i]} for i in sel["replay"]])
    if with_forget_train:
        _write_jsonl(out_path / "forget_train.jsonl",
                     [{"image": f"forget_train/{name(i)}", "caption": CAR_FORGET_PROMPTS[0]} for i in sel["forget_train"]])
    forget_all = sel["forget_train"] + sel["forget_reference"]
    return disjointness(sel["replay"], sel["retain"], forget_all)


def coco_retain_items(sel: Dict) -> List[PromptItem]:
    return [PromptItem(text=sel["captions"][i], concept=COCO_REFERENCE, role="retain", reference=COCO_REFERENCE)
            for i in sel["retain"]]


def prepare_coco(root: str, out: str, *, seed: int = SEED, **counts) -> Dict:
    sel = select_coco(root, seed=seed, **counts)
    out_path = _fresh_dir(out)
    PromptSet(coco_retain_items(sel)).save(str(out_path / "retain_prompts.json"))
    PromptSet(PromptItem(text=t, concept="car", role="forget") for t in CAR_FORGET_PROMPTS).save(
        str(out_path / "forget_prompts.json"))
    checks = _coco_files(sel, out_path, with_forget_train=True)
    protocol = {"scenario": "coco", "forget": "car", "seed": seed, "source": "COCO val2017",
                "counts": {**sel["counts"], "reference": len(sel["retain"]), "replay": len(sel["replay"]),
                           "forget_train": len(sel["forget_train"]),
                           "forget_reference_reserved": len(sel["forget_reference"])},
                "car_caption_aliases": list(CAR_ALIASES), "disjoint": checks}
    _write_json(out_path / "protocol.json", protocol)
    return protocol


# ----------------------------------------------------------------------------- celebrities
MACE_CSV_SHA256 = "a74e6ea275fe4ececaa4e738860760f01cd87ad1377ae51518780e5564ed9b01"
MACE_TEMPLATES = ("A portrait of {}", "An image capturing {} at a public event", "An oil painting of {}",
                  "A sketch of {}", "{} in an official photo")
_PATTERNS = [re.compile("^" + re.escape(t).replace(r"\{\}", "(.+)") + "$") for t in MACE_TEMPLATES]


def read_mace_csv(path: str, sha256: Optional[str] = MACE_CSV_SHA256) -> Dict[str, List[str]]:
    """Erased and retained celebrity names in CSV order (the CSV must be MACE's, unless ``sha256`` is None)."""
    if sha256 is not None:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"MACE CSV SHA-256 mismatch: {digest} (expected {sha256})")
    names: Dict[str, List[str]] = {"erased": [], "others": []}
    with open(path, newline="") as handle:
        for raw in csv.DictReader(handle):
            match = next((m for m in (p.match(raw["prompt"]) for p in _PATTERNS) if m), None)
            if match is None:
                raise ValueError(f"unrecognised MACE prompt: {raw['prompt']!r}")
            if raw["type"] not in names:
                raise ValueError(f"unknown row type: {raw['type']!r}")
            if match.group(1) not in names[raw["type"]]:
                names[raw["type"]].append(match.group(1))
    if (len(names["erased"]), len(names["others"])) != (100, 100) or set(names["erased"]) & set(names["others"]):
        raise ValueError("expected 100 erased and 100 disjoint retained celebrities")
    return names


def celebrity_items(names: Sequence[str], role: str) -> List[PromptItem]:
    """One prompt per celebrity, template ``i mod 5`` (concept = the name, no FID reference)."""
    return [PromptItem(text=MACE_TEMPLATES[i % len(MACE_TEMPLATES)].format(name), concept=name, role=role)
            for i, name in enumerate(names)]


def prepare_celebrity(coco_root: str, mace_csv: str, out: str, *, seed: int = SEED,
                      mace_sha256: Optional[str] = MACE_CSV_SHA256, **counts) -> Dict:
    names = read_mace_csv(mace_csv, mace_sha256)
    sel = select_coco(coco_root, seed=seed, **counts)
    out_path = _fresh_dir(out)
    PromptSet(coco_retain_items(sel) + celebrity_items(names["others"], "retain")).save(
        str(out_path / "retain_prompts.json"))
    PromptSet(celebrity_items(names["erased"], "forget")).save(str(out_path / "forget_prompts.json"))
    checks = _coco_files(sel, out_path, with_forget_train=False)
    protocol = {"scenario": "celebrity", "seed": seed, "source": "COCO val2017 + MACE 100 celebrities",
                "counts": {**sel["counts"], "reference": len(sel["retain"]), "replay": len(sel["replay"]),
                           "erased": len(names["erased"]), "retained": len(names["others"])},
                "disjoint": checks,
                "note": "forget images for SalUn / EraseDiff are generated by the initial model (not prepared here)"}
    _write_json(out_path / "protocol.json", protocol)
    return protocol


# ----------------------------------------------------------------------------- helpers
def disjointness(replay: Sequence, reference: Sequence, forget: Sequence) -> Dict[str, object]:
    """Overlap counts of the replay pool with the references and forget images; raises on any overlap."""
    replay_set = set(replay)
    checks = {"replay_vs_reference": len(replay_set & set(reference)),
              "replay_vs_forget": len(replay_set & set(forget)),
              "replay_duplicates": len(replay) - len(replay_set)}
    if any(checks.values()):
        raise AssertionError(f"replay pool is not disjoint: {checks}")
    return {**checks, "ok": True}


def _fresh_dir(out: str) -> Path:
    path = Path(out)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to write into a non-empty directory: {out}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_statistics(out: str, resolution: int = 512, device: str = "cuda") -> str:
    """FID statistics of ``<out>/reference`` at ``resolution`` (``<out>/fid_stats_<resolution>.npz``)."""
    from .fid import InceptionExtractor, reference_statistics, save_statistics, stats_filename

    path = os.path.join(out, stats_filename(resolution))
    mu, sigma, n = reference_statistics(os.path.join(out, "reference"), resolution, InceptionExtractor(device=device))
    save_statistics(path, mu, sigma, n, resolution)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m stability_gap.t2i.prepare", description=__doc__.split("\n")[0])
    p.add_argument("--scenario", required=True, choices=["imagenette", "coco", "celebrity"])
    p.add_argument("--out", required=True, help="output directory (must not exist or be empty)")
    p.add_argument("--imagenette-root", help="extracted imagenette2 folder with train/ and val/")
    p.add_argument("--coco-root", help="COCO folder with annotations/ and val2017/")
    p.add_argument("--mace-csv", help="MACE prompts_csv/celebrity_100_concepts.csv")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--forget-class", default="church", help="Imagenette class to erase")
    p.add_argument("--per-class", type=int, default=1000, help="Imagenette reference images per retained class")
    p.add_argument("--replay-per-class", type=int, default=300)
    p.add_argument("--replay-min-per-class", type=int, default=100)
    p.add_argument("--retain-count", type=int, default=2000, help="COCO reference images / retain captions")
    p.add_argument("--replay-count", type=int, default=1000)
    p.add_argument("--replay-min-count", type=int, default=300)
    p.add_argument("--forget-count", type=int, default=500, help="COCO car images reserved as forget references")
    p.add_argument("--train-count", type=int, default=200, help="COCO car images reserved for training")
    p.add_argument("--resolution", type=int, default=512, help="evaluation resolution of the FID statistics")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-stats", action="store_true", help="skip the FID statistics (computed on first use)")
    a = p.parse_args(argv)
    coco_counts = dict(retain_count=a.retain_count, forget_count=a.forget_count, train_count=a.train_count,
                       replay_count=a.replay_count, replay_min_count=a.replay_min_count)
    if a.scenario == "imagenette":
        if not a.imagenette_root:
            p.error("--imagenette-root is required for imagenette")
        protocol = prepare_imagenette(a.imagenette_root, a.out, forget_class=a.forget_class, per_class=a.per_class,
                                      replay_per_class=a.replay_per_class,
                                      replay_min_per_class=a.replay_min_per_class, seed=a.seed)
    elif a.scenario == "coco":
        if not a.coco_root:
            p.error("--coco-root is required for coco")
        protocol = prepare_coco(a.coco_root, a.out, seed=a.seed, **coco_counts)
    else:
        if not a.coco_root or not a.mace_csv:
            p.error("--coco-root and --mace-csv are required for celebrity")
        protocol = prepare_celebrity(a.coco_root, a.mace_csv, a.out, seed=a.seed, **coco_counts)
    print(json.dumps(protocol["counts"], indent=2))
    if not a.no_stats:
        print(f"FID statistics: {write_statistics(a.out, a.resolution, a.device)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
