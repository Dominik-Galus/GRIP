# What the Final Model Hides: Identifying the Stability Gap in Machine Unlearning

Code for the paper's two contributions:

* **Continual evaluation of unlearning** (`stability_gap/`): evaluate the model along the whole unlearning
  trajectory and summarize it with the stability-gap metrics (MT-FID, dMRA, GGW, phi_T, phi_M, RC for
  text-to-image models; MTF, MRP, GW, UA for classifiers).
* **GRIP** (`grip/`), Gradient-balanced Replay of Initial-model Performance: at every update of the base method,
  replay a batch of retain inputs, match the frozen initial model, and add the replay gradient rescaled to the
  running norm of the unlearning gradient, `g = g_u + lambda * g_r`, `lambda = EMA(||g_u||) / ||g_r||`.
  The base method's loss and optimizer stay unchanged.

The base unlearning methods are not redistributed. `methods/` lists, for each method, the original repository
(URL and commit) and the exact code fragments to replace in it to add GRIP and the in-loop evaluation.

```
grip/core.py                      norm-balanced gradient combination (shared)
grip/diffusion.py                 GRIP for text-to-image models (SD1.5: epsilon prediction, FLUX.1-dev: flow matching)
grip/classification.py            GRIP for image classifiers
stability_gap/t2i/                in-loop evaluator for text-to-image models, data preparation
stability_gap/cls/                in-loop evaluator for classifiers, forget/retain splits
stability_gap/metrics_t2i.py      stability-gap metrics from text-to-image trajectories (CLI)
stability_gap/metrics_cls.py      stability-gap metrics from classifier trajectories (CLI)
configs/t2i/                      evaluation protocol of every (scenario, model) of the paper
methods/text_to_image/            ESD-x (SD1.5, FLUX.1-dev), SalUn, EraseDiff (SD1.5), UnHype (FLUX.1-dev)
methods/image_classification/     SCRUB, SalUn
tests/                            CPU unit tests
```

## Environment (uv)

Install [uv](https://docs.astral.sh/uv/) and create the environment from the lock file:

```bash
uv sync                  # Python 3.10 (.python-version) + locked dependencies in .venv
uv sync --extra dev      # also pytest and pyflakes
uv run python -m pytest  # CPU unit tests
```

`uv run <command>` runs anything inside this environment. To train with a base method, clone its repository
next to this one, apply the changes of its file in `methods/`, install that repository's extra requirements
into the same environment (`uv pip install <package> ...`, from that repository's own requirements, without
its old version pins), and start its training script from the folder named at the top of the method file:

```bash
PYTHONPATH=/path/to/GRIP uv run --project /path/to/GRIP python <training script> <arguments from the method file>
```

The default PyTorch wheels from PyPI ship CUDA 12 on Linux; for another CUDA version, add the matching PyTorch
index (see uv's PyTorch guide) before `uv sync`.

## Text-to-image models

1. **Prepare a scenario** (reference images and FID statistics, evaluation prompts, GRIP replay pairs disjoint
   from the references and the forget images):

   ```bash
   uv run python -m stability_gap.t2i.prepare --scenario imagenette --out data/imagenette --imagenette-root /data/imagenette2
   uv run python -m stability_gap.t2i.prepare --scenario coco --out data/coco --coco-root /data/coco
   uv run python -m stability_gap.t2i.prepare --scenario celebrity --out data/celebrity --coco-root /data/coco --mace-csv celebrity_100_concepts.csv
   ```

2. **Train** a base method with GRIP and the in-loop evaluator (`methods/text_to_image/<method>.md`). The
   evaluator is driven by the training loop:

   ```python
   from stability_gap.t2i import EvalConfig, T2IEvaluator, diffusers_generate

   config = EvalConfig.from_json("configs/t2i/imagenette_sd15.json", output_dir="runs/esd_x_seed42", method="esd_x")
   evaluator = T2IEvaluator(config)
   generate = diffusers_generate(pipe, **config.generate_kwargs())   # pipe wraps the weights being trained
   evaluator.maybe_eval(0, generate)                                 # before the first update
   for step in range(1, config.total_steps + 1):
       ...                                                           # base method: loss.backward()
       grip.step()                                                   # GRIP: g = g_u + lambda * g_r
       optimizer.step()
       evaluator.maybe_eval(step, generate)                          # on the config's schedule
   evaluator.finalize(config.total_steps)
   ```

   Each evaluation generates the same prompts with the same seeds and appends retain FID, retain CLIP score and
   the forget score to `runs/<run>/trajectory.jsonl`. Forget scores: ImageNet ResNet-50 accuracy on *church*
   (Imagenette), CLIP probability of *car* (COCO), GIPHY Celebrity Detector accuracy (celebrities). The detector
   is installed separately, see `GcdRecognizer` in `stability_gap/t2i/recognizers.py`.

3. **Summarize** the runs (tau = 5 FID; `--base-run` gives the base method's runs for the erasure threshold of
   RC):

   ```bash
   uv run python -m stability_gap.metrics_t2i runs/esd_x_grip_seed*/trajectory.jsonl --base-run runs/esd_x_seed*/trajectory.jsonl
   ```

## Image classifiers

Apply `methods/image_classification/{scrub,salun}.md` to the original SCRUB or SalUn repository. The changes
build the forget/retain split (`stability_gap.cls.build_split`), wrap the base optimizer with GRIP
(`grip.classification`), and evaluate retain and forget accuracy after every step
(`stability_gap.cls.ClassifierEvaluator`). Then:

```bash
uv run python -m stability_gap.metrics_cls runs/scrub_grip_seed*/trajectory.jsonl --tau 1.3
```

## Settings used in the paper

* GRIP: beta = 0.9 for the moving average; text-to-image replay batch B = 8 (SD1.5) or 4 (FLUX.1-dev), 10% empty
  captions; classifiers B = 128 with micro-batches of 32. These are the defaults.
* Evaluation protocols (images per evaluation, sampler, schedule, precision): `configs/t2i/*.json`.
* Base-method hyperparameters: at the top of each file in `methods/`.
