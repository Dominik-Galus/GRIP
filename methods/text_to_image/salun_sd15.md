# SalUn on Stable Diffusion v1.5: GRIP and in-loop evaluation

Upstream: https://github.com/OPTML-Group/Unlearn-Saliency at commit `a6e89fd17ff737c24c6aa16c9574469a234ffd91`,
`SD/train-scripts/random_label.py` (CompVis `LatentDiffusion`; the mask comes from `generate_mask.py`, unchanged).
Run from `SD/train-scripts` with this repository on `PYTHONPATH` (the configs' `data_dir` is relative to the
working directory). The paper's runs used an equivalent diffusers re-implementation of this loop with the same
changes; here `--ckpt_path` is a CompVis checkpoint of the start model (`{"state_dict": ..., "global_step": 0}`,
e.g. from diffusers' `scripts/convert_diffusers_to_original_stable_diffusion.py`) and `--diffusers_model` the same
model in diffusers format, used for sampling.

Paper runs: `--train_method full --batch_size 8`, mask of the 50% most salient U-Net weights, lr / alpha
`1e-5` / 0.5 (Imagenette, COCO), `2e-5` / 0.1 (celebrities), updates = `total_steps` of the config (590, 590,
600; `--epochs` large enough), seeds 42, 43, 44. Forget data: `data/<scenario>/forget_train.jsonl` (celebrities:
8 images generated per erased name, captioned "A portrait of <name>"); remain data: the replay pairs
`replay.jsonl`; pseudo prompt: the next Imagenette class, the next COCO category not annotated in the forget
images, "A portrait of a person" (celebrities). `--replay_manifest` gives the GRIP arm (B = 8, micro-batch 4,
rho = 0.1, beta = 0.9); without it the same command is the baseline.

## 1. Imports and the CompVis helper (evaluator, sampler, GRIP)

Original:
```python
from convertModels import savemodelDiffusers
```
Replacement:
```python
from convertModels import convert_ldm_unet_checkpoint, create_unet_diffusers_config, savemodelDiffusers


def compvis_grip_and_eval(model, parameters, *, method, eval_config_path, output_dir, diffusers_model, config_path,
                          image_size, device, replay_manifest=None, seed=42):
    """(GRIP or None, evaluator, generate, eval config) for a CompVis ``LatentDiffusion`` trained in place."""
    import copy

    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from omegaconf import OmegaConf

    from grip.diffusion import GRIP, ReplayPool
    from stability_gap.t2i import EvalConfig, T2IEvaluator, diffusers_generate

    eval_config = EvalConfig.from_json(eval_config_path, output_dir=output_dir, method=method)
    unet_config = create_unet_diffusers_config(OmegaConf.load(config_path), image_size=image_size)
    unet_config["upcast_attention"] = False
    pipe = StableDiffusionPipeline.from_pretrained(diffusers_model, safety_checker=None).to(device)
    sample = diffusers_generate(pipe, **eval_config.generate_kwargs())

    def generate(prompts, seeds):    # diffusers sampling from the current CompVis U-Net weights
        pipe.unet.load_state_dict(convert_ldm_unet_checkpoint(model.state_dict(), unet_config))
        return sample(prompts, seeds)

    grip = None
    if replay_manifest:
        teacher = copy.deepcopy(model.model).requires_grad_(False).eval()    # frozen theta_0
        grip = GRIP(parameters, ReplayPool.from_manifest(replay_manifest), "sd",
                    vae=lambda x: model.first_stage_model.encode(x).mean * model.scale_factor,
                    encode_text=model.get_learned_conditioning,
                    student_forward=lambda x_t, t, c: model.apply_model(x_t, t, c),
                    teacher_forward=lambda x_t, t, c: teacher(x_t, t, c_crossattn=[c]),
                    noise_scheduler=DDPMScheduler(beta_start=0.00085, beta_end=0.012,
                                                  beta_schedule="scaled_linear", num_train_timesteps=1000),
                    batch_size=8, micro_batch=4, uncond_frac=0.1, beta=0.9, seed=seed, device=device,
                    resolution=image_size)
    return grip, T2IEvaluator(eval_config), generate, eval_config
```

## 2. `certain_label`: arguments and setup

Original:
```python
    image_size=512,
    ddim_steps=50,
):
```
Replacement:
```python
    image_size=512,
    ddim_steps=50,
    *,
    eval_config_path,
    output_dir,
    diffusers_model,
    replay_manifest=None,
    seed=42,
):
```

Original:
```python
    optimizer = torch.optim.Adam(parameters, lr=lr)
```
Replacement:
```python
    optimizer = torch.optim.Adam(parameters, lr=lr)
    grip, evaluator, generate, eval_config = compvis_grip_and_eval(
        model, parameters, method="salun", eval_config_path=eval_config_path, output_dir=output_dir,
        diffusers_model=diffusers_model, config_path=config_path, image_size=image_size, device=device,
        replay_manifest=replay_manifest, seed=seed)
```

## 3. Training loop: step 0, update budget, GRIP on the masked gradients, evaluation after every update

Original:
```python
    for epoch in range(epochs):
        remain_iter = iter(remain_dl)
        with tqdm(total=len(forget_dl)) as time:
            for i, (forget_images, forget_labels) in enumerate(forget_dl):
                optimizer.zero_grad()
```
Replacement:
```python
    step = 0
    evaluator.maybe_eval(0, generate)
    for epoch in range(epochs):
        if step == eval_config.total_steps:
            break
        remain_iter = iter(remain_dl)
        with tqdm(total=len(forget_dl)) as time:
            for i, (forget_images, forget_labels) in enumerate(forget_dl):
                if step == eval_config.total_steps:
                    break
                optimizer.zero_grad()
```

Original:
```python
                if mask_path:
                    for n, p in model.named_parameters():
                        if p.grad is not None:
                            p.grad *= mask[n.split("model.diffusion_model.")[-1]].to(
                                device
                            )

                optimizer.step()
```
Replacement:
```python
                def apply_mask():
                    if mask_path:
                        for n, p in model.named_parameters():
                            if p.grad is not None:
                                p.grad *= mask[n.split("model.diffusion_model.")[-1]].to(
                                    device
                                )

                apply_mask()
                if grip is not None:    # g = M * (g_u + lambda g_r): norms of the masked gradients
                    grip.step(after_replay_backward=apply_mask)
                optimizer.step()
                step += 1
                evaluator.maybe_eval(step, generate)
```

Original:
```python
    model.eval()
    save_model(
        model,
        name,
        epoch,
```
Replacement:
```python
    evaluator.finalize(step)
    model.eval()
    save_model(
        model,
        name,
        epoch,
```

## 4. Command line

Original:
```python
    args = parser.parse_args()
```
Replacement:
```python
    parser.add_argument("--eval_config", required=True, help="configs/t2i/<scenario>_sd15.json")
    parser.add_argument("--output_dir", required=True, help="run folder (trajectory.jsonl, summary.json)")
    parser.add_argument("--diffusers_model", required=True, help="the start model in diffusers format")
    parser.add_argument("--replay_manifest", default=None, help="data/<scenario>/replay.jsonl: GRIP on")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import random

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
```

Original:
```python
        image_size,
        ddim_steps,
    )
```
Replacement:
```python
        image_size,
        ddim_steps,
        eval_config_path=args.eval_config,
        output_dir=args.output_dir,
        diffusers_model=args.diffusers_model,
        replay_manifest=args.replay_manifest,
        seed=args.seed,
    )
```
