# EraseDiff on Stable Diffusion v1.5: GRIP and in-loop evaluation

Upstream: https://github.com/JingWu321/EraseDiff at commit `14f4e984326b34625111adb71a232571709458e1`,
`sd/train_scripts/erasediff_cls.py` (CompVis `LatentDiffusion`). Run from `sd/` with this repository on
`PYTHONPATH` (the configs' `data_dir` is relative to the working directory). The paper's runs used an equivalent
diffusers re-implementation of this loop with the same changes (each forget step takes the next forget batch in
loader order instead of the loader's first batch); here `--ckpt_path` is a CompVis checkpoint of the start model
(`{"state_dict": ..., "global_step": 0}`, e.g. from diffusers' `scripts/convert_diffusers_to_original_stable_diffusion.py`)
and `--diffusers_model` the same model in diffusers format, used for sampling.

Paper runs: `--train_method full --batch_size 16 --K_steps 1 --lambda_bome 1`, pseudo prompt "a photo of a
pokemon", lr / rounds (`--epochs`) `2e-5` / 2 (Imagenette), `1e-4` / 6 (COCO), `5e-5` / 8 (celebrities), i.e.
118, 78 and 400 outer updates (`total_steps` of the config), seeds 42, 43, 44. Forget data:
`data/<scenario>/forget_train.jsonl` (celebrities: 8 images generated per erased name, captioned "A portrait of
<name>"); remain data: the replay pairs `replay.jsonl`. Only outer updates are training steps (evaluation, GRIP).
`--replay_manifest` gives the GRIP arm (B = 8, micro-batch 4, rho = 0.1, beta = 0.9); without it the same command
is the baseline.

## 1. Imports and the CompVis helper (evaluator, sampler, GRIP)

Original:
```python
from train_scripts.convertModels import savemodelDiffusers
```
Replacement:
```python
from train_scripts.convertModels import convert_ldm_unet_checkpoint, create_unet_diffusers_config, savemodelDiffusers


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

## 2. `erasediff`: arguments and setup (theta_0 copied before the first round)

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
        model, parameters, method="erasediff", eval_config_path=eval_config_path, output_dir=output_dir,
        diffusers_model=diffusers_model, config_path=config_path, image_size=image_size, device=device,
        replay_manifest=replay_manifest, seed=seed)
```

## 3. Training loop: step 0, GRIP on the outer updates only, evaluation after every outer update

Original:
```python
    step = 0
    for epoch in range(unl_eps):
```
Replacement:
```python
    step = 0
    evaluator.maybe_eval(0, generate)
    for epoch in range(unl_eps):
```

Original (outer update; the inner forgetting passes stay unchanged):
```python
                                print(n)
                    optimizer.step()
                    step += 1
```
Replacement:
```python
                                print(n)
                    if grip is not None:    # g_u = gradient of L_remain + lambda (L_f - f*)
                        grip.step()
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
        None,
```
Replacement:
```python
    evaluator.finalize(step)
    model.eval()
    save_model(
        model,
        name,
        None,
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
