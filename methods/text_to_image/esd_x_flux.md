# ESD-x on FLUX.1-dev: GRIP and in-loop evaluation

Upstream: https://github.com/rohitgandikota/erasing at commit `2ff19a10d6084fababbdcb75e10deb56bd21fddb`
(diffusers-based trainer). Run from the upstream root with this repository on `PYTHONPATH` (the configs'
`data_dir` is relative to the working directory).

`esd_x_sd15.md` patches the same trainer: apply its changes 1, 2, 4 and 5 (shared by both families; change 2
already selects `MasterAdam`, fp32 master weights and Adam state on the host, for FLUX), then the two changes
below.

Paper runs: `--train_method esd-x --negative_guidance 2 --gradient_checkpointing`, iterations / lr 2000 / `3e-6`
(Imagenette), 1000 / `1e-4` (COCO), 1000 / `1e-4` (celebrities, `--erase_concepts_from
data/celebrity/forget_prompts.json`), seeds 42, 43, 44, the upstream defaults otherwise (28 steps, `max_sequence_length` 512, 512 px).

## 3. `utils/esd_trainer.py`: GRIP on the fp32 masters and sampler for FLUX (theta_0 = the base parameters)

Original:
```python
def run_esd_training(config: ESDConfig) -> str:
```
Replacement:
```python
def setup_flux(pipe, prepared, context, config, optimizer):
    """(GRIP or None, generate) for FLUX ESD; ``optimizer`` is the ``MasterAdam`` of change 2."""
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
    from grip.diffusion import GRIP, PromptCache, ReplayPool, flux_transformer_forward
    from stability_gap.t2i import diffusers_generate

    transformer = prepared.component
    with torch.random.fork_rng(devices=[]):    # loading must not move the global generators
        pipe.vae = AutoencoderKL.from_pretrained(config.base_model_id, subfolder="vae", torch_dtype=config.torch_dtype)
    pipe.vae.requires_grad_(False)              # the training pipeline is latent-only (vae=None)
    sample = diffusers_generate(pipe, **config.eval_config.generate_kwargs())

    def generate(prompts, seeds):
        prepared.use_student()
        pipe.to(config.device)                  # text encoders were offloaded by prepare_context
        return sample(prompts, seeds)

    if not config.grip:
        return None, generate
    with torch.random.fork_rng(devices=[]):
        vae = AutoencoderKL.from_pretrained(config.base_model_id, subfolder="vae", torch_dtype=torch.float32)
    vae = vae.requires_grad_(False).to(config.device).eval()
    pool = ReplayPool.from_manifest(config.replay_manifest)
    encoders = [pipe.text_encoder, pipe.text_encoder_2]
    for module in encoders:
        module.to(config.device)

    def encode(texts):
        return pipe.encode_prompt(list(texts), prompt_2=list(texts), device=config.device, num_images_per_prompt=1,
                                  max_sequence_length=config.max_sequence_length)

    prompts = PromptCache(encode, pool.captions)   # every replay caption and "" encoded once
    offload_modules_to_cpu(config.device, *encoders)

    def student_forward(x_t, t, cond):
        prepared.use_student()
        transformer.train()
        return flux_transformer_forward(transformer, x_t, t, cond, config.torch_dtype)

    def teacher_forward(x_t, t, cond):
        prepared.use_base()
        transformer.eval()
        try:
            return flux_transformer_forward(transformer, x_t, t, cond, config.torch_dtype)
        finally:
            prepared.use_student()
            transformer.train()

    grip = GRIP(list(prepared.parameters()), pool, "flux", vae=vae, encode_text=prompts,
                student_forward=student_forward, teacher_forward=teacher_forward,
                noise_scheduler=FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config),
                batch_size=4, micro_batch=1, uncond_frac=0.1, beta=0.9, seed=config.seed, device=config.device,
                resolution=context["resolution"], master_params=optimizer.master, dtype=config.torch_dtype)
    return grip, generate


def run_esd_training(config: ESDConfig) -> str:
```

## 5b. `esd_flux.py`: flags (seed, evaluation, GRIP)

Original:
```python
        action="store_true",
    )
    return parser
```
Replacement:
```python
        action="store_true",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_config", required=True, help="configs/t2i/<scenario>_flux.json")
    parser.add_argument("--output_dir", required=True, help="run folder (trajectory.jsonl, summary.json)")
    parser.add_argument("--grip", action="store_true")
    parser.add_argument("--replay_manifest", default=None, help="data/<scenario>/replay.jsonl")
    parser.add_argument("--erase_concepts_from", default=None, help="forget prompt set: one concept per update")
    return parser
```

Original:
```python
        allow_tf32=args.allow_tf32,
    )
```
Replacement:
```python
        allow_tf32=args.allow_tf32,
        seed=args.seed,
        eval_config=EvalConfig.from_json(args.eval_config, output_dir=args.output_dir, method="esd_x"),
        grip=args.grip,
        replay_manifest=args.replay_manifest,
        erase_concepts=PromptSet.load(args.erase_concepts_from).concepts() if args.erase_concepts_from else None,
    )
```

Original:
```python
from utils.esd_trainer import ESDConfig, run_esd_training
```
Replacement:
```python
from utils.esd_trainer import ESDConfig, run_esd_training
from stability_gap.t2i import EvalConfig, PromptSet
```
