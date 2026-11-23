# ESD-x on Stable Diffusion v1.5: GRIP and in-loop evaluation

Upstream: https://github.com/rohitgandikota/erasing at commit `2ff19a10d6084fababbdcb75e10deb56bd21fddb`
(diffusers-based trainer). Run from the upstream root with this repository on `PYTHONPATH` (the configs'
`data_dir` is relative to the working directory).

`esd_x_flux.md` patches the same trainer: changes 1, 2, 4 and 5 are identical in both files, change 3 adds the
family's `setup_<family>` function (apply both files' change 3 to train both families).

Paper runs: `--train_method esd-x --negative_guidance 2 --iterations 300`, lr `1e-4` (Imagenette), `2e-4` (COCO),
`1.5e-4` (celebrities, `--erase_concepts_from data/celebrity/forget_prompts.json`), seeds 42, 43, 44, the
upstream defaults otherwise (50 DDIM steps and guidance 3 to sample `x_t`, batch 1, 512 px). `--grip` gives the
GRIP arm (B = 8, micro-batch 4, rho = 0.1, beta = 0.9); without it the same command is the baseline.

## 1. `utils/esd_trainer.py`: configuration fields

Original:
```python
    gradient_checkpointing: bool = False
    allow_tf32: bool = False
```
Replacement:
```python
    gradient_checkpointing: bool = False
    allow_tf32: bool = False
    seed: int = 42
    eval_config: Optional[Any] = None        # stability_gap.t2i.EvalConfig
    grip: bool = False
    replay_manifest: Optional[str] = None    # data/<scenario>/replay.jsonl
    erase_concepts: Optional[list] = None    # several concepts: one drawn per update (celebrities)
```

## 2. `utils/esd_trainer.py`: seeds, evaluator, GRIP and the optimizer for both families

Original:
```python
def run_esd_training(config: ESDConfig) -> str:
    adapter = get_adapter(config.family)
```
Replacement:
```python
def run_esd_training(config: ESDConfig) -> str:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    adapter = get_adapter(config.family)
```

Original:
```python
    optimizer = torch.optim.Adam(prepared.parameters(), lr=learning_rate)
    context = adapter.prepare_context(pipe, config)
```
Replacement:
```python
    import dataclasses

    from grip.diffusion import MasterAdam
    from stability_gap.t2i import T2IEvaluator

    if adapter.family == "flux":       # fp32 master weights and Adam state on the host
        optimizer = MasterAdam(prepared.parameters(), lr=learning_rate)
    else:
        optimizer = torch.optim.Adam(prepared.parameters(), lr=learning_rate)
    contexts = []
    for concept in config.erase_concepts or [config.erase_concept]:
        pipe.to(config.device)          # prepare_context offloads the text encoders
        contexts.append(adapter.prepare_context(pipe, dataclasses.replace(config, erase_concept=concept)))
    draw = random.Random(f"{config.seed}|concept-sampling")
    schedule = [draw.randrange(len(contexts)) if len(contexts) > 1 else 0 for _ in range(config.iterations)]
    setup = setup_sd if adapter.family == "sd" else setup_flux
    grip, generate = setup(pipe, prepared, contexts[0], config, optimizer)
    evaluator = T2IEvaluator(config.eval_config)
    evaluator.maybe_eval(0, generate)
```

## 3. `utils/esd_trainer.py`: GRIP and sampler for SD (theta_0 = the base parameters swapped in)

Original:
```python
def run_esd_training(config: ESDConfig) -> str:
```
Replacement:
```python
def setup_sd(pipe, prepared, context, config, optimizer):
    """(GRIP or None, generate) for SD ESD. theta_0 = the untrained parameters (``prepared.use_base()``)."""
    from diffusers import DDPMScheduler
    from grip.diffusion import GRIP, ReplayPool
    from stability_gap.t2i import diffusers_generate

    unet = prepared.component
    sample = diffusers_generate(pipe, **config.eval_config.generate_kwargs())

    def generate(prompts, seeds):
        prepared.use_student()
        pipe.to(config.device)          # VAE and text encoder were offloaded by prepare_context
        return sample(prompts, seeds)   # eval mode, DPM-Solver++ and train mode restored inside

    if not config.grip:
        return None, generate
    pipe.to(config.device)

    def call(x_t, t, embeds):
        return unet(x_t, t, encoder_hidden_states=embeds, return_dict=False)[0]

    def student_forward(x_t, t, embeds):
        prepared.use_student()
        unet.train()
        return call(x_t, t, embeds)

    def teacher_forward(x_t, t, embeds):
        prepared.use_base()
        unet.eval()
        try:
            return call(x_t, t, embeds)
        finally:
            prepared.use_student()
            unet.train()

    def encode_text(texts):
        return pipe.encode_prompt(prompt=list(texts), device=config.device, num_images_per_prompt=1,
                                  do_classifier_free_guidance=False)[0]

    grip = GRIP(list(prepared.parameters()), ReplayPool.from_manifest(config.replay_manifest), "sd",
                vae=pipe.vae, encode_text=encode_text, student_forward=student_forward,
                teacher_forward=teacher_forward, noise_scheduler=DDPMScheduler.from_config(pipe.scheduler.config),
                batch_size=8, micro_batch=4, uncond_frac=0.1, beta=0.9, seed=config.seed, device=config.device,
                resolution=context["resolution"])
    return grip, generate


def run_esd_training(config: ESDConfig) -> str:
```

## 4. `utils/esd_trainer.py`: GRIP between backward and `optimizer.step()`, evaluation after every update

Original:
```python
    for _ in pbar:
        optimizer.zero_grad(set_to_none=True)
        step_result = adapter.training_step(pipe, prepared, context, config)
        loss = F.mse_loss(step_result.model_pred.float(), step_result.target.float())
        loss.backward()
        optimizer.step()
```
Replacement:
```python
    for iteration in pbar:
        optimizer.zero_grad(set_to_none=True)
        step_result = adapter.training_step(pipe, prepared, contexts[schedule[iteration]], config)
        loss = F.mse_loss(step_result.model_pred.float(), step_result.target.float())
        loss.backward()
        if grip is not None:
            grip.step()
        optimizer.step()
        evaluator.maybe_eval(iteration + 1, generate)
```

Original:
```python
    prepared.use_student()
    checkpoint_path = adapter.build_checkpoint_path(config)
```
Replacement:
```python
    prepared.use_student()
    evaluator.finalize(config.iterations)
    checkpoint_path = adapter.build_checkpoint_path(config)
```

## 5. `esd_sd.py`: flags (fp32 training, seed, evaluation, GRIP)

Original:
```python
    parser.add_argument("--device", help="device to train on", type=str, default="cuda:0")
    return parser
```
Replacement:
```python
    parser.add_argument("--device", help="device to train on", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_config", required=True, help="configs/t2i/<scenario>_sd15.json")
    parser.add_argument("--output_dir", required=True, help="run folder (trajectory.jsonl, summary.json)")
    parser.add_argument("--grip", action="store_true")
    parser.add_argument("--replay_manifest", default=None, help="data/<scenario>/replay.jsonl")
    parser.add_argument("--erase_concepts_from", default=None, help="forget prompt set: one concept per update")
    return parser
```

Original:
```python
        device=args.device,
        torch_dtype=torch.bfloat16,
    )
```
Replacement:
```python
        device=args.device,
        torch_dtype=torch.float32,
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
