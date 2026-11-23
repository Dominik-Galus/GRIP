# UnHype on FLUX.1-dev: GRIP and in-loop evaluation

Upstream: the authors' public UnHype repository (URL withheld for review anonymity) at commit
`d0e8eace9744f6e2683e6f6b1426002411f9961e`,
`backends/flux_train.py` (run through `train.py --config <yaml>`). The upstream repository has no licence file, so
only a few lines of context are quoted per change. Run from the upstream root with this repository on
`PYTHONPATH` (the configs' `data_dir` is relative to the working directory). The paper's runs used an equivalent
re-implementation of this loop on stock diffusers with the same changes.

Paper runs (YAML keys): `rank: 4`, `lora_alpha: 0.5`, `hyper_train_steps: 300`, `internal_lr: 1.0e-03`,
`negative_guidance: 0.75`, `retain_steps_per_remove: 3`, `min_retain_sample: 300`, `step_size: [2000, 5000]`,
`gamma: 0.5`, `augment_target: true`, `learning_rate_retain: 6.0e-05`;
`concepts` / `mapping_concept` / `learning_rate_remove` / `max_train_steps`: `[church]` / `[building]` / `3.0e-06`
/ 4000 (Imagenette), `[car]` / `[vehicle]` / `2.0e-04` / 600 (COCO), the 100 erased names / "a photo of a person"
for each / `8.0e-05` / 1000 (celebrities); `retain_csv_path`: a CSV whose `prompt` column holds the captions of
`data/coco/replay.jsonl`; `seed`: 42, 43, 44. New keys: `eval_config` (`configs/t2i/<scenario>_flux.json`),
`eval_output_dir`, and `grip: true` with `replay_manifest` (`data/<scenario>/replay.jsonl`) for the GRIP arm
(B = 4, micro-batch 1, rho = 0.1, beta = 0.9). GRIP acts on the removal step only; the three retain steps are
unchanged.

## 1. Imports

Original:
```python
from hyper_lora import HyperLoRALinear, HypernetworkManager, inject_hyper_lora
```
Replacement:
```python
from hyper_lora import HyperLoRALinear, HypernetworkManager, inject_hyper_lora
import diffusers
from grip.diffusion import GRIP, PromptCache, ReplayPool, flux_transformer_forward
from stability_gap.t2i import EvalConfig, T2IEvaluator, diffusers_generate
```

## 2. Evaluator, sampler and GRIP, before the loop

Original:
```python
    diag_pipe.set_progress_bar_config(disable=True)
```
Replacement:
```python
    diag_pipe.set_progress_bar_config(disable=True)

    # Evaluation pipeline: stock flow-matching scheduler , the live transformer with its HyperLoRA.
    eval_config = EvalConfig.from_json(config["eval_config"], output_dir=config["eval_output_dir"], method="unhype")
    evaluator = T2IEvaluator(eval_config)
    vae_bf16 = diffusers.AutoencoderKL.from_pretrained(pretrained_model_name_or_path, subfolder="vae",
                                                       torch_dtype=weight_dtype).to(accelerator.device)
    vae_bf16.requires_grad_(False)
    eval_pipe = FluxPipeline(
        transformer=base, vae=vae_bf16, text_encoder=text_encoder_one, tokenizer=tokenizer_one,
        text_encoder_2=text_encoder_two, tokenizer_2=tokenizer_two,
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(pretrained_model_name_or_path,
                                                                           subfolder="scheduler"))
    sample = diffusers_generate(eval_pipe, **eval_config.generate_kwargs())
    hyper_time = float(hyper_train_steps)       # evaluation at the terminal hyper-time

    def generate(prompts, seeds):
        """Every transformer forward regenerates the HyperLoRA from its prompts' fp32 CLIP pooler."""
        encode, captured = eval_pipe.encode_prompt, {}

        def encode_bf16(*args, **kwargs):
            with torch.autocast(device_type=accelerator.device.type, enabled=False):
                embeds, pooled, ids = encode(*args, **kwargs)
            captured["pooled"] = pooled.float()
            return embeds.to(weight_dtype), pooled.to(weight_dtype), ids

        def condition(module, args, kwargs):
            pooled = captured["pooled"]
            times = torch.full((len(pooled),), hyper_time, device=pooled.device)
            base.hyper.set_context(pooled, times)
            with torch.autocast(device_type=pooled.device.type, enabled=False):
                base.hyper.compute_and_cache_loras(pooled, times)
            return args, kwargs

        eval_pipe.encode_prompt = encode_bf16
        handle = base.register_forward_pre_hook(condition, with_kwargs=True)
        try:
            return sample(prompts, seeds)
        finally:
            handle.remove()
            eval_pipe.encode_prompt = encode
            base.hyper.lora_weights_cache.clear()

    grip = None
    if config.get("grip", False):
        pool = ReplayPool.from_manifest(config["replay_manifest"])

        def encode_texts(texts):              # one caption at a time, T5 at 256 tokens, as UnHype encodes
            parts = [eval_pipe.encode_prompt(t, prompt_2=t, device=accelerator.device, num_images_per_prompt=1,
                                             max_sequence_length=256) for t in texts]
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), parts[0][2]

        def student_forward(x_t, t, cond):    # the evaluated function: HyperLoRA at terminal hyper-time
            pooled = cond.pooled.float()
            base.hyper.compute_and_cache_loras(pooled, torch.full((len(pooled),), hyper_time, device=pooled.device))
            return flux_transformer_forward(model, x_t, t, cond, weight_dtype)

        def teacher_forward(x_t, t, cond):    # theta_0: the base transformer, HyperLoRA off
            with base.hyper.no_lora():
                return flux_transformer_forward(model, x_t, t, cond, weight_dtype)

        grip = GRIP([p for p in base.parameters() if p.requires_grad], pool, "flux", vae=vae_bf16,
                    encode_text=PromptCache(encode_texts, pool.captions), student_forward=student_forward,
                    teacher_forward=teacher_forward, noise_scheduler=eval_pipe.scheduler, batch_size=4,
                    micro_batch=1, uncond_frac=0.1, beta=0.9, seed=seed, device=accelerator.device,
                    resolution=resolution, dtype=weight_dtype)
    evaluator.maybe_eval(0, generate)
```

## 3. GRIP between the removal backward and the removal Adam step

Original:
```python
            loss_remove_log = loss_remove.clone().detach()

            if accelerator.sync_gradients:
```
Replacement:
```python
            loss_remove_log = loss_remove.clone().detach()
            if grip is not None:            # g_u = auxiliary + removal gradient of the hypernetwork
                base.hyper.lora_weights_cache.clear()
                grip.step()
                base.hyper.lora_weights_cache.clear()

            if accelerator.sync_gradients:
```

## 4. Evaluation after every update (removal step and three retain steps)

Original:
```python
            loss_retain_log = loss_retain_total / max(1, retain_steps_per_remove)

        # Gather loss across devices
```
Replacement:
```python
            loss_retain_log = loss_retain_total / max(1, retain_steps_per_remove)

        evaluator.maybe_eval(iteration + 1, generate)
        # Gather loss across devices
```

Original:
```python
    # Save cache if it was modified (lazy caching added new embeddings)
```
Replacement:
```python
    evaluator.finalize(max_train_steps)
    # Save cache if it was modified (lazy caching added new embeddings)
```
