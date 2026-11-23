# SCRUB (image classification) + GRIP

Upstream: https://github.com/meghdadk/SCRUB at commit `98ffb1196ffbec2665092598c13ad3b6ec3d095d`. SCRUB is driven
from the notebooks (`large_scale_unlearning.ipynb`, section "SCRUB Forgetting"; `small_scale_unlearning.ipynb` has
the same cells); the update itself is `train_distill` in `thirdparty/repdistiller/helper/loops.py`.

The paper's runs used this `train_distill` with change 1 and a script transcription of the notebook cells below
with the same changes (split, GRIP wrapping SCRUB's optimizer, evaluation after every optimizer step).

## 1. `thirdparty/repdistiller/helper/loops.py`: per-step callback in `train_distill`

Original:
```python
def train_distill(epoch, train_loader, module_list, swa_model, criterion_list, optimizer, opt, split, quiet=False):
    """One epoch distillation"""
```
Replacement:
```python
def train_distill(epoch, train_loader, module_list, swa_model, criterion_list, optimizer, opt, split, quiet=False,
                  on_step=None):
    """One epoch distillation; ``on_step(model_s)`` runs right after every ``optimizer.step()``"""
```

Original:
```python
        optimizer.zero_grad()
        loss.backward()
        #nn.utils.clip_grad_value_(model_s.parameters(), clip)
        optimizer.step()
```
Replacement:
```python
        optimizer.zero_grad()
        loss.backward()
        #nn.utils.clip_grad_value_(model_s.parameters(), clip)
        optimizer.step()               # with GRIP: GripOptimizer.step() = grip.apply(), then SCRUB's step

        if on_step is not None:
            on_step(model_s)
```

## 2. `large_scale_unlearning.ipynb`: run settings (end of the SCRUB hyperparameter cell)

Original:
```python
args.sgda_weight_decay = 5e-4
args.sgda_momentum = 0.9
```
Replacement:
```python
args.sgda_weight_decay = 5e-4
args.sgda_momentum = 0.9
case, forget_ratio = "random", 0.1      # or "class": forget class_to_forget (= args.forget_class)
max_steps = 150                         # optimizer steps of the run, ascent and descent together
use_grip = True
```

## 3. `large_scale_unlearning.ipynb`: paper split, evaluator and GRIP (new code after the cell that moves the modules to the GPU)

Original (cell after the optimizer cell):
```python
module_list.append(model_t)

if torch.cuda.is_available():
    module_list.cuda()
    criterion_list.cuda()
```
Replacement:
```python
module_list.append(model_t)

if torch.cuda.is_available():
    module_list.cuda()
    criterion_list.cuda()

from grip.classification import GRIP, GripOptimizer, heldout_pool_indices
from stability_gap.cls import ClassifierEvaluator, build_split

# paper protocol: forget/retain split and fixed evaluation sets of stability_gap.cls (replaces the marked split)
train_set, test_set = train_loader_full.dataset, test_loader_full.dataset
split = build_split(train_set.targets, test_set.targets, case, forget_class=class_to_forget,
                    forget_ratio=forget_ratio, seed=seed, eval_subset=5000)
retain_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_set, split.train_retain),
                                            batch_size=args.sgda_batch_size, shuffle=True)
forget_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_set, split.train_forget),
                                            batch_size=args.del_batch_size, shuffle=True)
evaluator = ClassifierEvaluator.from_split(f"runs/scrub_seed{seed}", split, train_set, test_set)

if use_grip:
    # theta_0 = SCRUB's own frozen teacher; every optimizer.step() of train_distill (max and min passes) first
    # turns p.grad = g_u into g_u + lambda g_r, SCRUB's optimizer and LR schedule are unchanged
    grip = GRIP(model_s, model_t, train_set, heldout_pool_indices(split), batch_size=128, seed=seed,
                micro_batch=32)
    optimizer = GripOptimizer(optimizer, grip)
```

## 4. `large_scale_unlearning.ipynb`: the SCRUB loop (evaluation at step 0 and after every optimizer step)

Original:
```python
for epoch in range(1, args.sgda_epochs + 1):
    ...
    maximize_loss = 0
    if epoch <= args.msteps:
        maximize_loss = train_distill(epoch, forget_loader, module_list, None, criterion_list, optimizer, args, "maximize")
    train_acc, train_loss = train_distill(epoch, retain_loader, module_list, None, criterion_list, optimizer, args, "minimize")
```
Replacement:
```python
class StepBudget(Exception):
    pass

state = {"step": 0}
def on_step(model):
    state["step"] += 1
    evaluator.maybe_eval(state["step"], model)
    if state["step"] >= max_steps:
        raise StepBudget

evaluator.maybe_eval(0, model_s)            # a_0 and phi_0, before the first update
try:
    for epoch in range(1, args.sgda_epochs + 1):
        ...
        maximize_loss = 0
        if epoch <= args.msteps:
            maximize_loss = train_distill(epoch, forget_loader, module_list, None, criterion_list, optimizer, args,
                                          "maximize", on_step=on_step)
        train_acc, train_loss = train_distill(epoch, retain_loader, module_list, None, criterion_list, optimizer,
                                              args, "minimize", on_step=on_step)
except StepBudget:
    pass
evaluator.finalize()
if use_grip:
    grip.save(f"runs/scrub_seed{seed}")
```
(The lines elided with `...` stay as they are, indented by one level.)

Metrics of a run: `python -m stability_gap.metrics_cls runs/scrub_seed<seed>/trajectory.jsonl --tau 1.3`.
