# SalUn (image classification) + GRIP

Upstream: https://github.com/OPTML-Group/Unlearn-Saliency at commit `a6e89fd17ff737c24c6aa16c9574469a234ffd91`,
directory `Classification/` (SalUn = `main_random.py --unlearn RL --mask_path <saliency mask>`; the mask comes from
`generate_mask.py`). Paths below are relative to `Classification/`.

The paper's runs used an equivalent re-implementation of this loop (same saliency mask, random-label step, SGD and
schedule) with the same changes: split, GRIP after the saliency mask, evaluation after every optimizer step.

## 1. `arg_parser.py`: flags of the split, the step budget and GRIP

Original:
```python
    parser.add_argument("--mask_path", default=None, type=str, help="the path of saliency map")

    return parser.parse_args()
```
Replacement:
```python
    parser.add_argument("--mask_path", default=None, type=str, help="the path of saliency map")
    parser.add_argument("--case", default="random", choices=["class", "random"])
    parser.add_argument("--forget_class", default=0, type=int)
    parser.add_argument("--forget_ratio", default=0.1, type=float)
    parser.add_argument("--eval_subset", default=5000, type=int)
    parser.add_argument("--unlearn_steps", default=0, type=int, help="stop after this many updates (0 = all epochs); set --unlearn_epochs high enough")
    from grip.classification import add_grip_args
    add_grip_args(parser)              # --grip --grip-batch 128 --grip-micro-batch 32 --grip-beta 0.9 --grip-pool

    return parser.parse_args()
```

## 2. `main_random.py` and `generate_mask.py`: paper split (same change in both files)

The forget set of the saliency mask and of unlearning must be the same, so both scripts get this split.

Original:
```python
    unlearn_data_loaders = OrderedDict(
        retain=retain_loader, forget=forget_loader, val=val_loader, test=test_loader
    )
```
Replacement:
```python
    # paper protocol: forget/retain split and fixed evaluation sets of stability_gap.cls, no augmentation
    from stability_gap.cls import build_split
    train_set = copy.deepcopy(train_loader_full.dataset)
    train_set.transform = test_loader.dataset.transform
    test_set = test_loader.dataset
    split = build_split(train_set.targets, test_set.targets, args.case, forget_class=args.forget_class,
                        forget_ratio=args.forget_ratio, seed=args.seed, eval_subset=args.eval_subset)
    forget_dataset = torch.utils.data.Subset(train_set, split.train_forget)
    retain_dataset = torch.utils.data.Subset(train_set, split.train_retain)
    forget_loader = replace_loader_dataset(forget_dataset, seed=seed, shuffle=True)
    retain_loader = replace_loader_dataset(retain_dataset, seed=seed, shuffle=True)
    unlearn_data_loaders = OrderedDict(
        retain=retain_loader, forget=forget_loader, val=val_loader, test=test_loader
    )
```

## 3. `main_random.py`: evaluator and GRIP

Original:
```python
        unlearn_method = unlearn.get_unlearn_method(args.unlearn)
        unlearn_method(unlearn_data_loaders, model, criterion, args, mask)
```
Replacement:
```python
        from grip.classification import GRIP, heldout_pool_indices
        from stability_gap.cls import ClassifierEvaluator

        evaluator = ClassifierEvaluator.from_split(os.path.join(args.save_dir, "eval"), split, train_set, test_set)
        grip = None
        if args.grip:
            # theta_0 = the model SalUn starts from; the saliency mask is applied to both gradients
            grip = GRIP(model, copy.deepcopy(model), train_set, heldout_pool_indices(split, args.grip_pool),
                        batch_size=args.grip_batch, seed=args.seed, beta=args.grip_beta, grad_mask=mask,
                        num_workers=args.grip_workers, micro_batch=args.grip_micro_batch)
        evaluator.maybe_eval(0, model)                         # a_0 and phi_0, before the first update
        unlearn_method = unlearn.get_unlearn_method(args.unlearn)
        unlearn_method(unlearn_data_loaders, model, criterion, args, mask, grip=grip, evaluator=evaluator)
        evaluator.finalize()
        if grip is not None:
            grip.save(args.save_dir)
```

## 4. `unlearn/RL.py`: GRIP between the masked backward and `optimizer.step()`, evaluation after every step

Original:
```python
@iterative_unlearn
def RL(data_loaders, model, criterion, optimizer, epoch, args, mask=None):
```
Replacement:
```python
@iterative_unlearn
def RL(data_loaders, model, criterion, optimizer, epoch, args, mask=None, grip=None, evaluator=None):
```

Original (branch `args.dataset == "cifar100"`, the one SalUn uses for every dataset of the paper):
```python
        for it, (image, target) in enumerate(train_loader):
            i = it + len(forget_loader)
            ...
            if mask:
                _apply_mask_to_grads(model, mask)

            optimizer.step()

            if mask:
                _restore_masked_params(model, mask, theta0, optimizer)
```
Replacement:
```python
        for it, (image, target) in enumerate(train_loader):
            step = epoch * len(train_loader) + it + 1          # optimizer updates done after this one
            if args.unlearn_steps and step > args.unlearn_steps:
                break
            i = it + len(forget_loader)
            ...
            if mask:
                _apply_mask_to_grads(model, mask)
            if grip is not None:
                grip.apply()                                   # p.grad = M * (g_u + lambda g_r)

            optimizer.step()

            if mask:
                _restore_masked_params(model, mask, theta0, optimizer)
            if evaluator is not None:
                evaluator.maybe_eval(step, model)              # retain and forget accuracy -> trajectory.jsonl
```

Metrics of a run: `python -m stability_gap.metrics_cls <save_dir>/eval/trajectory.jsonl --tau 1.3`.
