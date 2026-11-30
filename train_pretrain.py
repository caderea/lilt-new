"""Continue LiLT pre-training (MVLM / KPL / CAI) on Textract-OCR'd documents.

    python train_pretrain.py --config configs/pretrain.yaml
    python train_pretrain.py --config configs/pretrain.yaml --set model.text_slowdown=10 paths.output_dir=runs/slow10
    torchrun --nproc_per_node=4 train_pretrain.py --config configs/pretrain.yaml
"""
import os

import torch
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from lilt_fin.collator_pretrain import PretrainCollator
from lilt_fin.config import dump_config, load_config, parse_args, validate_pretrain
from lilt_fin.dataset import CachedPages, build_cache, is_excluded, load_exclude, load_index
from lilt_fin.encode import load_tokenizer
from lilt_fin.modeling_pretrain import TASKS, build_pretrain_model
from lilt_fin.optim import build_param_groups, describe_groups


class PretrainTrainer(Trainer):
    def __init__(self, *args, param_groups=None, adam_betas=(0.9, 0.999), **kwargs):
        super().__init__(*args, **kwargs)
        self._param_groups = param_groups
        self._betas = tuple(adam_betas)
        self._comp = {}
        self._eval_comp = None

    def create_optimizer(self):
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(self._param_groups, betas=self._betas, eps=self.args.adam_epsilon)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        store = self._comp if model.training else self._eval_comp
        if store is not None:
            for t in TASKS:
                k = f"{t}_loss"
                if k in outputs:
                    s, n = store.get(k, (0.0, 0))
                    store[k] = (s + outputs[k].item(), n + 1)
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and self._comp:  # training log: add per-task averages since last log
            for k, (s, n) in self._comp.items():
                logs[k] = round(s / max(n, 1), 4)
            self._comp = {}
        super().log(logs, *args, **kwargs)

    def evaluate(self, *args, **kwargs):
        self._eval_comp = {}
        metrics = super().evaluate(*args, **kwargs)
        extra = {f"eval_{k}": round(s / max(n, 1), 4) for k, (s, n) in self._eval_comp.items()}
        self._eval_comp = None
        if extra:
            self.log(extra)
            metrics.update(extra)
        return metrics


def main():
    args = parse_args(__doc__)
    cfg = validate_pretrain(load_config(args.config, args.set))
    P, D, M, T = cfg["paths"], cfg["data"], cfg["model"], cfg["train"]
    set_seed(T["seed"])

    has_cuda = torch.cuda.is_available()
    if not has_cuda and (T["fp16"] or T.get("bf16")):
        print("[warn] no CUDA: fp16/bf16 disabled")
    targs = TrainingArguments(
        output_dir=P["output_dir"],
        per_device_train_batch_size=T["per_device_batch_size"],
        per_device_eval_batch_size=T["per_device_batch_size"],
        gradient_accumulation_steps=T["grad_accum"],
        learning_rate=T["lr"],
        weight_decay=T["weight_decay"],
        adam_beta1=T["adam_betas"][0],
        adam_beta2=T["adam_betas"][1],
        warmup_ratio=T["warmup_ratio"],
        lr_scheduler_type=T["lr_scheduler"],
        num_train_epochs=T["num_epochs"],
        max_steps=T["max_steps"],
        fp16=bool(T["fp16"]) and has_cuda,
        bf16=bool(T.get("bf16", False)) and has_cuda,
        max_grad_norm=T["grad_clip"],
        eval_strategy="steps" if P.get("val_pkl") else "no",
        eval_steps=T["eval_steps"],
        save_steps=T["save_steps"],
        save_total_limit=T["save_total_limit"],
        logging_steps=T["logging_steps"],
        dataloader_num_workers=T["num_workers"],
        seed=T["seed"],
        use_cpu=bool(T.get("use_cpu", False)),
        remove_unused_columns=False,
        prediction_loss_only=True,
        # without this the Trainer looks for a "labels" key, finds none, and reports no eval loss
        label_names=[k for t, k in (("mvlm", "mlm_labels"), ("kpl", "kpl_labels"), ("cai", "cai_labels"))
                     if cfg["tasks"][t]["enabled"]],
        report_to=T.get("report_to", "none"),
        ddp_find_unused_parameters=False,
    )
    if targs.process_index == 0:
        dump_config(cfg, P["output_dir"])

    # ---- data
    tokenizer = load_tokenizer(P["tokenizer_dir"])
    for k in ("train_pkl", "val_pkl"):
        if (k == "train_pkl" or P.get(k)) and not os.path.isfile(str(P.get(k))):
            raise FileNotFoundError(f"paths.{k} not found: {P.get(k)}")
    exclude = load_exclude(P.get("exclude_list"))

    def read_split(pkl):
        entries = load_index(pkl)
        kept = [e for e in entries if not is_excluded(e, exclude)]
        return kept, len(entries) - len(kept)

    train_e, tr_excl = read_split(P["train_pkl"])
    if D.get("max_docs"):
        train_e = train_e[: D["max_docs"]]
    val_e, va_excl = read_split(P["val_pkl"]) if P.get("val_pkl") else ([], 0)
    overlap = {e[1] for e in train_e} & {e[1] for e in val_e}
    print(f"[data] train={len(train_e)} docs ({tr_excl} excluded) from {P['train_pkl']}")
    print(f"[data] val={len(val_e)} docs ({va_excl} excluded) from {P.get('val_pkl')}")
    if overlap:
        print(f"[warn] {len(overlap)} tsv files are in both train and val, e.g. {next(iter(overlap))}")
    with targs.main_process_first(desc="build token cache"):
        tr_dir = build_cache(train_e, D, P["tokenizer_dir"], os.path.join(P["cache_dir"], cfg["backbone"], "train"), D["num_proc"])
        va_dir = build_cache(val_e, D, P["tokenizer_dir"], os.path.join(P["cache_dir"], cfg["backbone"], "val"),
                             D["num_proc"]) if val_e else None
    train_ds = CachedPages(tr_dir)
    val_ds = CachedPages(va_dir) if va_dir else None

    # ---- model
    model = build_pretrain_model(P["model_dir"], cfg)
    if model.config.vocab_size != len(tokenizer):
        raise ValueError(f"tokenizer size {len(tokenizer)} != model vocab {model.config.vocab_size}: "
                         f"wrong tokenizer_dir for this model?")
    groups, summary = build_param_groups(model, T["lr"], M["text_slowdown"], T["weight_decay"], M["freeze_text"])
    if targs.process_index == 0:
        print(describe_groups(groups, summary))
        print(f"[tasks] " + ", ".join(f"{t}={'on' if cfg['tasks'][t]['enabled'] else 'off'}"
                                      f"(w={cfg['tasks'][t]['weight']})" for t in TASKS)
              + f" | detach={M['detach_text_in_layout']} text_slowdown={M['text_slowdown']}")
        print(f"[model] backbone={cfg['backbone']} model_dir={P['model_dir']} tokenizer_dir={P['tokenizer_dir']}")

    collator = PretrainCollator(tokenizer, cfg, max_seq_len=D["max_seq_len"])
    trainer = PretrainTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                              data_collator=collator, param_groups=groups, adam_betas=T["adam_betas"])

    resume = None
    if T.get("resume", True) and os.path.isdir(P["output_dir"]):
        resume = get_last_checkpoint(P["output_dir"])
        if resume:
            print(f"[resume] from {resume}")
    trainer.train(resume_from_checkpoint=resume)

    final_dir = os.path.join(P["output_dir"], "final")
    trainer.save_model(final_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final_dir)
        print(f"[done] saved to {final_dir} (load it with LiltModel / finetune_*.py model_dir)")


if __name__ == "__main__":
    main()
