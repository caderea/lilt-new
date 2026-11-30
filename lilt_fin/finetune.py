"""Shared fine-tuning loop for document classification and NER.

Data files (one sample per line):
  classification: <tsv_path>\t<label>        (all pages of the tsv are concatenated, then truncated)
  ner:            <tsv_path>                 (the tsv has an extra word-level column, default `label`, BIO tags)
"""
import json
import os
from collections import Counter

import numpy as np
import torch
from transformers import Trainer, TrainingArguments, set_seed

from .config import dump_config, validate_data
from .encode import encode_words, load_tokenizer
from .modeling_downstream import build_downstream_model
from .textract_tsv import tsv_to_pages

IGNORE = -100


# ---------------------------------------------------------------- data

def read_list(path, task):
    rows = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if task == "cls":
                parts = line.split("\t")
                if len(parts) != 2:
                    raise ValueError(f"{path}:{n}: expected '<tsv_path>\\t<label>'")
                rows.append((parts[0], parts[1].strip()))
            else:
                rows.append((line.strip(), None))
    return rows


def load_doc(tsv_path, D, label_column=None):
    extra = (label_column,) if label_column else ()
    pages = tsv_to_pages(tsv_path, box_level=D["box_level"], reading_order=D["reading_order"],
                         min_conf=D["min_conf"], keep_handwriting=D["keep_handwriting"], extra_columns=extra)
    words, boxes, segs, labels, seg_offset = [], [], [], [], 0
    for p in pages:
        words += p["words"]
        boxes += p["boxes"]
        segs += [s + seg_offset for s in p["seg_ids"]]
        seg_offset += (max(p["seg_ids"]) + 1) if p["seg_ids"] else 0
        if label_column:
            labels += p[label_column]
    return words, boxes, segs, labels


def encode_split(rows, task, D, tokenizer, label2id, label_column):
    samples, n_trunc_docs, n_lost_words = [], 0, 0
    for tsv, doc_label in rows:
        words, boxes, segs, wlabels = load_doc(tsv, D, label_column if task == "ner" else None)
        enc = encode_words(words, boxes, segs, tokenizer, D["max_seq_len"])
        if enc["n_words_kept"] < enc["n_words"]:
            n_trunc_docs += 1
            n_lost_words += enc["n_words"] - enc["n_words_kept"]
        s = {"input_ids": enc["input_ids"], "bbox": enc["bbox"]}
        if task == "cls":
            s["labels"] = label2id[doc_label]
        else:
            lab, prev = [], None
            for w in enc["word_ids"]:  # label the first sub-token of each word only
                lab.append(IGNORE if w < 0 or w == prev else label2id[wlabels[w]])
                prev = w
            s["labels"] = lab
        samples.append(s)
    return samples, n_trunc_docs, n_lost_words


def collect_labels(rows, task, D, label_column):
    if task == "cls":
        return sorted({l for _, l in rows})
    seen = set()
    for tsv, _ in rows:
        seen.update(load_doc(tsv, D, label_column)[3])
    return sorted(seen, key=lambda l: (l != "O", l[2:], l[:2]))


class PadCollator:
    def __init__(self, pad_id, task):
        self.pad_id, self.task = pad_id, task

    def __call__(self, feats):
        B, L = len(feats), max(len(f["input_ids"]) for f in feats)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        bbox = torch.zeros((B, L, 4), dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        labels = torch.full((B, L), IGNORE, dtype=torch.long) if self.task == "ner" else torch.zeros(B, dtype=torch.long)
        for i, f in enumerate(feats):
            n = len(f["input_ids"])
            ids[i, :n] = torch.tensor(f["input_ids"])
            bbox[i, :n] = torch.tensor(f["bbox"])
            mask[i, :n] = 1
            if self.task == "ner":
                labels[i, :n] = torch.tensor(f["labels"])
            else:
                labels[i] = f["labels"]
        return {"input_ids": ids, "bbox": bbox, "attention_mask": mask, "labels": labels}


# ---------------------------------------------------------------- metrics

def macro_f1(y_true, y_pred, n):
    f1s = []
    for c in range(n):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def bio_spans(tags):
    """Entity spans (type, start, end) from a BIO sequence; a stray I- starts a new entity."""
    spans, start, typ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if typ is not None:
                spans.append((typ, start, i))
            start, typ = (i, t[2:]) if t != "O" else (None, None)
    return set(spans)


def entity_f1(true_seqs, pred_seqs):
    tp = fp = fn = 0
    for t, p in zip(true_seqs, pred_seqs):
        ts, ps = bio_spans(t), bio_spans(p)
        tp += len(ts & ps)
        fp += len(ps - ts)
        fn += len(ts - ps)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def make_metrics(task, id2label):
    def compute(p):
        logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        labels = p.label_ids
        pred = logits.argmax(-1)
        if task == "cls":
            return {"accuracy": float((pred == labels).mean()),
                    "macro_f1": macro_f1(labels, pred, len(id2label))}
        ts, ps = [], []
        for pr, lb in zip(pred, labels):
            keep = lb != IGNORE
            ts.append([id2label[int(x)] for x in lb[keep]])
            ps.append([id2label[int(x)] for x in pr[keep]])
        return entity_f1(ts, ps)
    return compute


class DownstreamTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(**inputs)
        return (out["loss"], out) if return_outputs else out["loss"]


# ---------------------------------------------------------------- main

def run(cfg, task):
    assert task in ("cls", "ner")
    P, D, M, T = cfg["paths"], cfg["data"], cfg["model"], cfg["train"]
    validate_data(cfg)
    set_seed(T["seed"])
    label_column = D.get("label_column", "label")

    tokenizer = load_tokenizer(P["tokenizer_dir"])
    train_rows = read_list(P["train_file"], task)
    val_rows = read_list(P["val_file"], task) if P.get("val_file") else []
    test_rows = read_list(P["test_file"], task) if P.get("test_file") else []
    labels = cfg.get("labels") or collect_labels(train_rows, task, D, label_column)
    label2id = {l: i for i, l in enumerate(labels)}

    splits = {}
    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        if not rows:
            continue
        samples, n_trunc, n_lost = encode_split(rows, task, D, tokenizer, label2id, label_column)
        splits[name] = samples
        print(f"[data] {name}: {len(samples)} docs, {n_trunc} truncated at {D['max_seq_len']} tokens "
              f"({n_lost} words not seen by the model)")
    if task == "cls":
        print(f"[data] train label counts: {dict(Counter(l for _, l in train_rows))}")
    print(f"[labels] {labels}")

    model = build_downstream_model(P["model_dir"], "sequence" if task == "cls" else "token", labels,
                                   head_features=M["head_features"], dropout=M.get("dropout"))
    if model.config.vocab_size != len(tokenizer):
        raise ValueError(f"tokenizer size {len(tokenizer)} != model vocab {model.config.vocab_size}: "
                         f"backbone/tokenizer_dir does not match model_dir {P['model_dir']}")
    print(f"[model] backbone={cfg.get('backbone')} model_dir={P['model_dir']} tokenizer_dir={P['tokenizer_dir']}")

    has_cuda = torch.cuda.is_available()
    best_metric = "accuracy" if task == "cls" else "f1"
    has_val = "val" in splits
    targs = TrainingArguments(
        output_dir=P["output_dir"],
        per_device_train_batch_size=T["per_device_batch_size"],
        per_device_eval_batch_size=T["per_device_batch_size"],
        gradient_accumulation_steps=T["grad_accum"],
        learning_rate=T["lr"],
        weight_decay=T["weight_decay"],
        warmup_ratio=T["warmup_ratio"],
        lr_scheduler_type=T["lr_scheduler"],
        num_train_epochs=T["num_epochs"],
        max_steps=T["max_steps"],
        fp16=bool(T["fp16"]) and has_cuda,
        bf16=bool(T.get("bf16", False)) and has_cuda,
        max_grad_norm=T["grad_clip"],
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch" if has_val else "no",
        save_total_limit=T["save_total_limit"],
        load_best_model_at_end=has_val,
        metric_for_best_model=best_metric if has_val else None,
        logging_steps=T["logging_steps"],
        dataloader_num_workers=T["num_workers"],
        seed=T["seed"],
        use_cpu=bool(T.get("use_cpu", False)),
        remove_unused_columns=False,
        report_to=T.get("report_to", "none"),
    )
    if targs.process_index == 0:
        dump_config(cfg, P["output_dir"])

    trainer = DownstreamTrainer(model=model, args=targs, train_dataset=splits["train"],
                                eval_dataset=splits.get("val"), data_collator=PadCollator(tokenizer.pad_token_id, task),
                                compute_metrics=make_metrics(task, dict(enumerate(labels))))
    trainer.train()
    final_dir = os.path.join(P["output_dir"], "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    results = {}
    for name in ("val", "test"):
        if name in splits:
            results[name] = trainer.evaluate(splits[name], metric_key_prefix=name)
    if trainer.is_world_process_zero():
        with open(os.path.join(P["output_dir"], "results.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(json.dumps(results, indent=2))
    return results
