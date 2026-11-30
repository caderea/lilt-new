"""Load a YAML config, apply `--set key=value` overrides, validate, and dump.

Usage:
    cfg = load_config("configs/pretrain.yaml", ["model.text_slowdown=10"])
    cfg["model"]["text_slowdown"]  # -> 10
"""
import argparse
import copy
import os
import re

import yaml

# YAML 1.1 reads "2e-5" (no dot) as a string; turn such strings into floats.
_FLOAT_RE = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$")


def _coerce(v):
    if isinstance(v, str) and _FLOAT_RE.match(v.strip()):
        return float(v)
    if isinstance(v, dict):
        return {k: _coerce(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_coerce(x) for x in v]
    return v


def _set_by_path(cfg, dotted_key, value):
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"--set {dotted_key}: '{k}' is not a section in the config")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"--set {dotted_key}: unknown key '{keys[-1]}' (typo?)")
    node[keys[-1]] = value


def apply_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got: {item}")
        key, raw = item.split("=", 1)
        # YAML parsing turns "10" into 10, "true" into True, "[1,2]" into a list, "null" into None.
        _set_by_path(cfg, key.strip(), _coerce(yaml.safe_load(raw)))
    return cfg


def resolve_backbone(cfg):
    """Fill paths.model_dir / paths.tokenizer_dir from backbones[backbone] when they are null."""
    if "backbone" not in cfg:
        return cfg
    name, table = cfg["backbone"], cfg.get("backbones") or {}
    if name not in table:
        raise ValueError(f"backbone must be one of {sorted(table)}, got {name!r}")
    for k in ("model_dir", "tokenizer_dir"):
        if cfg["paths"].get(k) is None:
            cfg["paths"][k] = table[name][k]
    return cfg


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = _coerce(yaml.safe_load(f))
    return resolve_backbone(apply_overrides(cfg, overrides))


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set model.text_slowdown=10 train.lr=3e-5")
    return p.parse_args()


def dump_config(cfg, output_dir, name="config_resolved.yaml"):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, name), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _check_split(name, split):
    if len(split) != 3 or any(s < 0 for s in split) or abs(sum(split) - 1.0) > 1e-6:
        raise ValueError(f"masking.{name} must be 3 non-negative numbers summing to 1, got {split}")


def validate_data(cfg):
    d = cfg["data"]
    if d["box_level"] not in ("line", "word"):
        raise ValueError(f"data.box_level must be line|word, got {d['box_level']}")
    if d["reading_order"] not in ("textract", "topleft"):
        raise ValueError(f"data.reading_order must be textract|topleft, got {d['reading_order']}")
    if d.get("long_page", "truncate") != "truncate":
        raise ValueError("data.long_page: only 'truncate' is implemented for now")
    if not 8 <= d["max_seq_len"] <= 512:
        raise ValueError("data.max_seq_len must be in [8, 512]")


def validate_pretrain(cfg):
    validate_data(cfg)
    t = cfg["tasks"]
    on = {k for k in ("mvlm", "kpl", "cai") if t[k]["enabled"]}
    if not on:
        raise ValueError("tasks: at least one of mvlm/kpl/cai must be enabled")
    if on == {"cai"}:
        raise ValueError("tasks: CAI needs MVLM or KPL enabled (it is trained on the tokens/boxes they replace)")
    for k in on:
        if t[k]["weight"] < 0:
            raise ValueError(f"tasks.{k}.weight must be >= 0")
    m = cfg["masking"]
    _check_split("mvlm_split", m["mvlm_split"])
    _check_split("kpl_split", m["kpl_split"])
    for k in ("mvlm_prob", "kpl_prob"):
        if not 0 < m[k] < 1:
            raise ValueError(f"masking.{k} must be in (0, 1)")
    if m["kpl_grid"] < 1:
        raise ValueError("masking.kpl_grid must be >= 1")
    if cfg["model"]["text_slowdown"] <= 0:
        raise ValueError("model.text_slowdown must be > 0")
    return cfg
