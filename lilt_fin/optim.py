"""Two learning rates: text stream = lr / text_slowdown, layout stream + new heads = lr (paper Sec. 3.4).

Text-stream params: everything under `lilt.` whose name does not contain "layout"
(embeddings.*, query/key/value, attention.output, intermediate, output).
Layout-stream params: lilt.layout_embeddings.*, layout_query/key/value, attention.layout_output,
layout_intermediate, layout_output. Heads: mvlm_head / kpl_head / cai_head.
The MVLM decoder is tied to the word embeddings, so it is one parameter and follows the text stream.
"""

NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight")


def stream_of(name):
    if name.startswith("lilt."):
        return "layout" if "layout" in name else "text"
    return "head"


def build_param_groups(model, lr, text_slowdown, weight_decay, freeze_text=False):
    groups = {}
    summary = {"text": 0, "layout": 0, "head": 0, "frozen": 0}
    for name, p in model.named_parameters():  # tied params are listed once
        stream = stream_of(name)
        if stream == "text" and freeze_text:
            p.requires_grad = False
        if not p.requires_grad:
            summary["frozen"] += p.numel()
            continue
        summary[stream] += p.numel()
        group_lr = lr / text_slowdown if stream == "text" else lr
        decay = 0.0 if any(name.endswith(s) for s in NO_DECAY) else weight_decay
        key = (stream, decay)
        if key not in groups:
            groups[key] = {"params": [], "names": [], "lr": group_lr, "weight_decay": decay}
        groups[key]["params"].append(p)
        groups[key]["names"].append(name)
    return list(groups.values()), summary


def describe_groups(groups, summary):
    lines = [f"params: text={summary['text']:,} layout={summary['layout']:,} head={summary['head']:,} "
             f"frozen={summary['frozen']:,}"]
    for g in groups:
        lines.append(f"  lr={g['lr']:.3e} wd={g['weight_decay']} n_tensors={len(g['names'])} "
                     f"e.g. {g['names'][0]}")
    return "\n".join(lines)
