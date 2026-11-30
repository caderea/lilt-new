"""LiLT pre-training model (MVLM / KPL / CAI) on top of HF `LiltModel` (transformers==4.46.3).

- DETACH (BiACM, paper Eq. 5): during pre-training the layout stream's attention scores use
  detach(text scores), so the layout loss does not push gradients into the text stream through BiACM.
- The final layout-stream hidden state (hidden_size / channel_shrink_ratio = 192) is not returned by
  `LiltModel`; it is captured with a forward hook on the last encoder layer.
- Head input = concat(text 768, layout 192) = 960, as in the paper.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.lilt.modeling_lilt import LiltModel, LiltPreTrainedModel, LiltSelfAttention

TASKS = ("mvlm", "kpl", "cai")
KPL_POINTS = ("top_left", "bottom_right", "center")


# ---------------------------------------------------------------- DETACH

class LiltSelfAttentionDetach(LiltSelfAttention):
    """Same as LiltSelfAttention (transformers 4.46.3) with an optional detach of the text scores
    that are added to the layout scores. Only the absolute position embedding path is supported."""

    detach_text_in_layout = False

    def forward(self, hidden_states, layout_inputs, attention_mask=None, head_mask=None, output_attentions=False):
        if self.position_embedding_type != "absolute":
            raise NotImplementedError("LiltSelfAttentionDetach supports position_embedding_type='absolute' only")
        r = self.channel_shrink_ratio
        layout_value_layer = self.transpose_for_scores(self.layout_value(layout_inputs), r=r)
        layout_key_layer = self.transpose_for_scores(self.layout_key(layout_inputs), r=r)
        layout_query_layer = self.transpose_for_scores(self.layout_query(layout_inputs), r=r)

        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        query_layer = self.transpose_for_scores(self.query(hidden_states))

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        layout_attention_scores = torch.matmul(layout_query_layer, layout_key_layer.transpose(-1, -2))

        tmp_attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        tmp_layout_attention_scores = layout_attention_scores / math.sqrt(self.attention_head_size // r)
        attention_scores = tmp_attention_scores + tmp_layout_attention_scores
        text_for_layout = tmp_attention_scores.detach() if self.detach_text_in_layout else tmp_attention_scores
        layout_attention_scores = tmp_layout_attention_scores + text_for_layout

        if attention_mask is not None:
            layout_attention_scores = layout_attention_scores + attention_mask
        layout_attention_probs = self.dropout(nn.Softmax(dim=-1)(layout_attention_scores))
        if head_mask is not None:
            layout_attention_probs = layout_attention_probs * head_mask
        layout_context_layer = torch.matmul(layout_attention_probs, layout_value_layer)
        layout_context_layer = layout_context_layer.permute(0, 2, 1, 3).contiguous()
        layout_context_layer = layout_context_layer.view(
            *layout_context_layer.size()[:-2], self.all_head_size // r)

        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        attention_probs = self.dropout(nn.Softmax(dim=-1)(attention_scores))
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(*context_layer.size()[:-2], self.all_head_size)

        if output_attentions:
            return ((context_layer, layout_context_layer), attention_probs)
        return ((context_layer, layout_context_layer),)


def set_detach(lilt_model, enabled):
    """Swap every layer's self-attention to the DETACH-capable class (weights untouched)."""
    for layer in lilt_model.encoder.layer:
        att = layer.attention.self
        if type(att) is LiltSelfAttention:
            att.__class__ = LiltSelfAttentionDetach
        att.detach_text_in_layout = bool(enabled)


# ---------------------------------------------------------------- layout output capture

class LayoutCapture:
    """Forward hook on the last LiltLayer; stores its layout-stream output.

    Not compatible with gradient checkpointing (the hooked forward would run under no_grad)."""

    def __init__(self, lilt_model):
        self.value = None
        self.handle = lilt_model.encoder.layer[-1].register_forward_hook(self._hook)
        self._lilt = lilt_model

    def _hook(self, module, args, output):
        first = output[0]
        # 4.46.3: ((text, layout), ...); newer versions: (text, layout, ...)
        self.value = first[1] if isinstance(first, (tuple, list)) else output[1]

    def pop(self):
        if getattr(self._lilt, "gradient_checkpointing", False) and self._lilt.training:
            raise RuntimeError("gradient checkpointing is not supported with the layout-output hook")
        v, self.value = self.value, None
        if v is None:
            raise RuntimeError("layout output was not captured")
        return v


def layout_hidden_size(config):
    return config.hidden_size // config.channel_shrink_ratio


# ---------------------------------------------------------------- heads

class MVLMHead(nn.Module):
    def __init__(self, in_dim, config):
        super().__init__()
        self.dense = nn.Linear(in_dim, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)  # tied to word embeddings
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, x):
        return self.decoder(self.layer_norm(self.act(self.dense(x)))) + self.bias


class KPLHead(nn.Module):
    def __init__(self, in_dim, grid):
        super().__init__()
        self.heads = nn.ModuleDict({p: nn.Linear(in_dim, grid * grid) for p in KPL_POINTS})

    def forward(self, x):
        return [self.heads[p](x) for p in KPL_POINTS]


class LiltForPretraining(LiltPreTrainedModel):
    """config must carry: pretrain_tasks {mvlm,kpl,cai: bool}, task_weights {..: float}, kpl_grid int."""

    _tied_weights_keys = ["mvlm_head.decoder.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.tasks = {t: bool(config.pretrain_tasks.get(t, False)) for t in TASKS}
        self.weights = {t: float(config.task_weights.get(t, 1.0)) for t in TASKS}
        self.lilt = LiltModel(config, add_pooling_layer=False)
        in_dim = config.hidden_size + layout_hidden_size(config)
        self.mvlm_head = MVLMHead(in_dim, config) if self.tasks["mvlm"] else None
        self.kpl_head = KPLHead(in_dim, config.kpl_grid) if self.tasks["kpl"] else None
        self.cai_head = nn.Linear(in_dim, 2) if self.tasks["cai"] else None
        self.post_init()
        self.layout_capture = LayoutCapture(self.lilt)

    def get_output_embeddings(self):
        return self.mvlm_head.decoder if self.mvlm_head is not None else None

    def set_output_embeddings(self, new_embeddings):
        self.mvlm_head.decoder = new_embeddings

    def features(self, input_ids, bbox, attention_mask):
        out = self.lilt(input_ids=input_ids, bbox=bbox, attention_mask=attention_mask, return_dict=True)
        layout = self.layout_capture.pop()
        return torch.cat([out.last_hidden_state, layout], dim=-1)

    @staticmethod
    def _zero(feats, head_out):
        # keeps every head parameter in the graph (DDP) when a batch has no selected positions
        return sum(o.sum() for o in head_out) * 0.0 if isinstance(head_out, list) else head_out.sum() * 0.0

    def forward(self, input_ids, bbox, attention_mask=None, mlm_labels=None, kpl_labels=None, cai_labels=None,
                **unused):
        feats = self.features(input_ids, bbox, attention_mask)
        losses = {}

        if self.tasks["mvlm"] and mlm_labels is not None:
            sel = mlm_labels != -100
            if sel.any():
                logits = self.mvlm_head(feats[sel])
                losses["mvlm"] = F.cross_entropy(logits.float(), mlm_labels[sel])
            else:
                losses["mvlm"] = self._zero(feats, self.mvlm_head(feats[:1, :1]))

        if self.tasks["kpl"] and kpl_labels is not None:
            sel = kpl_labels[..., 0] != -100
            if sel.any():
                logits = self.kpl_head(feats[sel])
                labels = kpl_labels[sel]
                losses["kpl"] = sum(F.cross_entropy(lg.float(), labels[:, i])
                                    for i, lg in enumerate(logits)) / len(logits)
            else:
                losses["kpl"] = self._zero(feats, self.kpl_head(feats[:1, :1]))

        if self.tasks["cai"] and cai_labels is not None:
            sel = cai_labels != -100
            if sel.any():
                losses["cai"] = F.cross_entropy(self.cai_head(feats[sel]).float(), cai_labels[sel])
            else:
                losses["cai"] = self._zero(feats, self.cai_head(feats[:1, :1]))

        if not losses:
            raise ValueError("no labels given for any enabled task")
        total = sum(self.weights[t] * l for t, l in losses.items())
        out = {"loss": total}
        out.update({f"{t}_loss": l.detach() for t, l in losses.items()})
        return out


def build_pretrain_model(model_dir, cfg):
    """Load the official LiLT weights from a local dir into LiltForPretraining."""
    from transformers import LiltConfig

    config = LiltConfig.from_pretrained(model_dir, local_files_only=True)
    config.pretrain_tasks = {t: bool(cfg["tasks"][t]["enabled"]) for t in TASKS}
    config.task_weights = {t: float(cfg["tasks"][t]["weight"]) for t in TASKS}
    config.kpl_grid = int(cfg["masking"]["kpl_grid"])
    model = LiltForPretraining.from_pretrained(model_dir, config=config, local_files_only=True)
    set_detach(model.lilt, cfg["model"]["detach_text_in_layout"])
    return model
