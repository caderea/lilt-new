"""Downstream heads (document classification / token classification) on HF LiltModel.

head_features:
  text         -> text-stream output only (what HF LiltFor*Classification uses)
  text+layout  -> concat(text 768, layout 192) (what the original LiLT repo uses)
DETACH is not used here: plain LiltSelfAttention, as in the paper's fine-tuning.
"""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import LiltConfig
from transformers.models.lilt.modeling_lilt import LiltModel, LiltPreTrainedModel

from .modeling_pretrain import LayoutCapture, layout_hidden_size

HEAD_FEATURES = ("text", "text+layout")
TASK_TYPES = ("sequence", "token")


class LiltForDownstream(LiltPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        if config.task_type not in TASK_TYPES:
            raise ValueError(f"task_type must be one of {TASK_TYPES}")
        if config.head_features not in HEAD_FEATURES:
            raise ValueError(f"head_features must be one of {HEAD_FEATURES}")
        self.lilt = LiltModel(config, add_pooling_layer=False)
        in_dim = config.hidden_size
        if config.head_features == "text+layout":
            in_dim += layout_hidden_size(config)
        self.dropout = nn.Dropout(config.classifier_dropout if config.classifier_dropout is not None
                                  else config.hidden_dropout_prob)
        self.classifier = nn.Linear(in_dim, config.num_labels)
        self.post_init()
        self.layout_capture = LayoutCapture(self.lilt) if config.head_features == "text+layout" else None

    def forward(self, input_ids, bbox, attention_mask=None, labels=None, **unused):
        out = self.lilt(input_ids=input_ids, bbox=bbox, attention_mask=attention_mask, return_dict=True)
        feats = out.last_hidden_state
        if self.layout_capture is not None:
            feats = torch.cat([feats, self.layout_capture.pop()], dim=-1)
        if self.config.task_type == "sequence":
            feats = feats[:, 0]  # <s>
        logits = self.classifier(self.dropout(feats))
        result = {"logits": logits}
        if labels is not None:
            result["loss"] = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
                                             ignore_index=-100)
        return result


def build_downstream_model(model_dir, task_type, labels, head_features="text+layout", dropout=None):
    """model_dir: official LiLT weights or a DAPT checkpoint (runs/.../final)."""
    config = LiltConfig.from_pretrained(model_dir, local_files_only=True)
    config.task_type = task_type
    config.head_features = head_features
    config.num_labels = len(labels)
    config.id2label = {i: l for i, l in enumerate(labels)}
    config.label2id = {l: i for i, l in enumerate(labels)}
    if dropout is not None:
        config.classifier_dropout = dropout
    config.architectures = ["LiltForDownstream"]
    return LiltForDownstream.from_pretrained(model_dir, config=config, local_files_only=True)
