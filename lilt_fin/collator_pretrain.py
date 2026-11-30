"""Masking + labels for MVLM / KPL / CAI (LiLT paper, Sec. 3.3).

MVLM: select `mvlm_prob` of the text tokens; of those 80% -> <mask>, 10% -> random token, 10% unchanged.
      Label = original token.
KPL:  select `kpl_prob` of the box groups (a line for box_level=line, a word for box_level=word; all tokens
      sharing a box are treated together, otherwise the unmasked siblings would reveal the box);
      of those 80% -> (0,0,0,0), 10% -> a random box from the same batch, 10% unchanged.
      Labels = grid cells (kpl_grid x kpl_grid) of the original top-left, bottom-right and center points.
CAI:  tokens selected by MVLM or KPL whose text/box was replaced by a random one (misaligned, label 1)
      or kept unchanged (aligned, label 0). Tokens whose text was <mask>-ed or box zeroed are not used.
A disabled task does not corrupt its input.
"""
import torch

IGNORE = -100


def box_cells(bbox, grid):
    """bbox (..., 4) in [0,1000] -> (..., 3) cell ids for top-left, bottom-right, center."""
    def cell(x, y):
        col = torch.clamp(x * grid // 1000, 0, grid - 1)
        row = torch.clamp(y * grid // 1000, 0, grid - 1)
        return row * grid + col

    x0, y0, x1, y1 = bbox.unbind(-1)
    return torch.stack([cell(x0, y0), cell(x1, y1), cell((x0 + x1) // 2, (y0 + y1) // 2)], dim=-1)


def _group_select(group_ids, valid, prob):
    """Bernoulli(prob) per (sample, group); returns token mask and the per-group uniform for 80/10/10."""
    B = group_ids.size(0)
    n = int(group_ids.max().item()) + 1 if valid.any() else 1
    g = group_ids.clamp(min=0)
    chosen = torch.gather(torch.rand(B, n) < prob, 1, g) & valid
    u = torch.gather(torch.rand(B, n), 1, g)
    return chosen, u


class PretrainCollator:
    def __init__(self, tokenizer, cfg, max_seq_len=512, pad_to_multiple_of=8):
        m, t = cfg["masking"], cfg["tasks"]
        self.mvlm = t["mvlm"]["enabled"]
        self.kpl = t["kpl"]["enabled"]
        self.cai = t["cai"]["enabled"]
        self.mvlm_prob, self.mvlm_split = m["mvlm_prob"], m["mvlm_split"]
        self.kpl_prob, self.kpl_split = m["kpl_prob"], m["kpl_split"]
        self.grid = m["kpl_grid"]
        self.wwm = m.get("whole_word_mask", False)
        self.pad_id = tokenizer.pad_token_id
        self.mask_id = tokenizer.mask_token_id
        special = set(tokenizer.all_special_ids)
        self.random_pool = torch.tensor([i for i in range(len(tokenizer)) if i not in special], dtype=torch.long)
        self.max_seq_len = max_seq_len
        self.mult = pad_to_multiple_of

    def __call__(self, features):
        B = len(features)
        L = max(len(f["input_ids"]) for f in features)
        if self.mult:
            L = min(((L + self.mult - 1) // self.mult) * self.mult, max(self.max_seq_len, L))
        input_ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        bbox = torch.zeros((B, L, 4), dtype=torch.long)
        word_ids = torch.full((B, L), -1, dtype=torch.long)
        seg_ids = torch.full((B, L), -1, dtype=torch.long)
        attention_mask = torch.zeros((B, L), dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.as_tensor(f["input_ids"], dtype=torch.long)
            bbox[i, :n] = torch.as_tensor(f["bbox"], dtype=torch.long).view(n, 4)
            word_ids[i, :n] = torch.as_tensor(f["word_ids"], dtype=torch.long)
            seg_ids[i, :n] = torch.as_tensor(f["seg_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1

        real = word_ids >= 0  # text tokens (not <s>, </s>, <pad>)
        orig_ids, orig_bbox = input_ids.clone(), bbox.clone()
        batch = {"input_ids": input_ids, "bbox": bbox, "attention_mask": attention_mask}
        no = torch.zeros((B, L), dtype=torch.bool)
        mvlm_sel, tok_masked, kpl_sel, box_zeroed = no, no, no, no

        if self.mvlm:
            if self.wwm:
                mvlm_sel, _ = _group_select(word_ids, real, self.mvlm_prob)
            else:
                mvlm_sel = (torch.rand(B, L) < self.mvlm_prob) & real
            u = torch.rand(B, L)
            s0, s1 = self.mvlm_split[0], self.mvlm_split[1]
            tok_masked = mvlm_sel & (u < s0)
            tok_random = mvlm_sel & (u >= s0) & (u < s0 + s1)
            input_ids[tok_masked] = self.mask_id
            n_rand = int(tok_random.sum())
            if n_rand:
                input_ids[tok_random] = self.random_pool[torch.randint(len(self.random_pool), (n_rand,))]
            batch["mlm_labels"] = torch.where(mvlm_sel, orig_ids, torch.full_like(orig_ids, IGNORE))

        if self.kpl:
            kpl_sel, u = _group_select(seg_ids, real, self.kpl_prob)
            s0, s1 = self.kpl_split[0], self.kpl_split[1]
            box_zeroed = kpl_sel & (u < s0)
            box_random = kpl_sel & (u >= s0) & (u < s0 + s1)
            if box_random.any():
                # one random source token (from anywhere in the batch) per (sample, group)
                pool = real.view(-1).nonzero(as_tuple=True)[0]
                n_groups = int(seg_ids.max().item()) + 1
                src = pool[torch.randint(len(pool), (B, n_groups))]  # (B, n_groups) flat token index
                tok_src = torch.gather(src, 1, seg_ids.clamp(min=0))  # (B, L)
                rand_boxes = orig_bbox.view(-1, 4)[tok_src.view(-1)].view(B, L, 4)
                bbox[box_random] = rand_boxes[box_random]
            bbox[box_zeroed] = 0
            cells = box_cells(orig_bbox, self.grid)
            batch["kpl_labels"] = torch.where(kpl_sel.unsqueeze(-1), cells, torch.full_like(cells, IGNORE))

        if self.cai:
            tok_changed = input_ids != orig_ids
            box_changed = (bbox != orig_bbox).any(-1)
            cand = (mvlm_sel | kpl_sel) & ~tok_masked & ~box_zeroed
            label = (tok_changed | box_changed).long()
            batch["cai_labels"] = torch.where(cand, label, torch.full_like(label, IGNORE))

        return batch
