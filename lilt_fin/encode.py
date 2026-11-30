"""Words + boxes -> LiLT token inputs (shared by pre-training and fine-tuning)."""
import os

from transformers import AutoTokenizer, RobertaTokenizerFast

SPECIAL_BOX = [0, 0, 0, 0]  # <s>, </s>, <pad>: same as the original repo (run_funsd.py)


def load_tokenizer(tokenizer_dir):
    if not os.path.isdir(tokenizer_dir):
        raise FileNotFoundError(f"tokenizer dir not found: {tokenizer_dir} (run scripts/download_weights.sh)")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError("a fast tokenizer is required (word_ids() is used to align boxes)")
    if isinstance(tok, RobertaTokenizerFast) and not tok.add_prefix_space:
        # byte-level BPE needs this for pre-split words (each Textract word is preceded by a space);
        # the official lilt-roberta-en-base tokenizer config sets it too. XLM-R/InfoXLM is not affected.
        tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, use_fast=True,
                                            add_prefix_space=True)
    return tok


def encode_words(words, boxes, seg_ids, tokenizer, max_seq_len, truncate=True):
    """Tokenize a page. Every sub-token inherits the box of its word.

    Returns dict with lists: input_ids, bbox, word_ids (-1 for special tokens), seg_ids (-1 for special),
    plus n_words (input words) and n_words_kept (words that survived truncation).
    """
    enc = tokenizer(words, is_split_into_words=True, truncation=truncate,
                    max_length=max_seq_len if truncate else None,
                    return_attention_mask=False, return_token_type_ids=False)
    wids = enc.word_ids()
    word_ids = [-1 if w is None else w for w in wids]
    out = {
        "input_ids": list(enc["input_ids"]),
        "bbox": [list(SPECIAL_BOX) if w < 0 else list(boxes[w]) for w in word_ids],
        "word_ids": word_ids,
        "seg_ids": [-1 if w < 0 else seg_ids[w] for w in word_ids],
        "n_words": len(words),
        "n_words_kept": (max(word_ids) + 1) if any(w >= 0 for w in word_ids) else 0,
    }
    return out
