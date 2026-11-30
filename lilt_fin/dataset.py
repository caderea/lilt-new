"""Index pkl -> tokenized page cache on disk -> torch Dataset.

Index pkl: [(image_path, tsv_path), ...]. Every page of every tsv becomes one sample (truncated to
max_seq_len, as in the paper). The cache is a set of flat .npy arrays + offsets, memory-mapped at train time.
"""
import hashlib
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
from torch.utils.data import Dataset

from .encode import encode_words, load_tokenizer
from .textract_tsv import tsv_to_pages

CACHE_VERSION = 1
DATA_KEYS = ("box_level", "max_seq_len", "long_page", "reading_order", "min_conf", "keep_handwriting")


# ---------------------------------------------------------------- index

def load_index(path):
    with open(path, "rb") as f:
        entries = pickle.load(f)
    if not isinstance(entries, (list, tuple)) or not entries:
        raise ValueError(f"{path}: expected a non-empty list of (image_path, tsv_path)")
    out = []
    for e in entries:
        if not (isinstance(e, (list, tuple)) and len(e) == 2):
            raise ValueError(f"{path}: bad entry {e!r}, expected (image_path, tsv_path)")
        out.append((str(e[0]), str(e[1])))
    return out


def load_exclude(path):
    """One path per line (image or tsv). Matched by full path or by file name."""
    if not path:
        return set()
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}


def is_excluded(entry, exclude):
    if not exclude:
        return False
    return any(p in exclude or os.path.basename(p) in exclude for p in entry)


# ---------------------------------------------------------------- per-document processing (worker)

_TOK = None
_ARGS = None


def _init_worker(tokenizer_dir, data_cfg, truncate):
    global _TOK, _ARGS
    _TOK = load_tokenizer(tokenizer_dir)
    _ARGS = (data_cfg, truncate)


def _process(tsv_path):
    data_cfg, truncate = _ARGS
    try:
        pages = tsv_to_pages(tsv_path, box_level=data_cfg["box_level"], reading_order=data_cfg["reading_order"],
                             min_conf=data_cfg["min_conf"], keep_handwriting=data_cfg["keep_handwriting"])
    except Exception as e:  # unreadable / malformed tsv: report, don't crash the whole build
        return tsv_path, None, f"{type(e).__name__}: {e}"
    encoded = []
    for p in pages:
        if not p["words"]:
            continue
        try:
            enc = encode_words(p["words"], p["boxes"], p["seg_ids"], _TOK, data_cfg["max_seq_len"],
                               truncate=truncate)
        except Exception as e:  # tokenization failed: drop the whole document, as for a bad tsv
            return tsv_path, None, f"page {p['page_num']}: {type(e).__name__}: {e}"
        enc["page_num"] = p["page_num"]
        encoded.append(enc)
    return tsv_path, encoded, None


def iter_encoded(tsv_paths, tokenizer_dir, data_cfg, num_proc=8, truncate=True):
    """Yields (tsv_path, [encoded pages] or None, error or None) in input order."""
    if num_proc <= 1:
        _init_worker(tokenizer_dir, data_cfg, truncate)
        for p in tsv_paths:
            yield _process(p)
        return
    with Pool(num_proc, initializer=_init_worker, initargs=(tokenizer_dir, data_cfg, truncate)) as pool:
        yield from pool.imap(_process, tsv_paths, chunksize=64)


# ---------------------------------------------------------------- cache

def _fingerprint(entries, data_cfg, tokenizer_dir):
    h = hashlib.md5()
    h.update(json.dumps({k: data_cfg[k] for k in DATA_KEYS}, sort_keys=True).encode())
    h.update(os.path.abspath(tokenizer_dir).encode())
    h.update(str(CACHE_VERSION).encode())
    for e in entries:
        h.update(e[1].encode())
    return h.hexdigest()


def build_cache(entries, data_cfg, tokenizer_dir, out_dir, num_proc=8, log=print):
    """Tokenize every page of `entries` into out_dir. Reuses an existing cache with the same fingerprint."""
    fp = _fingerprint(entries, data_cfg, tokenizer_dir)
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("fingerprint") == fp:
            log(f"[cache] reuse {out_dir} ({meta['n_pages']} pages)")
            return out_dir
        log(f"[cache] {out_dir} was built with different data settings/index; rebuilding")
    os.makedirs(out_dir, exist_ok=True)

    ids, boxes, wids, sids, lengths, sources, errors = [], [], [], [], [], [], []
    n_trunc_pages = 0
    for i, (tsv, pages, err) in enumerate(iter_encoded([e[1] for e in entries], tokenizer_dir, data_cfg,
                                                      num_proc=num_proc, truncate=True)):
        if err:
            errors.append(f"{tsv}\t{err}")
            continue
        for p in pages:
            ids.append(np.asarray(p["input_ids"], dtype=np.int32))
            boxes.append(np.asarray(p["bbox"], dtype=np.int16).reshape(-1, 4))
            wids.append(np.asarray(p["word_ids"], dtype=np.int32))
            sids.append(np.asarray(p["seg_ids"], dtype=np.int32))
            lengths.append(len(p["input_ids"]))
            sources.append(f"{tsv}\t{p['page_num']}")
            n_trunc_pages += int(p["n_words_kept"] < p["n_words"])
        if (i + 1) % 10000 == 0:
            log(f"[cache] {i + 1}/{len(entries)} documents")

    if not ids:
        raise RuntimeError(f"no pages encoded; first errors: {errors[:3]}")
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.save(os.path.join(out_dir, "input_ids.npy"), np.concatenate(ids))
    np.save(os.path.join(out_dir, "bbox.npy"), np.concatenate(boxes))
    np.save(os.path.join(out_dir, "word_ids.npy"), np.concatenate(wids))
    np.save(os.path.join(out_dir, "seg_ids.npy"), np.concatenate(sids))
    np.save(os.path.join(out_dir, "offsets.npy"), offsets)
    with open(os.path.join(out_dir, "sources.txt"), "w") as f:
        f.write("\n".join(sources) + "\n")
    with open(os.path.join(out_dir, "errors.txt"), "w") as f:
        f.write("\n".join(errors) + ("\n" if errors else ""))
    meta = {"fingerprint": fp, "n_docs": len(entries), "n_pages": len(lengths), "n_errors": len(errors),
            "n_truncated_pages": n_trunc_pages, "data": {k: data_cfg[k] for k in DATA_KEYS},
            "tokenizer_dir": os.path.abspath(tokenizer_dir)}
    with open(meta_path, "w") as f:  # written last: a crashed build is never reused
        json.dump(meta, f, indent=2)
    log(f"[cache] wrote {out_dir}: {len(lengths)} pages, {len(errors)} failed docs, "
        f"{n_trunc_pages} pages truncated at {data_cfg['max_seq_len']} tokens")
    return out_dir


class CachedPages(Dataset):
    def __init__(self, cache_dir):
        load = lambda n: np.load(os.path.join(cache_dir, n), mmap_mode="r")
        self.input_ids = load("input_ids.npy")
        self.bbox = load("bbox.npy")
        self.word_ids = load("word_ids.npy")
        self.seg_ids = load("seg_ids.npy")
        self.offsets = np.load(os.path.join(cache_dir, "offsets.npy"))

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return {
            "input_ids": np.array(self.input_ids[a:b], dtype=np.int64),
            "bbox": np.array(self.bbox[a:b], dtype=np.int64),
            "word_ids": np.array(self.word_ids[a:b], dtype=np.int64),
            "seg_ids": np.array(self.seg_ids[a:b], dtype=np.int64),
        }
