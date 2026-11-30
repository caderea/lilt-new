"""Read AWS Textract word-level TSV files into words + boxes for LiLT.

Expected columns (header row required):
    level page_num block_num par_num line_num word_num left top width height conf text text_type
`left/top/width/height` are Textract ratios in [0, 1]. Boxes are returned as
[x0, y0, x1, y1] integers in [0, 1000], which is what LiLT expects.
"""
import csv

import pandas as pd

REQUIRED_COLUMNS = [
    "level", "page_num", "block_num", "par_num", "line_num", "word_num",
    "left", "top", "width", "height", "conf", "text", "text_type",
]
WORD_LEVEL = 5
ROW_TOLERANCE = 10  # topleft order: line tops within 10/1000 of the page height count as the same row


def read_textract_tsv(path):
    # dtype=str + keep_default_na=False: "012345" stays a string and words like "NA"/"null" are not
    # turned into NaN. QUOTE_NONE: a lone `"` in OCR text must not start a quoted field.
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                     quoting=csv.QUOTE_NONE, encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; got {list(df.columns)}")
    return df


def _to_box(left, top, width, height):
    x0, y0 = left * 1000.0, top * 1000.0
    x1, y1 = (left + width) * 1000.0, (top + height) * 1000.0
    box = [int(round(v)) for v in (x0, y0, x1, y1)]
    box = [min(max(v, 0), 1000) for v in box]
    if box[2] < box[0]:
        box[2] = box[0]
    if box[3] < box[1]:
        box[3] = box[1]
    return box


def tsv_to_pages(path, box_level="line", reading_order="textract", min_conf=0.0,
                 keep_handwriting=True, extra_columns=()):
    """Return a list of pages: {"page_num", "words", "boxes", "seg_ids", **extra_columns}.

    seg_ids[i] identifies the box group of word i: the line index for box_level="line"
    (all words of a line share the line box), the word index for box_level="word".
    `extra_columns` (e.g. ("label",) for NER) are carried along per word.
    """
    df = read_textract_tsv(path)
    for c in extra_columns:
        if c not in df.columns:
            raise ValueError(f"{path}: missing column '{c}'")
    df = df[df["level"].str.strip() == str(WORD_LEVEL)]
    df = df[df["text"].str.strip() != ""]
    if not keep_handwriting:
        df = df[df["text_type"].str.strip().str.upper() != "HANDWRITING"]
    if min_conf > 0:
        conf = pd.to_numeric(df["conf"], errors="coerce").fillna(0.0)
        df = df[conf >= min_conf]

    int_cols = ["page_num", "block_num", "par_num", "line_num", "word_num"]
    float_cols = ["left", "top", "width", "height"]
    df = df.copy()
    for c in int_cols:
        df[c] = df[c].astype(int)
    for c in float_cols:
        df[c] = df[c].astype(float)

    pages = []
    for page_num, page in df.groupby("page_num", sort=True):
        page = page.sort_values("word_num", kind="stable")  # Textract reading order
        words = [t.strip() for t in page["text"].tolist()]
        word_boxes = [_to_box(l, t, w, h) for l, t, w, h in
                      zip(page["left"], page["top"], page["width"], page["height"])]
        line_keys = list(zip(page["block_num"], page["par_num"], page["line_num"]))

        # line boxes = union of the line's word boxes
        line_index, line_box = {}, []
        for key, b in zip(line_keys, word_boxes):
            if key not in line_index:
                line_index[key] = len(line_box)
                line_box.append(list(b))
            else:
                lb = line_box[line_index[key]]
                lb[0], lb[1] = min(lb[0], b[0]), min(lb[1], b[1])
                lb[2], lb[3] = max(lb[2], b[2]), max(lb[3], b[3])
        line_ids = [line_index[k] for k in line_keys]

        order = list(range(len(words)))
        if reading_order == "topleft":
            # rows of lines top-to-bottom, left-to-right within a row; word order inside a line kept
            order.sort(key=lambda i: (line_box[line_ids[i]][1] // ROW_TOLERANCE,
                                      line_box[line_ids[i]][0], line_ids[i], i))

        if box_level == "line":
            boxes = [list(line_box[line_ids[i]]) for i in order]
            seg_ids = [line_ids[i] for i in order]
        else:
            boxes = [list(word_boxes[i]) for i in order]
            seg_ids = list(range(len(order)))
        item = {"page_num": int(page_num), "words": [words[i] for i in order],
                "boxes": boxes, "seg_ids": seg_ids}
        for c in extra_columns:
            vals = [v.strip() for v in page[c].tolist()]
            item[c] = [vals[i] for i in order]
        pages.append(item)
    return pages
