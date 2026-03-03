"""Print all experiment results as two tables with datasets side by side:
  Table 1 - Retrieval metrics (pre / recall / F1): MMQA | WebQA
  Table 2 - Generation accuracy (oracle & pipeline): MMQA | WebQA
"""

import json
import os

LOGS = os.path.join(os.path.dirname(__file__), "logs")


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(v):
    if v is None:
        return "  -   "
    return f"{v * 100:.2f}%"


def row_str(cells, widths):
    return "| " + " | ".join(c.center(w) for c, w in zip(cells, widths)) + " |"


def sep_str(widths):
    return "+-" + "-+-".join("-" * w for w in widths) + "-+"


def group_header(labels, widths, span_widths):
    """Build a header row where each label spans multiple columns."""
    parts = []
    for label, cols in zip(labels, span_widths):
        total = sum(widths[c] for c in cols) + 3 * (len(cols) - 1)
        parts.append(label.center(total))
    return "| " + " | ".join(parts) + " |"


# ──────────────────────────────────────────────
# Table 1: Retrieval Recall  (MMQA left | WebQA right)
# columns: R@1 R@5 R@10 | R@2 R@5 R@10
# ──────────────────────────────────────────────
mmqa_topks  = [1, 5, 10]
webqa_topks = [2, 5, 10]

# col widths: [method, mmqa R@1, R@5, R@10, webqa R@2, R@5, R@10]
METHOD_W = 22
cw1 = [METHOD_W, 8, 8, 8,  8, 8, 8]

mmqa_recalls  = [load(os.path.join(LOGS, "mmqa",  f"retrieval_clip_top{k}_test_metrics.json")) for k in mmqa_topks]
webqa_recalls = [load(os.path.join(LOGS, "webqa", f"retrieval_clip_top{k}_test_metrics.json")) for k in webqa_topks]

mmqa_span  = sum(cw1[1:4]) + 3 * 2
webqa_span = sum(cw1[4:])  + 3 * 2

retrieval_methods = [
    ("CLIP-ViT-L/14@336px",
     [d["recall"] if d else None for d in mmqa_recalls],
     [d["recall"] if d else None for d in webqa_recalls]),
]

print("\n=== Table 1: Retrieval Recall ===\n")
full_sep = sep_str(cw1)
print(full_sep)
print("| " + " ".center(METHOD_W) + " | " +
      "MMQA".center(mmqa_span) + " | " +
      "WebQA".center(webqa_span) + " |")
print(full_sep)
print(row_str(["Method"] + [f"R@{k}" for k in mmqa_topks] + [f"R@{k}" for k in webqa_topks], cw1))
print(full_sep)
for method_name, m_recalls, w_recalls in retrieval_methods:
    print(row_str(
        [method_name] +
        [fmt(v) if v is not None else "  -   " for v in m_recalls] +
        [fmt(v) if v is not None else "  -   " for v in w_recalls],
        cw1))
print(full_sep)


# ──────────────────────────────────────────────
# Table 2: Generation Accuracy  (MMQA left | WebQA right)
# ──────────────────────────────────────────────
gen_configs = [
    # (model_label, setting,
    #  mmqa_fname,                                                              webqa_fname)
    ("internvl2-2b", "oracle",
     "internvl2-2b_oracle_base_test_metrics.json",
     "internvl2-2b_oracle_base_test_metrics.json"),
    ("internvl2-2b", "vanilla rag",
     "internvl2-2b_rerank_off_mmqa_answer_set_caption_lora_base_0_clip_top1_test_metrics.json",
     "internvl2-2b_rerank_off_webqa_answer_set_caption_lora_base_0_clip_top2_test_metrics.json"),
    ("qwen3vl-8b",   "oracle",
     "qwen3vl-8b_oracle_base_test_metrics.json",
     "qwen3vl-8b_oracle_base_test_metrics.json"),
    ("qwen3vl-8b",   "vanilla rag",
     "qwen3vl-8b_rerank_off_mmqa_answer_set_caption_lora_base_0_clip_top1_test_metrics.json",
     "qwen3vl-8b_rerank_off_webqa_answer_set_caption_lora_base_0_clip_top2_test_metrics.json"),
]

# cols: model, setting | mmqa: Gen ACC, LLM Score | webqa: Gen ACC, Single, Multi, LLM Score
cw2 = [13, 11,  9, 9,  9, 9, 9, 9]

print("\n=== Table 2: Generation Accuracy ===\n")

full_sep2 = sep_str(cw2)
print(full_sep2)

# dataset group header (model+setting columns have no group label)
model_col_total = cw2[0] + 3 + cw2[1]
mmqa_col_total  = cw2[2] + 3 + cw2[3]
webqa_col_total = cw2[4] + 3 + cw2[5] + 3 + cw2[6] + 3 + cw2[7]
print("| " +
      " ".center(model_col_total) + " | " +
      "MMQA".center(mmqa_col_total) + " | " +
      "WebQA".center(webqa_col_total) + " |")
print(full_sep2)
print(row_str(
    ["Model", "Setting",
     "Gen ACC", "LLM Score",
     "Gen ACC", "Single ACC", "Multi ACC", "LLM Score"],
    cw2))
print(full_sep2)

for model, setting, mf, wf in gen_configs:
    dm = load(os.path.join(LOGS, "mmqa",  mf))
    dw = load(os.path.join(LOGS, "webqa", wf))

    cells = [
        model, setting,
        fmt(dm.get("Generation ACC")) if dm else "  -   ",
        fmt(dm.get("LLM Score"))      if dm else "  -   ",
        fmt(dw.get("Generation ACC")) if dw else "  -   ",
        fmt(dw.get("Single Img ACC")) if dw else "  -   ",
        fmt(dw.get("Multi Imgs ACC")) if dw else "  -   ",
        fmt(dw.get("LLM Score"))      if dw else "  -   ",
    ]
    print(row_str(cells, cw2))

print(full_sep2)
print()
