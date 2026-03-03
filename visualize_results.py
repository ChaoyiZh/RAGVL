"""
可视化 MMQA / WebQA 检索与生成结果（自动检测数据集类型）

用法:
  # MMQA
  python visualize_results.py --log logs/mmqa/xxx.json

  # WebQA（可选传入 dataset_json 以获得精确的 qcate 评分）
  python visualize_results.py --log logs/webqa/xxx.json
  python visualize_results.py --log logs/webqa/xxx.json \
      --dataset_json datasets/WebQA_test_image.json
"""
import argparse
import json
import os
import re
import sys
import gradio as gr
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))
from metrics import mmqa_metrics_approx, webqa_metrics_approx


MMQA_IMG_ROOT = "finetune/tasks/MMQA_imgs"
WEBQA_IMG_ROOT = "datasets/val_image"


# ─────────────────────────── I/O ────────────────────────────

def load_log(log_path):
    with open(log_path) as f:
        content = f.read().strip()
    # 去除多余的尾随逗号（pipeline 逐行写入时产生）
    content = re.sub(r",(\s*[}\]])", r"\1", content)
    if not content.endswith("}"):
        content += "}"
    return json.loads(content)


def load_dataset_qcate(dataset_json_path):
    """返回 {qid: Qcate} 映射，用于 WebQA 精确评分。"""
    if not dataset_json_path or not os.path.exists(dataset_json_path):
        return {}
    with open(dataset_json_path) as f:
        data = json.load(f)
    return {qid: datum.get("Qcate", "text") for qid, datum in data.items()}


def detect_dataset(logs):
    first = next(iter(logs.values()))
    return "webqa" if "em_answer" in first else "mmqa"


# ─────────────────────────── 图片加载 ────────────────────────

def get_mmqa_image(doc_id, metadata):
    if not doc_id or doc_id not in metadata:
        return None
    try:
        return Image.open(os.path.join(MMQA_IMG_ROOT, metadata[doc_id]["path"])).convert("RGB")
    except Exception:
        return None


def get_webqa_image(image_id):
    if not image_id:
        return None
    try:
        return Image.open(os.path.join(WEBQA_IMG_ROOT, f"{image_id}.png")).convert("RGB")
    except Exception:
        return None


# ─────────────────────────── 样本构建 ────────────────────────

def build_samples_mmqa(logs, metadata):
    is_oracle = all("retrieved_images" not in v for v in logs.values())
    samples = []
    for qid, entry in logs.items():
        gt_id = entry["gt_images"][0] if entry["gt_images"] else None
        ret_id = gt_id if is_oracle else _get_top1(entry.get("retrieved_images"))
        hit = is_oracle or (gt_id == ret_id)
        qcate = "number" if "how many" in entry["question"].lower() else "normal"
        correct = mmqa_metrics_approx(entry["generator_answer"], entry["answer"], qcate) == 1.0
        samples.append({
            "qid": qid,
            "question": entry["question"],
            "gt_answer": entry["answer"],
            "pred_answer": entry["generator_answer"],
            "gt_ids": [gt_id] if gt_id else [],
            "ret_ids": [ret_id] if ret_id else [],
            "retrieval_hit": hit,
            "answer_correct": correct,
            "gt_imgs": [get_mmqa_image(gt_id, metadata)],
            "ret_imgs": [get_mmqa_image(ret_id, metadata)],
            "is_oracle": is_oracle,
            "llm_score": entry.get("llm_score"),
            "llm_eval_output": entry.get("llm_eval_output", ""),
            "dataset": "mmqa",
        })
    return samples


def build_samples_webqa(logs, qcate_map):
    is_oracle = all("retrieved_images" not in v for v in logs.values())
    samples = []
    for qid, entry in logs.items():
        gt_ids = entry.get("gt_images", [])
        ret_ids = entry.get("retrieved_images", gt_ids if is_oracle else [])
        hit = is_oracle or bool(set(gt_ids) & set(ret_ids))
        qcate = qcate_map.get(qid, "text")
        correct = webqa_metrics_approx(
            entry["generator_answer"], entry["em_answer"], qcate
        ) > 0.0
        samples.append({
            "qid": qid,
            "question": entry["question"],
            "gt_answer": entry["em_answer"],
            "pred_answer": entry["generator_answer"],
            "gt_ids": gt_ids,
            "ret_ids": ret_ids,
            "retrieval_hit": hit,
            "answer_correct": correct,
            "gt_imgs": [get_webqa_image(iid) for iid in gt_ids],
            "ret_imgs": [get_webqa_image(iid) for iid in ret_ids],
            "is_oracle": is_oracle,
            "llm_score": entry.get("llm_score"),
            "llm_eval_output": entry.get("llm_eval_output", ""),
            "dataset": "webqa",
        })
    return samples


def _get_top1(retrieved):
    if isinstance(retrieved, list):
        return retrieved[0] if retrieved else None
    if isinstance(retrieved, dict):
        return next(iter(retrieved), None)
    return None


# ─────────────────────────── Gradio App ──────────────────────

def make_app(samples, dataset):
    total = len(samples)
    indices = list(range(total))
    is_webqa = dataset == "webqa"

    filter_options = [
        "全部",
        "检索命中 + 回答正确",
        "检索命中 + 回答错误",
        "检索未命中 + 回答正确",
        "检索未命中 + 回答错误",
    ]

    def filter_samples(mode):
        if mode == "全部":
            return list(range(total))
        hit_map = {
            "检索命中 + 回答正确":   (True,  True),
            "检索命中 + 回答错误":   (True,  False),
            "检索未命中 + 回答正确": (False, True),
            "检索未命中 + 回答错误": (False, False),
        }
        hit, correct = hit_map[mode]
        return [i for i, s in enumerate(samples)
                if s["retrieval_hit"] == hit and s["answer_correct"] == correct]

    def show(idx, filtered_ids):
        if not filtered_ids:
            empty = [None, None, None, None, "无数据", "—", "—", "—", "—", "—"]
            return empty
        s = samples[filtered_ids[int(idx)]]

        retrieval_tag = "✅ 命中" if s["retrieval_hit"] else "❌ 未命中"
        answer_tag    = "✅ 正确" if s["answer_correct"] else "❌ 错误"
        llm_score_str = f"{s['llm_score']:.2f}" if s["llm_score"] is not None else "N/A"

        gt_id_str  = ", ".join(s["gt_ids"])  if s["gt_ids"]  else "—"
        ret_id_str = ", ".join(s["ret_ids"]) if s["ret_ids"] else "—"

        info = (
            f"**QID:** {s['qid']}\n\n"
            f"**GT 图片:** {gt_id_str}　　**检索图片:** {ret_id_str}\n\n"
            f"**检索结果:** {retrieval_tag}　　**回答结果:** {answer_tag}　　**LLM Score:** {llm_score_str}"
        )

        gt_img1  = s["gt_imgs"][0]  if len(s["gt_imgs"])  > 0 else None
        gt_img2  = s["gt_imgs"][1]  if len(s["gt_imgs"])  > 1 else None
        ret_img1 = s["ret_imgs"][0] if len(s["ret_imgs"]) > 0 else None
        ret_img2 = s["ret_imgs"][1] if len(s["ret_imgs"]) > 1 else None

        counter_str = f"{int(idx)+1} / {len(filtered_ids)}"
        return [gt_img1, gt_img2, ret_img1, ret_img2, info,
                s["question"], s["gt_answer"], s["pred_answer"],
                counter_str, s["llm_eval_output"] or ""]

    dataset_label = "WebQA" if is_webqa else "MMQA"

    with gr.Blocks(title=f"{dataset_label} 结果可视化") as demo:
        gr.Markdown(f"# {dataset_label} 检索 & 生成结果可视化")

        n_hit     = sum(s["retrieval_hit"]  for s in samples)
        n_correct = sum(s["answer_correct"] for s in samples)
        llm_valid = [s["llm_score"] for s in samples if s["llm_score"] is not None]
        llm_summary = (
            f"　　**LLM 平均分:** {sum(llm_valid)/len(llm_valid):.3f}" if llm_valid else ""
        )
        is_oracle_mode = all(s["is_oracle"] for s in samples)
        gr.Markdown(
            f"**总样本:** {total}　　"
            f"**检索命中率:** {n_hit}/{total} ({100*n_hit/total:.1f}%)　　"
            f"**回答准确率:** {n_correct}/{total} ({100*n_correct/total:.1f}%)"
            + llm_summary
        )

        with gr.Row():
            filter_dd = gr.Dropdown(filter_options, value="全部", label="筛选条件")
            counter   = gr.Textbox(label="当前位置", interactive=False, scale=1)

        filtered_state = gr.State(indices)

        # GT 图片行：最多2张（WebQA multi），MMQA 只显示1张
        with gr.Row():
            gt_img1 = gr.Image(label="GT 图片 1", type="pil", height=300)
            gt_img2 = gr.Image(label="GT 图片 2", type="pil", height=300,
                               visible=is_webqa)

        # 检索图片行：oracle 模式隐藏
        with gr.Row():
            ret_img1 = gr.Image(
                label="检索图片 1（Top-1）" if not is_webqa else "检索图片 1",
                type="pil", height=300, visible=not is_oracle_mode
            )
            ret_img2 = gr.Image(
                label="检索图片 2", type="pil", height=300,
                visible=(is_webqa and not is_oracle_mode)
            )

        info_md  = gr.Markdown()
        question = gr.Textbox(label="问题",     interactive=False)
        gt_ans   = gr.Textbox(label="GT 答案",  interactive=False)
        pred_ans = gr.Textbox(label="预测答案", interactive=False)
        has_llm  = any(s["llm_score"] is not None for s in samples)
        llm_out  = gr.Textbox(label="LLM 评分输出", interactive=False, visible=has_llm)

        with gr.Row():
            prev_btn = gr.Button("⬅ 上一条")
            slider   = gr.Slider(0, total - 1, value=0, step=1, label="样本索引")
            next_btn = gr.Button("下一条 ➡")

        outputs = [gt_img1, gt_img2, ret_img1, ret_img2,
                   info_md, question, gt_ans, pred_ans, counter, llm_out]

        def on_filter(mode):
            ids = filter_samples(mode)
            return ids, gr.update(value=0, maximum=max(len(ids)-1, 0)), *show(0, ids)

        def on_slider(idx, ids):
            return show(max(0, min(int(idx), len(ids)-1)), ids)

        def on_prev(idx, ids):
            new = max(0, int(idx)-1)
            return new, *show(new, ids)

        def on_next(idx, ids):
            new = min(len(ids)-1, int(idx)+1)
            return new, *show(new, ids)

        filter_dd.change(on_filter, inputs=filter_dd,
                         outputs=[filtered_state, slider] + outputs)
        slider.release(on_slider, inputs=[slider, filtered_state], outputs=outputs)
        prev_btn.click(on_prev, inputs=[slider, filtered_state],
                       outputs=[slider] + outputs)
        next_btn.click(on_next, inputs=[slider, filtered_state],
                       outputs=[slider] + outputs)

        demo.load(lambda: show(0, indices), outputs=outputs)

    return demo


# ─────────────────────────── main ────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=str, required=True)
    parser.add_argument("--metadata", type=str,
                        default="datasets/MMQA_ImageQ_metadata.json",
                        help="MMQA only: image metadata JSON")
    parser.add_argument("--dataset_json", type=str, default=None,
                        help="WebQA only: dataset JSON for accurate qcate scoring "
                             "(e.g. datasets/WebQA_test_image.json)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print(f"加载日志: {args.log}")
    logs = load_log(args.log)
    dataset = detect_dataset(logs)
    print(f"检测到数据集类型: {dataset.upper()}，共 {len(logs)} 条样本")

    if dataset == "webqa":
        qcate_map = load_dataset_qcate(args.dataset_json)
        if qcate_map:
            print(f"已加载 qcate 映射（{len(qcate_map)} 条），使用精确评分")
        else:
            print("未提供 --dataset_json，qcate 默认为 'text'（评分为近似值）")
        samples = build_samples_webqa(logs, qcate_map)
    else:
        with open(args.metadata) as f:
            metadata = json.load(f)
        samples = build_samples_mmqa(logs, metadata)

    app = make_app(samples, dataset)
    app.launch(server_port=args.port, share=False)


if __name__ == "__main__":
    main()
