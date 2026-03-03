import torch
import ipdb
import json
from tqdm import tqdm
import numpy as np

from utils.metrics import mmqa_metrics_approx
from utils.model_series import load_generator
from utils.utils import infer
from utils.llm_eval import qwen3vl_llm_eval, extract_score
import argparse


############### CLIP + Rerank ###############
def baseline_generate(
    val_dataset,
    generator_path,
    tokenizer,
    image_processor,
    generator_model,
    save_path=None,
    do_llm_eval=False,
):
    acc_scores = {"ALL": []}
    llm_scores = []
    results = {}

    with open("datasets/MMQA_ImageQ_metadata.json", "r") as f:
        metadata = json.load(f)

    for datum in tqdm(val_dataset):
        qid = datum["qid"]
        question = datum["question"]
        answer = datum["answers"][0]["answer"]
        pos_imgs = datum["supporting_context"]

        pos_source = []

        for item in pos_imgs:
            pos_source.append(item["doc_id"])

        IMAGE_PATH = ""
        for i in range(len(pos_source)):
            IMAGE_PATH += "finetune/tasks/MMQA_imgs/" + metadata[pos_source[i]]["path"]
            if i != len(pos_source) - 1:
                IMAGE_PATH += ","

        output = infer(
            generator_path,
            IMAGE_PATH,
            question,
            generator_model,
            tokenizer,
            image_processor,
            from_array=False,
        )

        if "how many" in question.lower():
            qcate = "number"
        else:
            qcate = "normal"

        accuracy = mmqa_metrics_approx(output, answer, qcate)
        acc_scores["ALL"].append(accuracy)

        sample = {
            "question": question,
            "answer": answer,
            "generator_answer": output,
            "gt_images": pos_source,
        }

        if do_llm_eval:
            llm_eval_output = qwen3vl_llm_eval(
                question, answer, output, generator_model, tokenizer
            )
            score = extract_score(llm_eval_output)
            llm_scores.append(score if score is not None else 0)
            sample["llm_eval_output"] = llm_eval_output
            sample["llm_score"] = score

        results[qid] = sample

    gen_acc = float(np.mean(acc_scores["ALL"]))
    print("Generation ACC:", gen_acc)

    metrics = {"Generation ACC": gen_acc}

    if do_llm_eval:
        llm_score = float(np.mean(llm_scores))
        print("LLM Score:", llm_score)
        metrics["LLM Score"] = llm_score

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(results, f, indent=4)
        print(f"结果已保存至: {save_path}")

        metrics_path = save_path.replace(".json", "_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        print(f"指标已保存至: {metrics_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="test")
    parser.add_argument("--generator_model", type=str, default="noise_injected_lora")
    parser.add_argument("--series", type=str, default="llava")
    parser.add_argument("--llm_eval", default=False, action="store_true")
    args = parser.parse_args()
    print(args)

    (tokenizer, generator_model, image_processor), generator_path = load_generator(
        args, "mmqa"
    )

    if args.datasets == "test":
        with open("datasets/MMQA_test_image.json", "r") as f:
            val_dataset = json.load(f)

    elif args.datasets == "dev":
        with open("datasets/MMQA_test_image.json", "r") as f:
            val_dataset = json.load(f)

    save_path = (
        f"logs/mmqa/{args.series}_oracle_{args.generator_model}_{args.datasets}.json"
    )

    with torch.no_grad():
        baseline_generate(
            val_dataset,
            generator_path,
            tokenizer,
            image_processor,
            generator_model,
            save_path=save_path,
            do_llm_eval=args.llm_eval,
        )

    print(args)


if __name__ == "__main__":
    main()
