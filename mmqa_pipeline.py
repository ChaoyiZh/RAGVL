import faiss
import numpy as np
import torch
import ipdb
import json
from tqdm import tqdm
from utils.metrics import mmqa_metrics_approx
from utils.indexing_faiss import text_to_image
from utils.model_series import load_generator, load_reranker, load_clip
from utils.utils import infer, cal_relevance
from utils.llm_eval import qwen3vl_llm_eval, extract_score
import argparse


# ------------- CLIP + Rerank -------------
def clip_rerank_generate(
    val_dataset,
    ind,
    index_to_image_id,
    reranker_model_path,
    generator_path,
    reranker_model,
    tokenizer,
    image_processor,
    generator_model,
    save_path,
    clip_model,
    clip_tokenizer,
    clip_type,
    filter,
    mode,
    rerank_off,
    use_caption,
    topk=20,
    do_llm_eval=False,
):
    retrieval_correct = 0
    retrieval_num = 0
    retrieval_pos_num = 0

    ### For Retrieval ###
    retrieval_correct_5 = 0
    retrieval_num_5 = 0
    retrieval_correct_10 = 0
    retrieval_num_10 = 0

    acc_scores = {"ALL": []}
    llm_scores = []

    hard_examples = {}
    probabilities = {"gt": [], "false": []}
    with open("datasets/MMQA_ImageQ_metadata.json", "r") as f:
        metadata = json.load(f)

    with open(save_path, "w") as f:
        f.write("{\n")
        for datum in tqdm(val_dataset):
            qid = datum["qid"]
            question = datum["question"]
            answer = datum["answers"][0]["answer"]
            pos_imgs = datum["supporting_context"]

            pos_source = []
            retrieved_imgs = []
            rerank_imgs = {}

            for item in pos_imgs:
                pos_source.append(item["doc_id"])

            D, I = text_to_image(
                question, clip_model, ind, topk, clip_type, clip_tokenizer
            )
            for d, j in zip(D[0], I[0]):
                img_id = index_to_image_id[str(j)]
                retrieved_imgs.append(img_id)

            if not rerank_off:
                for id in retrieved_imgs:
                    img_path = "finetune/tasks/MMQA_imgs/" + metadata[id]["path"]
                    img_caption = metadata[id]["caption"]

                    if use_caption:
                        query = (
                            "Image Caption: "
                            + img_caption
                            + "\nQuestion: "
                            + question
                            + "\nBased on the image and its caption, is the image relevant to the question? Answer 'Yes' or 'No'."
                        )
                    else:
                        query = (
                            "Question: "
                            + question
                            + "\nIs this image relevant to the question? Answer 'Yes' or 'No'."
                        )

                    prob_yes = cal_relevance(
                        reranker_model_path,
                        img_path,
                        query,
                        reranker_model,
                        tokenizer,
                        image_processor,
                    )
                    rerank_imgs[id] = float(prob_yes)

                ####### MMQA取Top-1, WebQA取Top-2 #######
                top_sorted_imgs = dict(
                    sorted(rerank_imgs.items(), key=lambda item: item[1], reverse=True)[
                        :1
                    ]
                )

                filtered_imgs = [
                    key for key, val in top_sorted_imgs.items() if val >= filter
                ]

                ### For Retrieval ###
                top_sorted_imgs_5 = dict(
                    sorted(rerank_imgs.items(), key=lambda item: item[1], reverse=True)[
                        :5
                    ]
                )
                top_sorted_imgs_10 = dict(
                    sorted(rerank_imgs.items(), key=lambda item: item[1], reverse=True)[
                        :10
                    ]
                )
                filtered_imgs_5 = [
                    key for key, val in top_sorted_imgs_5.items() if val >= filter
                ]
                filtered_imgs_10 = [
                    key for key, val in top_sorted_imgs_10.items() if val >= filter
                ]

                intersect = set(pos_source).intersection(set(top_sorted_imgs.keys()))
                remaining = set(top_sorted_imgs.keys()).difference(intersect)

                for key in intersect:
                    probabilities["gt"].append(top_sorted_imgs[key])

                for key in remaining:
                    probabilities["false"].append(top_sorted_imgs[key])

            else:
                top_sorted_imgs = retrieved_imgs
                filtered_imgs = retrieved_imgs
                intersect = set(pos_source).intersection(set(retrieved_imgs))
                remaining = set(top_sorted_imgs).difference(intersect)

            if len(intersect) == 0:
                hard_examples[qid] = datum

            retrieval_num += len(filtered_imgs)
            retrieval_pos_num += len(pos_source)
            retrieval_correct += len(set(pos_source).intersection(set(filtered_imgs)))

            ### For Retrieval ###
            if not rerank_off:
                retrieval_num_5 += len(filtered_imgs_5)
                retrieval_correct_5 += len(
                    set(pos_source).intersection(set(filtered_imgs_5))
                )

                retrieval_num_10 += len(filtered_imgs_10)
                retrieval_correct_10 += len(
                    set(pos_source).intersection(set(filtered_imgs_10))
                )

            if generator_model != None:
                IMAGE_PATH = ""
                for i in range(len(filtered_imgs)):
                    IMAGE_PATH += (
                        "finetune/tasks/MMQA_imgs/" + metadata[filtered_imgs[i]]["path"]
                    )

                    if i != len(filtered_imgs) - 1:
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

                output_json = {
                    "question": question,
                    "generator_answer": output,
                    "answer": answer,
                    "gt_images": pos_source,
                    "retrieved_images": top_sorted_imgs,
                }

                if do_llm_eval:
                    llm_eval_output = qwen3vl_llm_eval(
                        question, answer, output, generator_model, tokenizer
                    )
                    score = extract_score(llm_eval_output)
                    llm_scores.append(score if score is not None else 0)
                    output_json["llm_eval_output"] = llm_eval_output
                    output_json["llm_score"] = score

                new_data = json.dumps({qid: output_json})[1:-1]
                f.write(f"    {new_data},\n")  # 写入缩进的键值对

        f.write("}")

    if not rerank_off:
        with open(
            "logs/mmqa/"
            + reranker_model_path.split("/")[-1]
            + "_mmqa_distribution_prob_"
            + mode
            + ".json",
            "w",
        ) as json_file:
            json.dump(probabilities, json_file, indent=4)

    gen_acc = float(np.mean(acc_scores["ALL"]))
    print("Generation ACC:", gen_acc)

    metrics = {"Generation ACC": gen_acc}

    if do_llm_eval:
        llm_score = float(np.mean(llm_scores))
        print("LLM Score:", llm_score)
        metrics["LLM Score"] = llm_score

    print("Hard examples count:", len(hard_examples))

    metrics_path = save_path.replace(".json", "_metrics.json")
    import os
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"指标已保存至: {metrics_path}")

    return hard_examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip_type", type=str, default="clip")
    parser.add_argument("--reranker_model", type=str, default="caption_lora")
    parser.add_argument("--generator_model", type=str, default="noise_injected_lora")
    parser.add_argument("--series", type=str, default="llava")
    parser.add_argument("--datasets", type=str, default="test")
    parser.add_argument("--filter", type=float, default=0)
    parser.add_argument("--rerank_off", default=False, action="store_true")
    parser.add_argument("--clip_topk", type=int, default=20)
    parser.add_argument("--llm_eval", default=False, action="store_true")

    args = parser.parse_args()
    print(args)

    clip_model, _, clip_tokenizer = load_clip(args)

    if not args.rerank_off:
        (tokenizer, reranker_model, image_processor), reranker_model_path = (
            load_reranker(args, "mmqa")
        )
    else:
        reranker_model = None
        reranker_model_path = "off/rerank_off"

    if args.generator_model == "blend_lora":
        generator_path = reranker_model_path
        generator_model = reranker_model
    elif args.generator_model == "None":
        generator_model = None
        generator_path = None
    else:
        (tokenizer, generator_model, image_processor), generator_path = load_generator(
            args, "mmqa"
        )

    with open("datasets/MMQA_" + args.datasets + "_image.json", "r") as f:
        val_dataset = json.load(f)

    with open("datasets/MMQA_" + args.datasets + "_image_index_to_id.json", "r") as f:
        index_to_image_id = json.load(f)

    index = faiss.read_index(
        "datasets/faiss_index/MMQA_"
        + args.datasets
        + "_image_"
        + args.clip_type
        + ".index"
    )

    save_path = (
        "logs/mmqa/"
        + args.series + "_"
        + reranker_model_path.split("/")[-1]
        + "_mmqa_"
        + (
            "_".join(
                [
                    attr
                    for attr in [
                        "answer_set",
                        args.reranker_model,
                        args.generator_model,
                        str(args.filter)[2:],
                        (
                            "clip_top" + str(args.clip_topk)
                            if args.clip_topk != 20
                            else ""
                        ),
                        args.datasets,
                    ]
                    if attr != ""
                ]
            )
            + ".json"
        )
    )

    with torch.no_grad():
        clip_rerank_generate(
            val_dataset,
            index,
            index_to_image_id,
            reranker_model_path,
            generator_path,
            reranker_model,
            tokenizer,
            image_processor,
            generator_model,
            save_path,
            clip_model,
            clip_tokenizer,
            clip_type=args.clip_type,
            filter=args.filter,
            mode=args.datasets,
            rerank_off=args.rerank_off,
            use_caption=True if "caption" in args.reranker_model else False,
            topk=args.clip_topk,
            do_llm_eval=args.llm_eval,
        )

    print(args)
