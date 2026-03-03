

def _get_model_name_from_path(model_path):
    from llava.mm_utils import get_model_name_from_path
    return get_model_name_from_path(model_path)


def cal_relevance(model_path, image_path, question, model, tokenizer, image_processor):

    if "qwen3vl" in model_path.lower() or "qwen3-vl" in model_path.lower():
        from qwenvl.run_qwen3vl import qwen3vl_eval_relevance
        prob = qwen3vl_eval_relevance(image_path, question, model, tokenizer)
    elif "qwen-vl" in model_path.lower():
        from qwenvl.run_qwenvl import qwen_eval_relevance
        prob = qwen_eval_relevance(image_path, question, model, tokenizer)
    else:
        args = type(
            "Args",
            (),
            {
                "model_path": model_path,
                "model_base": None,
                "model_name": _get_model_name_from_path(model_path),
                "query": question,
                "conv_mode": None,
                "image_file": image_path,
                "sep": ",",
                "temperature": 0,
                "top_p": None,
                "num_beams": 1,
                "max_new_tokens": 512,
            },
        )()

        if "llava" in model_path:
            from llava.eval.run_llava import llava_eval_relevance
            prob = llava_eval_relevance(args, tokenizer, model, image_processor)
        elif "mplug-owl2" in model_path:
            from mplug_owl2.evaluate.run_mplug_owl2 import owl_eval_relevance
            prob = owl_eval_relevance(args, tokenizer, model, image_processor)
        elif "internvl" in model_path.lower():
            from internvl_chat.eval.run_internvl import internvl_eval_relevance
            prob = internvl_eval_relevance(args, tokenizer, model)

    return prob


def infer(
    model_path,
    image_file,
    question,
    model,
    tokenizer,
    image_processor,
    from_array=False,
    image_labels=None,
):
    """Run VQA inference.

    Args:
        image_labels: optional list of (image_path, label_str) for interleaved
            multi-evidence prompting, e.g.
            [("retrieved.png", "Retrieved evidence image"),
             ("crop.png",      "Zoomed-in region related to 'columns'")]
            When provided, overrides image_file and uses interleaved format.
    """
    if "webqa" in model_path:
        prompt_template = question
    else:
        prompt_template = (
            f"{question}\nAnswer the question using a single word or phrase."
        )

    if "qwen3vl" in model_path.lower() or "qwen3-vl" in model_path.lower():
        if image_labels is not None:
            from qwenvl.run_qwen3vl import qwen3vl_chat_interleaved
            output = qwen3vl_chat_interleaved(image_labels, prompt_template, model, tokenizer)
        else:
            from qwenvl.run_qwen3vl import qwen3vl_chat
            output = qwen3vl_chat(image_file, prompt_template, model, tokenizer)
    elif "qwen-vl" in model_path.lower():
        from qwenvl.run_qwenvl import qwen_chat
        output = qwen_chat(image_file, prompt_template, model, tokenizer)
    else:
        args = type(
            "Args",
            (),
            {
                "model_path": model_path,
                "model_base": None,
                "model_name": _get_model_name_from_path(model_path),
                "query": prompt_template,
                "conv_mode": None,
                "image_file": image_file,
                "sep": ",",
                "temperature": 0,
                "top_p": None,
                "num_beams": 1,
                "max_new_tokens": 512,
            },
        )()

        if "llava" in model_path:
            from llava.eval.run_llava import llava_chat
            output = llava_chat(
                args,
                tokenizer,
                model,
                image_processor,
                from_array=from_array,
            )
        elif "mplug-owl2" in model_path:
            from mplug_owl2.evaluate.run_mplug_owl2 import owl_chat
            output = owl_chat(args, tokenizer, model, image_processor)
        elif "internvl" in model_path.lower():
            from internvl_chat.eval.run_internvl import internvl_chat
            output = internvl_chat(args, tokenizer, model)

    return output
