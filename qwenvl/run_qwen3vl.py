import os
import torch


def _build_messages(image_path, question):
    """Simple mode: all images first, then the question text."""
    content = []
    if image_path:
        for img in image_path.split(","):
            img = img.strip()
            if img:
                if img.startswith(("http://", "https://", "data:")):
                    content.append({"type": "image", "image": img})
                else:
                    content.append({"type": "image", "image": os.path.abspath(img)})
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}]


def _build_messages_interleaved(image_labels, question):
    """Interleaved mode: each image is preceded by a text label.

    Args:
        image_labels: list of (image_path, label_str), e.g.
            [("path/to/img.png", "Retrieved evidence"),
             ("path/to/crop.png", "Zoomed-in region (columns)")]
        question: the final text prompt
    """
    content = []
    for img_path, label in image_labels:
        img_path = img_path.strip()
        if label:
            content.append({"type": "text", "text": f"{label}:"})
        if img_path.startswith(("http://", "https://", "data:")):
            content.append({"type": "image", "image": img_path})
        else:
            content.append({"type": "image", "image": os.path.abspath(img_path)})
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}]


def qwen3vl_eval_relevance(image_path, question, model, processor):
    messages = _build_messages(image_path, question)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=False,
        )

    logits = outputs.scores[0][0]

    yes_token_id = processor.tokenizer("Yes", add_special_tokens=False).input_ids[-1]
    no_token_id = processor.tokenizer("No", add_special_tokens=False).input_ids[-1]

    probs = (
        torch.nn.functional.softmax(
            torch.FloatTensor([logits[yes_token_id], logits[no_token_id]]),
            dim=0,
        )
        .detach()
        .cpu()
        .numpy()
    )

    return probs[0]


def qwen3vl_chat_interleaved(image_labels, question, model, processor):
    """Send labeled images interleaved with text.

    Args:
        image_labels: list of (image_path, label_str)
        question: final text prompt
    """
    messages = _build_messages_interleaved(image_labels, question)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


def qwen3vl_chat(image_path, question, model, processor):
    messages = _build_messages(image_path, question)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


if __name__ == "__main__":
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_path = "Qwen/Qwen3-VL-7B-Instruct"

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    ).eval()

    image_path = "assets/framework.png"
    query = "Describe this image briefly."
    response = qwen3vl_chat(image_path, query, model, processor)
    print("Chat response:", response)
