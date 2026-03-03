"""
Extract WebQA images from imgs.tsv into datasets/val_image/{image_id}.png

Usage:
    python prepare_webqa_images.py \
        --tsv /path/to/imgs.tsv \
        --lineidx /path/to/imgs.lineidx \
        --split test        # or dev, or all
        --out datasets/val_image

The script collects all image IDs needed from:
  - datasets/WebQA_{split}_image_index_to_id.json  (all FAISS candidate images)
  - datasets/WebQA_{split}_image.json              (GT images for oracle)

Supports resuming: already-extracted files are skipped.
"""

import argparse
import base64
import json
import os
from io import BytesIO

from PIL import Image
from PIL import ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


def collect_image_ids(split: str) -> set:
    ids = set()

    # Only use FAISS index_to_id mapping (positive images = the retrieval corpus)
    # img_negFacts images are NOT indexed in FAISS and are never loaded by pipeline/oracle
    index_to_id_path = f"datasets/WebQA_{split}_image_index_to_id.json"
    if os.path.exists(index_to_id_path):
        with open(index_to_id_path) as f:
            mapping = json.load(f)
        ids.update(str(v) for v in mapping.values())
        print(f"  [{split}] index_to_id: {len(mapping)} entries")
    else:
        print(f"  [{split}] WARNING: {index_to_id_path} not found")

    return ids


def load_lineidx(lineidx_path: str) -> list:
    print(f"Loading lineidx from {lineidx_path} ...")
    with open(lineidx_path) as f:
        lineidx = [int(line.strip()) for line in f]
    print(f"  {len(lineidx)} entries in lineidx")
    return lineidx


def extract_images(image_ids: set, tsv_path: str, lineidx: list, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # Filter out already-extracted images
    todo = [iid for iid in image_ids if not os.path.exists(os.path.join(out_dir, f"{iid}.png"))]
    skipped = len(image_ids) - len(todo)
    print(f"Total needed: {len(image_ids)}, already done: {skipped}, to extract: {len(todo)}")

    errors = []
    with open(tsv_path, "r") as fp:
        for image_id in tqdm(todo, desc="Extracting images"):
            idx = int(image_id) % 10000000
            if idx >= len(lineidx):
                errors.append((image_id, f"lineidx out of range: {idx} >= {len(lineidx)}"))
                continue
            try:
                fp.seek(lineidx[idx])
                row = fp.readline().strip()
                if not row:
                    errors.append((image_id, "empty row in tsv"))
                    continue
                imgid, img_base64 = row.split("\t", 1)
                im = Image.open(BytesIO(base64.b64decode(img_base64)))
                out_path = os.path.join(out_dir, f"{image_id}.png")
                im.convert("RGB").save(out_path)
            except Exception as e:
                errors.append((image_id, str(e)))

    print(f"\nDone. Extracted {len(todo) - len(errors)} images.")
    if errors:
        print(f"Errors ({len(errors)}):")
        for iid, msg in errors[:20]:
            print(f"  {iid}: {msg}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tsv", type=str, required=True, help="Path to imgs.tsv"
    )
    parser.add_argument(
        "--lineidx", type=str, required=True, help="Path to imgs.lineidx"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "dev", "all"],
        help="Which split's images to extract",
    )
    parser.add_argument(
        "--out", type=str, default="datasets/val_image", help="Output directory"
    )
    args = parser.parse_args()

    splits = ["test", "dev"] if args.split == "all" else [args.split]

    print("Collecting image IDs ...")
    all_ids: set = set()
    for split in splits:
        ids = collect_image_ids(split)
        all_ids.update(ids)
        print(f"  Running total: {len(all_ids)}")

    lineidx = load_lineidx(args.lineidx)
    extract_images(all_ids, args.tsv, lineidx, args.out)


if __name__ == "__main__":
    main()
