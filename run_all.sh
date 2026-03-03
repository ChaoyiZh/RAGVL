#!/bin/bash
set -e

WORKSPACE="/data/chaoyiz/workspace/code/RagVL"
PYTHON_VISCOT="/home/chaoyiz/miniconda3/envs/viscot/bin/python"
PYTHON_QWEN3VL="/home/chaoyiz/miniconda3/envs/qwen3vl/bin/python"
PYTHONPATH_COMMON="${WORKSPACE}/utils:${WORKSPACE}/internvl_chat:${PYTHONPATH}"

cd "$WORKSPACE"

echo "============================================================"
echo " 1. Retrieval Evaluation (viscot env)"
echo "============================================================"

echo "[Retrieval] MMQA R@1"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" utils/indexing_faiss.py \
    --datasets MMQA --clip_type clip --topk 1

echo "[Retrieval] MMQA R@5"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" utils/indexing_faiss.py \
    --datasets MMQA --clip_type clip --topk 5

echo "[Retrieval] MMQA R@10"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" utils/indexing_faiss.py \
    --datasets MMQA --clip_type clip --topk 10

echo "[Retrieval] WebQA R@2"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" utils/indexing_faiss.py \
    --datasets WebQA --clip_type clip --topk 2

echo "[Retrieval] WebQA R@5"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" utils/indexing_faiss.py \
    --datasets WebQA --clip_type clip --topk 5

echo "[Retrieval] WebQA R@10"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" utils/indexing_faiss.py \
    --datasets WebQA --clip_type clip --topk 10

echo "============================================================"
echo " 2. InternVL2-2b Generation (viscot env)"
echo "============================================================"

echo "[InternVL2-2b] MMQA Oracle"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" mmqa_oracle.py \
    --series internvl2-2b --generator_model base --datasets test

echo "[InternVL2-2b] MMQA Pipeline (no reranker, clip_topk=1)"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" mmqa_pipeline.py \
    --series internvl2-2b --rerank_off \
    --generator_model base --clip_topk 1 --filter 0 --datasets test

echo "[InternVL2-2b] WebQA Oracle"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" webqa_oracle.py \
    --series internvl2-2b --generator_model base --datasets test

echo "[InternVL2-2b] WebQA Pipeline (no reranker, clip_topk=2)"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_VISCOT" webqa_pipeline.py \
    --series internvl2-2b --rerank_off \
    --generator_model base --clip_topk 2 --filter 0 --datasets test

echo "============================================================"
echo " 3. Qwen3VL-8b Generation (qwen3vl env)"
echo "============================================================"

echo "[Qwen3VL-8b] MMQA Oracle"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_QWEN3VL" mmqa_oracle.py \
    --series qwen3vl-8b --generator_model base --datasets test --llm_eval

echo "[Qwen3VL-8b] MMQA Pipeline (no reranker, clip_topk=1)"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_QWEN3VL" mmqa_pipeline.py \
    --series qwen3vl-8b --rerank_off \
    --generator_model base --clip_topk 1 --filter 0 --datasets test --llm_eval

echo "[Qwen3VL-8b] WebQA Oracle"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_QWEN3VL" webqa_oracle.py \
    --series qwen3vl-8b --generator_model base --datasets test --llm_eval

echo "[Qwen3VL-8b] WebQA Pipeline (no reranker, clip_topk=2)"
PYTHONPATH="$PYTHONPATH_COMMON" "$PYTHON_QWEN3VL" webqa_pipeline.py \
    --series qwen3vl-8b --rerank_off \
    --generator_model base --clip_topk 2 --filter 0 --datasets test --llm_eval

echo "============================================================"
echo " All experiments completed."
echo "============================================================"
