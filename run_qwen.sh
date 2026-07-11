#!/bin/bash
# ================================================================
# Qwen3.5-4B 诗词模型一键运行脚本
# ================================================================
# 用法:
#   bash run_qwen.sh prepare    # 准备数据
#   bash run_qwen.sh train      # 训练模型
#   bash run_qwen.sh chat       # 交互生成
#   bash run_qwen.sh all        # 全流程
# ================================================================

set -e
cd "$(dirname "$0")"

CONDA_ENV="poetry"
PYTHON="/Users/changyadai/anaconda3/envs/${CONDA_ENV}/bin/python"

check_env() {
    if ! $PYTHON -c "import mlx_lm" 2>/dev/null; then
        echo "错误: mlx_lm 未安装，请先安装:"
        echo "  conda activate ${CONDA_ENV}"
        echo "  pip install mlx-lm"
        exit 1
    fi
    echo "✓ 环境检查通过"
}

do_prepare() {
    echo "=========================================="
    echo "  步骤 1: 准备微调数据"
    echo "=========================================="
    $PYTHON qwen_data_prep.py
    echo ""
    echo "✓ 数据准备完成"
}

do_train() {
    echo "=========================================="
    echo "  步骤 2: LoRA 微调"
    echo "=========================================="
    if [ ! -f "data/qwen/train.jsonl" ]; then
        echo "错误: 训练数据不存在，请先运行: bash run_qwen.sh prepare"
        exit 1
    fi
    echo "开始训练... (预计 1-2 小时，取决于数据量)"
    echo ""
    $PYTHON qwen_lora_train.py "$@"
    echo ""
    echo "✓ 训练完成"
}

do_chat() {
    echo "=========================================="
    echo "  步骤 3: 诗词生成 & 交互对话"
    echo "=========================================="
    $PYTHON qwen_generate.py "$@"
}

case "${1:-}" in
    prepare)
        check_env
        do_prepare
        ;;
    train)
        check_env
        shift
        do_train "$@"
        ;;
    chat)
        check_env
        shift
        do_chat "$@"
        ;;
    all)
        check_env
        do_prepare
        do_train --iters 2000 --batch-size 2
        do_chat
        ;;
    *)
        echo "用法: bash run_qwen.sh {prepare|train|chat|all}"
        echo ""
        echo "  prepare  - 准备微调数据 (JSONL -> ChatML)"
        echo "  train    - LoRA 微调 Qwen3.5-4B"
        echo "  chat     - 交互式诗词生成"
        echo "  all      - 一键全流程"
        echo ""
        echo "训练示例:"
        echo "  bash run_qwen.sh train --iters 3000 --batch-size 4"
        echo "  bash run_qwen.sh train --resume checkpoints/qwen_lora/adapters.safetensors"
        echo ""
        echo "生成示例:"
        echo "  bash run_qwen.sh chat"
        echo "  bash run_qwen.sh chat --prompt '写一首关于春天的诗'"
        echo "  bash run_qwen.sh chat --no-lora"
        exit 1
        ;;
esac
