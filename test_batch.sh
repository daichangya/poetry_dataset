#!/bin/bash
PROMPTS=(
  "请以'秋思'为主题,写一首七言绝句 /no_think"
  "请以'春雨'为主题,写一首五言绝句 /no_think"
  "请以'边塞'为主题,写一首七言律诗 /no_think"
  "帮我写一首关于孤独的五言绝句 /no_think"
  "请以'离别'为主题,写一首七言绝句 /no_think"
)

for p in "${PROMPTS[@]}"; do
  echo "===================="
  echo "PROMPT: $p"
  mlx_lm.generate \
    --model ./qwen3-1.7b-mlx \
    --adapter-path ./adapters_v5 \
    --prompt "$p" \
    --max-tokens 150
  echo ""
done
