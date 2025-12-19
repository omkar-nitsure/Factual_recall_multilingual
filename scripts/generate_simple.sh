#!/bin/bash

# List of languages
# langs=("ar" "bg" "bn" "es" "fr" "he" "hi" "it" "ja" "ru" "uk" "zh")
langs=("bn" "es" "fr" "he" "it" "ja" "ru" "uk" "zh")

for lang in "${langs[@]}"; do
  echo "Running for language: $lang"
  python3 generation_simple_new.py \
    --device "cuda:0" \
    --unlimited_tokens \
    --model_name llama3 \
    --language "$lang" \
    --instruction NORMAL \
    --results_folder_name base_normal
done
