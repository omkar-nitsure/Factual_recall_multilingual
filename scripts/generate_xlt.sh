#!/bin/bash

# List of languages
# langs=("ar" "bg" "bn" "es" "fr" "he" "hi" "it" "ja" "ru" "uk" "zh")
langs=("ar" "bg" "bn" "es" "fr" "he" "it" "ja" "ru" "uk" "zh")

for lang in "${langs[@]}"; do
  echo "Running for language: $lang"
  python3 generation_xlt_new.py \
    --device "cuda:4" \
    --model_name llama3 \
    --language "$lang" \
    --results_folder_name xlt_2shot
done