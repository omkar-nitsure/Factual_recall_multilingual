#!/bin/bash

# List of languages
# langs=("ar" "bg" "bn" "es" "fr" "he" "hi" "it" "ja" "ru" "uk" "zh")
langs=("ar" "bg" "bn" "es" "fr" "he" "it" "ja" "ru" "uk" "zh")

for lang in "${langs[@]}"; do
  echo "Running for language: $lang"
  python3 generation_patching_new.py \
    --device "cuda:7" \
    --model_name llama3 \
    --language "$lang" \
    --unlimited_tokens \
    --method en_TT_RP_SP \
    --rel_patch_layer 12 \
    --subj_patch_layer 8 \
    --kshot_for_subject_transliteration 2 \
    --instruction LOST_IN_MULTI \
    --results_folder_name en_TT_RP_SP_inst
done