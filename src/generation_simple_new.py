import os
import json
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm import tqdm
import argparse 
from utilities import *
    
def parse_args():
    parser = argparse.ArgumentParser(description="generation script for multilingual factual knowledge evaluation of Base Models.")
    
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run the model on.")
    parser.add_argument("--model_name", type=str, required=True, help="Model to be evaluated")
    parser.add_argument("--language", type=str, required=True, choices=["ar", "bg", "bn", "es", "fr", "he", "hi", "it", "ja", "ru", "uk", "zh"], help="Target language of dataset to be evaluated")
    parser.add_argument("--evaluate_parallel_english", action="store_true", help="if mentioned, this evaluates the parallel english dataset to the given language")
    parser.add_argument("--unlimited_tokens", action="store_true", help="To use unlimited tokens")
    parser.add_argument("--root_dir", type=str, default="..", help="Root directory which contains the data folder")
    parser.add_argument("--dataset_to_use", type=str, default="micala_cleaned", help="Name of the dataset folder")
    parser.add_argument("--instruction", type=str, default="LOST_IN_MULTI", choices=["NORMAL", "LOST_IN_MULTI"])
    parser.add_argument("--results_folder_name", type=str, required=True, help="Name of the result folder to save model generations")
    
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    set_env_and_seeds()
    DATASET_FOLDER_PATH = f"{args.root_dir}/data/{args.dataset_to_use}"
    RESULTS_FOLDER_PATH = f"{args.root_dir}/results/{args.model_name}/{args.dataset_to_use}/{args.language}/{args.results_folder_name}"
    
    model, tokenizer = load_model_and_tokenizer(args.model_name, args.device)
    model.eval()
    
    prompts = fetch_data(file_path=f"{args.root_dir}/data/prompt_dict.json", file_type="json")
    genders = fetch_data(file_path=f"{args.root_dir}/data/gender_dict.json", file_type="json")
    relation_mapping, language_mapping = fetch_mappings()

    os.makedirs(RESULTS_FOLDER_PATH, exist_ok=True)
    for relation in list(relation_mapping.keys()):
        print("Generating outputs for", relation)
        data_file_path = f"{DATASET_FOLDER_PATH}/{language_mapping[args.language]}/{relation}.json"
        data = fetch_data(data_file_path, "jsonl")
        tgt_questions, max_answer_tokens = prepare_data(data=data,
                                                        language=args.language if not args.evaluate_parallel_english else "en",
                                                        prompt=prompts[relation_mapping[relation]][args.language] if not args.evaluate_parallel_english else prompts[relation_mapping[relation]]["en"],
                                                        instruction=args.instruction,
                                                        tokenizer=tokenizer,
                                                        gender_mapping=genders[relation_mapping[relation]],)

        RESULTS_FILE_PATH = f"{RESULTS_FOLDER_PATH}/{relation}.json"
        if os.path.exists(RESULTS_FILE_PATH):
            print("Warning: File path exists, will be overwritten")
            os.remove(RESULTS_FILE_PATH)
        
        for i in tqdm(range(len(data))):
            d = {}
            d[f"prompt"] = tgt_questions[i]
            d[f'{args.language}_ans'] = data[i][args.language]["obj"]
            d['en_ans'] = data[i]['en']['obj']
            
            inputs = tokenizer(tgt_questions[i], return_tensors="pt").to(args.device)
            
            max_answer_tokens_ = max_answer_tokens
            if args.unlimited_tokens:
                max_answer_tokens_ += int(inputs['input_ids'].shape[1]*1.2)
                  
            d["generation"] = tokenizer.decode(model.generate(**inputs, max_new_tokens=max_answer_tokens_, temperature=0.01, do_sample=True)[0], skip_special_tokens=True)[len(tgt_questions[i]):]
                
            with open(RESULTS_FILE_PATH, "a", encoding="utf-8") as file:
                file.write(json.dumps(d, ensure_ascii=False) + "\n")
            