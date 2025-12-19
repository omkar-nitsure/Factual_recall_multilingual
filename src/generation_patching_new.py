import os
import torch
import json
from functools import partial
from tqdm import tqdm
import transformer_lens.utils as utils
import argparse
from utilities import *

def parse_args():
    parser = argparse.ArgumentParser(description="generation script for multilingual factual knowledge evaluation using Activation Patching.")
    
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run the model on.")
    parser.add_argument("--model_name", type=str, required=True, help="Model to be evaluated")
    parser.add_argument("--language", type=str, required=True, choices=["ar", "bg", "bn", "es", "fr", "he", "hi", "it", "ja", "ru", "uk", "zh"], help="Target language of dataset to be evaluated")
    parser.add_argument("--unlimited_tokens", action="store_true", help="To use unlimited tokens")
    parser.add_argument("--method", type=str, required=True, choices=["RP", "SP", "RP_SP", "en_TT_RP_SP"], help="Patching method to generate outputs from model")
    parser.add_argument("--fixed_subject_for_rel_patch", type=str, help="The fixed subject to (required if want to run RP with fixed subject, otherwise the corresponding english subject fromt the data will be used)")
    parser.add_argument("--rel_patch_layer", type=int, help="The layer to perform relation patching")
    parser.add_argument("--subj_patch_layer", type=int, help="The layer to perform subject patching")
    parser.add_argument("--kshot_for_subject_transliteration", type=int, help="Value of K in Kshot to perform transliteration of target language subject into english")
    parser.add_argument("--root_dir", type=str, default="..", help="Root directory which contains the data folder")
    parser.add_argument("--dataset_to_use", type=str, default="micala_cleaned", help="Name of the dataset folder")
    parser.add_argument("--instruction", type=str, default="LOST_IN_MULTI", choices=["NORMAL", "LOST_IN_MULTI"])
    parser.add_argument("--results_folder_name", type=str, required=True, help="Name of the result folder to save model generations")
    
    args = parser.parse_args()

    if "RP" in args.method and not args.rel_patch_layer: 
        parser.error(f"--rel_patch_layer is required when --method is set to {args.method}")
    if "SP" in args.method and not args.subj_patch_layer:
        parser.error(f"--subj_patch_layer is required when --method is {args.method}")
    if "en_TT" in args.method and not args.kshot_for_subject_transliteration:
        parser.error(f"--kshot_for_subject_transliteration is required when --method is {args.method}")
    if "en_TT" in args.method and "SP" in args.method and args.fixed_subject_for_rel_patch:
        parser.error(f"--fixed_subject_for_rel_patch cannot be provided for {args.method}") 
    if not "RP" in args.method and args.fixed_subject_for_rel_patch:
        parser.error(f"--fixed_subject_for_rel_patch cannot be provided for {args.method}")
    return args

def hook_fn(corrupted_residual_component, hook, pos, en_cache):
    corrupted_residual_component[:, pos, :] = en_cache[hook.name][:, -1, :]
    return corrupted_residual_component
    
if __name__ == "__main__":
    args = parse_args()
    set_env_and_seeds()
    DATASET_FOLDER_PATH = f"{args.root_dir}/data/{args.dataset_to_use}"
    RESULTS_FOLDER_PATH = f"{args.root_dir}/results/{args.model_name}/{args.dataset_to_use}/{args.language}/{args.results_folder_name}/"
    if args.rel_patch_layer and args.subj_patch_layer: RESULTS_FOLDER_PATH += f"{args.rel_patch_layer},{args.subj_patch_layer}"
    elif args.rel_patch_layer: RESULTS_FOLDER_PATH += f"{args.rel_patch_layer}"
    elif args.subj_patch_layer: RESULTS_FOLDER_PATH += f"{args.subj_patch_layer}"
    else:
        raise Exception("No rel patch and subj patch layers provided, hence the method is simple and this script is not to be used in that case")
    
    model, tokenizer = load_model_and_tokenizer(args.model_name, args.device, hooked=True)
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
                                                    language=args.language,
                                                    prompt=prompts[relation_mapping[relation]][args.language],
                                                    instruction=args.instruction,
                                                    tokenizer=tokenizer,
                                                    gender_mapping=genders[relation_mapping[relation]])
        patch_sample = None
        if args.fixed_subject_for_rel_patch:
            patch_sample = args.fixed_subject_for_rel_patch + prompts[relation_mapping[relation]]["en"]
            if args.instruction == "LOST_IN_MULTI":
                patch_sample += "\nThe answer is: "
            _, patch_cache_rel = model.run_with_cache(model.to_tokens(patch_sample).to(args.device))
        
        RESULTS_FILE_PATH = f"{RESULTS_FOLDER_PATH}/{relation}.json"
        if os.path.exists(RESULTS_FILE_PATH):
            print("Warning: File path exists, will be overwritten")
            os.remove(RESULTS_FILE_PATH)
            
        for i in tqdm(range(len(data))):
            d = {}
            d[f"{args.language}_prompt"] = tgt_questions[i]
            d[f"{args.language}_ans"] = data[i][args.language]["obj"]
            d[f"en_ans"] = data[i]['en']['obj']
            
            if args.instruction in ["LOST_IN_MULTI", "NORMAL"]:
                context_tokens = model.to_tokens(tgt_questions[i]).to(args.device)
                if "RP" in args.method: 
                    pos_to_rel_patch = len(context_tokens[0])-1
            
            if "SP" in args.method:
                context_subj_tokens = model.to_tokens(data[i][args.language]["subj"]).to(args.device)
                pos_to_subj_patch = len(context_subj_tokens[0])-1
                if args.method == "en_TT_RP_SP": 
                    patch_subj = transliterate_test_subject(data, 
                                                            id_=i,
                                                            language=args.language, 
                                                            kshot=args.kshot_for_subject_transliteration,
                                                            model=model)
                    patch_sample = get_translated_prompt(subj=patch_subj, 
                                                         tgt_prompt=tgt_questions[i],
                                                         language=args.language,
                                                         model=model)  
                else:
                    patch_subj = data[i]["en"]["subj"]
                patch_subj_tokens = model.to_tokens(patch_subj).to(args.device) 
                _, patch_cache_subj = model.run_with_cache(patch_subj_tokens)

            if "RP" in args.method and not args.fixed_subject_for_rel_patch:
                if args.method != "en_TT_RP_SP":
                    patch_sample = data[i]["en"]["subj"] + prompts[relation_mapping[relation]]["en"]
                if args.instruction == "LOST_IN_MULTI":
                    patch_sample += "\nThe answer is: "
                _, patch_cache_rel = model.run_with_cache(model.to_tokens(patch_sample).to(args.device))
            
            if patch_sample:
                d["patch_sample"] = patch_sample
            
            max_answer_tokens_ = max_answer_tokens
            if args.unlimited_tokens:
                max_answer_tokens_ += int(context_tokens.shape[1]*1.2)
            
            gen_tokens = context_tokens.clone()
            fwd_hooks = []
            if "RP" in args.method:
                rel_patch_hook_fn = partial(hook_fn, pos=pos_to_rel_patch, en_cache=patch_cache_rel)
                fwd_hooks.append((utils.get_act_name("resid_pre", args.rel_patch_layer), rel_patch_hook_fn))
            if "SP" in args.method:
                subj_patch_hook_fn = partial(hook_fn, pos=pos_to_subj_patch, en_cache=patch_cache_subj)
                fwd_hooks.append((utils.get_act_name("resid_pre", args.subj_patch_layer), subj_patch_hook_fn))
            for j in range(max_answer_tokens_):
                patched_logits = model.run_with_hooks(
                    gen_tokens,
                    fwd_hooks=fwd_hooks,
                    return_type="logits"
                )
                gen_tokens = torch.cat([gen_tokens, torch.argmax(patched_logits[:,-1,:], dim=1).unsqueeze(1)], dim=1)
            
            gen_tokens = gen_tokens[0, len(context_tokens[0]):]
            d["generation"] = model.to_string(gen_tokens)
            
            with open(RESULTS_FILE_PATH, "a", encoding="utf-8") as file:
                file.write(json.dumps(d, ensure_ascii=False) + "\n")
    