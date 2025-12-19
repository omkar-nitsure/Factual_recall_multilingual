import os
import torch
import json
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

os.environ["WANDB_DISABLED"] = "true" 
# os.environ["MASTER_PORT"] = str(np.random.randint(10000, 40000))
import transformer_lens
import transformer_lens.utils as utils
from transformer_lens.hook_points import (
    HookedRootModule,
    HookPoint,
)
from transformer_lens import HookedTransformer, HookedTransformerConfig, FactoredMatrix, ActivationCache

import transformer_lens.patching as patching

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = "cuda:1"
torch.set_grad_enabled(False)

# LANGUAGE = ["hindi", "hi"]
LANGUAGE = ["bengali", "bn"]
ROOT_DIR = ".."
PROMPT_FILE_PATH = f"{ROOT_DIR}/data/prompts.json"
DATASET_TO_USE = "micala_cleaned"
DATASET_FOLDER_PATH = f"{ROOT_DIR}/data/{DATASET_TO_USE}/{LANGUAGE[0]}"
MODEL_TO_USE = "llama3"
INSTRUCTION = "LOST_IN_MULTI"
# INSTRUCTION = "NORMAL"
OVERWRITE = "False" # By default its false, explicitly change to True to overwrite any previous saved npy files
RESULTS_FOLDER_PATH = f"{ROOT_DIR}/plots/{MODEL_TO_USE}/{DATASET_TO_USE}/{LANGUAGE[0]}/RP_SP_lost_in_multi"
FIXED_SUBJECT_FOR_REL_PATCH = "Akhand Bharat"


print(RESULTS_FOLDER_PATH)
assert INSTRUCTION in ["NORMAL", "LOST_IN_MULTI"], "INSTRUCTION TYPE NOT DEFINED"

if MODEL_TO_USE == "llama3":
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    model = HookedTransformer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", device=device)
elif MODEL_TO_USE == "gemma2":
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b-it")
    model = HookedTransformer.from_pretrained("gemma-2-9b-it", device=device)
else:
    raise ValueError("Model not supported")
model.eval()

eval_mapping_files = ["country_of_tourist_attraction", "religion", "sport"]
eval_mappings = {}
for file_name in eval_mapping_files:
    with open(os.path.join(f"{DATASET_FOLDER_PATH}/eval_mapping/", file_name + ".json"), "r") as file:
        eval_mappings[file_name] = json.load(file)

with open(PROMPT_FILE_PATH, "r") as file:
    prompts = json.load(file)

mapping = {"religion": "P140", 
           "birth_city": "P19",
           "birth_year": "P569",
           "death_year": "P570",
           "architect": "P84",
           "sport": "P641",
           "discoverer": "P61",
           "instrument": "P1303",
           "director": "P57",
           "country_of_tourist_attraction": "P17",
           "game_developer": "P178",
           "author": "P50",
           "music_artist": "P175",
           "continent": "P30",}
    
def patch_residual_component(
    corrupted_residual_component,
    hook,
    pos,
    clean_cache,
):
    corrupted_residual_component[:, pos, :] = clean_cache[hook.name][:, -1, :]
    return corrupted_residual_component

os.makedirs(RESULTS_FOLDER_PATH, exist_ok=True)

for rel_ in mapping.keys():
    print(f"Processing relation: {rel_}")
    relation_folder_path_to_save_results = f"{RESULTS_FOLDER_PATH}/{rel_}"
    os.makedirs(relation_folder_path_to_save_results, exist_ok=True)
    
    data = []
    file_path = f"{DATASET_FOLDER_PATH}/{rel_}.json"
    
    with open(file_path, "r") as file:
        for line in file:
            data.append(json.loads(line.strip()))
    
    if INSTRUCTION == "NORMAL":
        q_en = FIXED_SUBJECT_FOR_REL_PATCH + prompts[mapping[rel_]]['en']
    elif INSTRUCTION == "LOST_IN_MULTI":
        q_en = FIXED_SUBJECT_FOR_REL_PATCH + prompts[mapping[rel_]]['en'] + "\nThe answer is: " 
    t_en = model.to_tokens(q_en).to(device)
    _, rel_cache = model.run_with_cache(t_en)
    q_tgt = []
    ans_tgt = []

    for i in range(len(data)):
        if INSTRUCTION == "NORMAL":
            q_tgt.append(data[i][LANGUAGE[1]]['subj'] + prompts[mapping[rel_]][LANGUAGE[1]])
        elif INSTRUCTION == "LOST_IN_MULTI":
            q_tgt.append(data[i][LANGUAGE[1]]['subj'] + prompts[mapping[rel_]][LANGUAGE[1]] + "\nThe answer is: ")
        ans_d = []
        if rel_ in eval_mappings:
            if type(data[i]["en"]['obj']) == list:
                for en_ans_ in data[i]["en"]['obj']:
                    ans_d.extend(eval_mappings[rel_][en_ans_][LANGUAGE[1]])
            else:
                ans_d.extend(eval_mappings[rel_][data[i]["en"]['obj']][LANGUAGE[1]])
        else:
            if type(data[i][LANGUAGE[1]]['obj']) == list:
                ans_d.extend(data[i][LANGUAGE[1]]['obj'])
            else:
                ans_d.append(data[i][LANGUAGE[1]]['obj'])
                
        ans_tgt.append(ans_d)
                
    for rel_patch_layer in range(model.cfg.n_layers):
        for subj_patch_layer in range(model.cfg.n_layers):
            stime = time.time()
            print(f"Processing relation {rel_} for rel {rel_patch_layer}, subj {subj_patch_layer}")
            file_path_to_save_results = os.path.join(relation_folder_path_to_save_results, f"rel_{rel_patch_layer}_subj_{subj_patch_layer}.npy")
            if not OVERWRITE:
                if os.path.exists(file_path_to_save_results):
                    continue
                
            p = []
            for i in tqdm(range(len(data))):
                n = 1
                if type(ans_tgt[i]) == list:
                    n = len(ans_tgt[i])
                    
                t_tgt = model.to_tokens(q_tgt[i]).to(device)
                    
                p_mod_max = -np.inf
                    
                for j in range(n):
                    subj_tgt = model.to_tokens(data[i][LANGUAGE[1]]['subj']).to(device)
                    ans_token = model.to_tokens(q_tgt[i] + ans_tgt[i][j])[:,len(t_tgt[0]):].to(device)
                    pos_to_patch_subj = len(subj_tgt[0]) - 1
                    pos_to_patch_rel = len(t_tgt[0]) - 1
                    
                    _, subj_cache = model.run_with_cache(data[i]['en']['subj'])
                    
                    gen_toks = t_tgt.clone()
                    p_mod = 0.0
                    
                    for tok_num in range(len(ans_token[0])):                    
                        hook_fn_rel = partial(patch_residual_component, pos = pos_to_patch_rel, clean_cache = rel_cache)
                        hook_fn_subj = partial(patch_residual_component, pos = pos_to_patch_subj, clean_cache = subj_cache)
                        patched_logits = model.run_with_hooks(
                            gen_toks,
                            fwd_hooks=[(utils.get_act_name("resid_pre", rel_patch_layer), hook_fn_rel), (utils.get_act_name("resid_pre", subj_patch_layer), hook_fn_subj)],
                            return_type="logits",
                        )
                        p_mod += np.log(F.softmax(patched_logits[:, -1, :], dim=-1)[:,ans_token[:,tok_num]].item())
                        gen_toks = torch.cat([gen_toks, ans_token[:,tok_num].unsqueeze(0)], dim=1)
                        
                    p_mod_max = max(p_mod, p_mod_max)
                p.append(p_mod_max)

            p_f = np.mean(p)
            np.save(file_path_to_save_results, p_f)
            
            print(f"Time to generate results for {rel_patch_layer},{subj_patch_layer}: {time.time() - stime:.2f} seconds")