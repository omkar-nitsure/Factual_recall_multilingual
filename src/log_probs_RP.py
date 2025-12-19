import os
import torch
import json
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import matplotlib.pyplot as plt
from tqdm import tqdm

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

device = "cuda:4"
torch.set_grad_enabled(False)

LANGUAGE = ["bengali", "bn"]
# LANGUAGE = ["hindi", "hi"]
ROOT_DIR = ".."
PROMPT_FILE_PATH = f"{ROOT_DIR}/data/old_files/prompts.json"
DATASET_TO_USE = "micala_cleaned"
DATASET_FOLDER_PATH = f"{ROOT_DIR}/data/{DATASET_TO_USE}/{LANGUAGE[0]}"
MODEL_TO_USE = "bloom"
INSTRUCTION = "LOST_IN_MULTI"
# INSTRUCTION = "NORMAL"
RESULTS_FOLDER_PATH = f"{ROOT_DIR}/plots/{MODEL_TO_USE}/{DATASET_TO_USE}/{LANGUAGE[0]}/RP_lost_in_multi"
FIXED_SUBJECT_FOR_REL_PATCH = "Akhand Bharat"

assert INSTRUCTION in ["NORMAL", "LOST_IN_MULTI"], "INSTRUCTION TYPE NOT DEFINED"
MODEL_TO_NAME_MAPPING = {
    "llama3" : "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.2": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma2": "google/gemma-2-9b-it",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.1",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen14b": "Qwen/Qwen2.5-14B-Instruct",
    "phi3mini": "microsoft/Phi-3-mini-4k-instruct",
    "mgpt": "ai-forever/mGPT",
    "bloom": "bigscience/bloom-7b1"
}
if MODEL_TO_USE not in MODEL_TO_NAME_MAPPING: 
    raise ValueError("Model not supported. Choose from keys", list(MODEL_TO_NAME_MAPPING.keys()))
tokenizer = AutoTokenizer.from_pretrained(MODEL_TO_NAME_MAPPING[MODEL_TO_USE])
model = HookedTransformer.from_pretrained(MODEL_TO_NAME_MAPPING[MODEL_TO_USE], device=device)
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
    
    data = []
    file_path = f"{DATASET_FOLDER_PATH}/{rel_}.json"
    
    p_f = []

    with open(file_path, "r") as file:
        for line in file:
            data.append(json.loads(line.strip()))
    
    if INSTRUCTION == "NORMAL":
        q_en = FIXED_SUBJECT_FOR_REL_PATCH + prompts[mapping[rel_]]['en']
    elif INSTRUCTION == "LOST_IN_MULTI":
        q_en = FIXED_SUBJECT_FOR_REL_PATCH + prompts[mapping[rel_]]['en'] + "\nThe answer is: " 
    t_en = model.to_tokens(q_en).to(device)
    alt_l, alt_c = model.run_with_cache(t_en)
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
                


    for layer in range(model.cfg.n_layers):
        p = []

        for i in tqdm(range(len(data))):
            
            n = 1
            if type(ans_tgt[i]) == list:
                n = len(ans_tgt[i])
                
            t_tgt = model.to_tokens(q_tgt[i]).to(device)
                
            p_mod_max = -np.inf
                
            for j in range(n):
                ans_token = model.to_tokens(q_tgt[i] + ans_tgt[i][j])[:,len(t_tgt[0]):].to(device)
                pos_to_patch_rel = len(t_tgt[0]) - 1
                
                gen_toks = t_tgt.clone()
                p_mod = 0.0
                
                for tok_num in range(len(ans_token[0])):                    
                    hook_fn = partial(patch_residual_component, pos= pos_to_patch_rel, clean_cache=alt_c)
                    patched_logits = model.run_with_hooks(
                        gen_toks,
                        fwd_hooks=[(utils.get_act_name("resid_pre", layer), hook_fn)],
                        return_type="logits",
                    )
                    p_mod += np.log(F.softmax(patched_logits[:, -1, :], dim=-1)[:,ans_token[:,tok_num]].item())
                    gen_toks = torch.cat([gen_toks, ans_token[:,tok_num].unsqueeze(0)], dim=1)
                    
                p_mod_max = max(p_mod, p_mod_max)
            p.append(p_mod_max)

        p_f.append(np.mean(p))
    np.save(f"{RESULTS_FOLDER_PATH}/{rel_}.npy", p_f)
