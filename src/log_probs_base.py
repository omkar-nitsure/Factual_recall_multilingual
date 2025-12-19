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

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = "cuda:4"
torch.set_grad_enabled(False)

# LANGUAGE = ["hindi", "hi"]
LANGUAGE = ["bengali", "bn"]
ROOT_DIR = ".."
PROMPT_FILE_PATH = f"{ROOT_DIR}/data/prompts.json"
DATASET_TO_USE = "micala_cleaned"
DATASET_FOLDER_PATH = f"{ROOT_DIR}/data/{DATASET_TO_USE}/{LANGUAGE[0]}"
MODEL_TO_USE = "bloom"
INSTRUCTION = "LOST_IN_MULTI"
# INSTRUCTION = "NORMAL"
RESULTS_FOLDER_PATH = f"{ROOT_DIR}/plots/{MODEL_TO_USE}/{DATASET_TO_USE}/{LANGUAGE[0]}/base_lost_in_multi"
FIXED_SUBJECT_FOR_REL_PATCH = "Akhand Bharat"

assert INSTRUCTION in ["NORMAL", "LOST_IN_MULTI"], "INSTRUCTION TYPE NOT DEFINED"

# Load Model and Tokenizer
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
model = AutoModelForCausalLM.from_pretrained(MODEL_TO_NAME_MAPPING[MODEL_TO_USE]).to(device)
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

os.makedirs(RESULTS_FOLDER_PATH, exist_ok=True)

for rel_ in mapping.keys():
    print(f"Processing relation: {rel_}")
    
    data = []
    file_path = f"{DATASET_FOLDER_PATH}/{rel_}.json"
    
    p_f = []

    with open(file_path, "r") as file:
        for line in file:
            data.append(json.loads(line.strip()))
    q_tgt = []
    ans_tgt = []

    for i in range(len(data)):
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
                


    for layer in [1]:
        p = []

        for i in tqdm(range(len(data))):
            
            n = 1
            if type(ans_tgt[i]) == list:
                n = len(ans_tgt[i])
                
            # t_tgt = model.to_tokens(q_tgt[i]).to(device)
            t_tgt = tokenizer(q_tgt[i], return_tensors="pt").to(device)
                
            p_mod_max = -np.inf
                
            for j in range(n):
                # ans_token = model.to_tokens(q_tgt[i] + ans_tgt[i][j])[:,len(t_tgt[0]):].to(device)
                ans_token = tokenizer(q_tgt[i] + ans_tgt[i][j], return_tensors="pt").to(device)
                ans_token = ans_token["input_ids"][:, len(t_tgt["input_ids"][0]):]
                
                gen_toks = t_tgt
                gen_toks = gen_toks["input_ids"]
                
                p_mod = 0.0
                
                for tok_num in range(len(ans_token[0])):  
                    with torch.no_grad():
                        logits = model(gen_toks, return_dict=True).logits                  
                    
                    p_mod += np.log(F.softmax(logits[:, -1, :], dim=-1)[:,ans_token[:,tok_num]].item())
                    gen_toks = torch.cat([gen_toks, ans_token[:,tok_num].unsqueeze(0)], dim=1)
                    
                p_mod_max = max(p_mod, p_mod_max)
            p.append(p_mod_max)

        p_f.append(np.mean(p))

    np.save(f"{RESULTS_FOLDER_PATH}/{rel_}.npy", p_f)
