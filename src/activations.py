import os
import torch
import json
import numpy as np
import torch.nn.functional as F
from functools import partial

from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

os.environ["WANDB_DISABLED"] = "true" 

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
torch.set_grad_enabled(False)
device = "cuda:5"

DATASET_TO_USE = "micala_parallel"
ROOT_DIR = ".."
LANGUAGE = ["hindi", "hi"]
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = HookedTransformer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", device=device)
PROMPT_FILE_PATH = f"{ROOT_DIR}/data/prompts.json"
folder = f"{ROOT_DIR}/data/{DATASET_TO_USE}/{LANGUAGE[0]}"
FIXED_SUBJECT = "Akhand Bharat"


mapping = {
    "P19":"birth_city",
    "P569":"birth_year",
    "P570":"death_year",
    "P84":"architect",
    "P641":"sport",
    "P61":"discoverer",
    "P30":"continent",
    "P140":"religion",
    "P1303":"instrument",
    "P57":"director",
    "P17":"country_of_tourist_attraction",
    "P178":"game_developer",
    "P50":"author",
    "P175":"music_artist"
}

with open(PROMPT_FILE_PATH, "r") as file:
    prompts = json.load(file)
    
def store_residual_component(
    corrupted_residual_component,
    hook,
    pos,
    clean_cache,
):
    return (corrupted_residual_component, clean_cache[hook.name][:, pos, :].detach().cpu().numpy(), corrupted_residual_component[:, pos, :].detach().cpu().numpy())

# %%
def hook_fn(corrupted_residual_component, hook, pos, clean_cache, clean_activation, corrupted_activation):
    residual, cl_a, co_a = store_residual_component(corrupted_residual_component, hook, pos, clean_cache)
    clean_activation.append(cl_a)
    corrupted_activation.append(co_a)
    return residual

# %%
map_keys = list(mapping.keys())

for key in map_keys:
    data = []
    with open(folder + "/" + mapping[key] + ".json", "r") as file:
        for line in file:
            data.append(json.loads(line.strip()))
    
    q_en = []
    q_en_fixed = []
    q_tgt = []

    for i in range(len(data)):
        q_en.append(data[i]['en']['subj'] + prompts[key]['en'])
        q_tgt.append(data[i][LANGUAGE[1]]['subj'] + prompts[key][LANGUAGE[1]])
        q_en_fixed.append(FIXED_SUBJECT + prompts[key]['en'])

    for layer in [12]:
        clean_activation = []
        corrupted_activation = []
        clean_activation_fixed = []
        t_en_fixed = model.to_tokens(q_en_fixed[i]).to(device)
        en_l_fixed, en_c_fixed = model.run_with_cache(t_en_fixed)
        clean_act_ = en_c_fixed[utils.get_act_name("resid_pre", layer)][:, -1, :].detach().cpu().numpy()
        for i in range(len(data)):
            t_en = model.to_tokens(q_en[i]).to(device)
            t_tgt = model.to_tokens(q_tgt[i]).to(device)
            en_l, en_c = model.run_with_cache(t_en)
        
            hook_fn = partial(hook_fn, pos=-1, clean_cache=en_c, clean_activation=clean_activation, corrupted_activation=corrupted_activation)
            
            clean_activation_fixed.append(clean_act_)
            patched_logits = model.run_with_hooks(
                t_tgt,
                fwd_hooks=[(utils.get_act_name("resid_pre", layer), hook_fn)],
                return_type="logits",
            )
        print(f"layer {layer + 1} done")
        
        clean_activation = np.array(clean_activation)
        corrupted_activation = np.array(corrupted_activation)
        clean_activation_fixed = np.array(clean_activation_fixed)

        os.makedirs(f"{ROOT_DIR}/activations/{LANGUAGE[0]}/{mapping[key]}/layer_{layer}", exist_ok=True)
        
        np.save(f"{ROOT_DIR}/activations/{LANGUAGE[0]}/{mapping[key]}/layer_{layer}/en.npy", clean_activation)
        np.save(f"{ROOT_DIR}/activations/{LANGUAGE[0]}/{mapping[key]}/layer_{layer}/{LANGUAGE[1]}.npy", corrupted_activation)
        np.save(f"{ROOT_DIR}/activations/{LANGUAGE[0]}/{mapping[key]}/layer_{layer}/en_fixed.npy", clean_activation_fixed)
