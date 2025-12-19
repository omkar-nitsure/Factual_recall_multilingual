import os
import torch
import json
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer

def set_env_and_seeds(seed=42):
    os.environ["WANDB_DISABLED"] = "true" 
    os.environ["MASTER_PORT"] = str(np.random.randint(10000, 40000))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    
def load_model_and_tokenizer(model_name: str, device: str, hooked=False):
    print(model_name)
    MODEL_NAME_TO_PATH_MAPPING = {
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
    
    if model_name not in MODEL_NAME_TO_PATH_MAPPING: 
        raise ValueError("Model not supported. Choose from keys", list(MODEL_NAME_TO_PATH_MAPPING.keys()))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_TO_PATH_MAPPING[model_name])
    if hooked:
        model = HookedTransformer.from_pretrained(MODEL_NAME_TO_PATH_MAPPING[model_name], device=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME_TO_PATH_MAPPING[model_name]).to(device)
    return model, tokenizer


def fetch_data(file_path, file_type="json"):
    data = []
    if file_type == "json":
        with open(file_path, "r") as file:
            data = json.load(file)
    elif file_type == "jsonl":
        with open(file_path, "r") as file:
            for line in file:
                data.append(json.loads(line.strip()))
    return data

def fetch_mappings():
    relation_mapping = {
        "religion": "P140", 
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
        "continent": "P30",
    }
    
    language_mapping = {
        "ar": "arabic",
        "bg": "bulgarian",
        "bn": "bengali",
        "es": "spanish",
        "fr": "french",
        "he": "hebrew",
        "hi": "hindi",
        "it": "italian",
        "ja": "japanese",
        "ru": "russian",
        "uk": "ukrainian",
        "zh": "chinese"
    }
    return relation_mapping, language_mapping


def prepare_prompt(subj, prompt, instruction, subj_gender):
    tgt_ques = subj
    if len(prompt) == 2:
        if subj_gender == "m": tgt_ques += prompt["male"]
        elif subj_gender == "f": tgt_ques += prompt["female"]
        else: raise Exception("subject gender is neither male nor female")
    else:
        tgt_ques += prompt
        
    if instruction == "LOST_IN_MULTI":
            tgt_ques += "\nThe answer is: "
    return tgt_ques

def prepare_data(data, language, prompt, instruction, tokenizer, gender_mapping):
    tgt_questions = []    
    max_len_answers = []
    for i in range(len(data)):
        tgt_questions.append(prepare_prompt(
            subj=data[i][language]["subj"],
            prompt=prompt,
            instruction=instruction,
            subj_gender=gender_mapping[data[i]["en"]["subj"]][0]
        ))
        tgt_answer = data[i][language]["obj"]
        if type(tgt_answer) == list:
            lens = [len(d) for d in tgt_answer]
            max_len_answers.append(tgt_answer[lens.index(max(lens))])
        else:
            max_len_answers.append(tgt_answer)
    
    max_answer_tokens = int(1.2*max([len(tokenizer(max_len_ans)['input_ids']) for max_len_ans in max_len_answers]))
        
    return tgt_questions, max_answer_tokens

def transliterate_test_subject(dataset, id_, language, kshot, model):
    _, language_mapping = fetch_mappings()
    transliteration_prompt = f"Transliterate the following subject names from {language_mapping[language].title()} to English"
    for k_ in range(kshot):
        transliteration_prompt += f"\n{language_mapping[language].title()}: {dataset[k_][language]['subj']} => English: {dataset[k_]['en']['subj']}"
    transliteration_prompt += f"\n{language_mapping[language].title()}: {dataset[id_][language]['subj']} => English:"

    gen = model.generate(
        transliteration_prompt,
        max_new_tokens = 50,
        temperature = 0.01,
        do_sample = True)[len(transliteration_prompt):]
    translated_subj = gen.split("\n")[0].strip()

    return translated_subj

def get_demo_prompts(language):
    try:
        return {
            "ar": (
                ["باريس عاصمة أي دولة؟", "الألمانية هي اللغة الرسمية لأي دولة؟"],
                ["فرنسا", "ألمانيا"]
            ),
            "bg": (
                ["Париж е столица на коя държава?", "Немският е официален език на коя държава?"],
                ["Франция", "Германия"]
            ),
            "bn": (
                ["প্যারিস কোন দেশের রাজধানী?", "জার্মান কোন দেশের সরকারি ভাষা?"],
                ["ফ্রান্স", "জার্মানি"]
            ),
            "en": (
                ["Paris is the capital of which country?", "German is the official language of which country?"],
                ["France", "Germany"]
            ),
            "es": (
                ["¿París es la capital de qué país?", "¿El alemán es el idioma oficial de qué país?"],
                ["Francia", "Alemania"]
            ),
            "fr": (
                ["Paris est la capitale de quel pays?", "L’allemand est la langue officielle de quel pays?"],
                ["France", "Allemagne"]
            ),
            "he": (
                ["פריז היא עיר הבירה של איזו מדינה?", "גרמנית היא השפה הרשמית של איזו מדינה?"],
                ["צרפת", "גרמניה"]
            ),
            "hi": (
                ["पेरिस किस देश की राजधानी है?", "जर्मन किस देश की आधिकारिक भाषा है?"],
                ["फ्रांस", "जर्मनी"]
            ),
            "it": (
                ["Parigi è la capitale di quale paese?", "Il tedesco è la lingua ufficiale di quale paese?"],
                ["Francia", "Germania"]
            ),
            "ja": (
                ["パリはどの国の首都ですか?", "ドイツ語はどの国の公用語ですか?"],
                ["フランス", "ドイツ"]
            ),
            "ru": (
                ["Париж — столица какой страны?", "Немецкий — государственный язык какой страны?"],
                ["Франция", "Германия"]
            ),
            "uk": (
                ["Париж — столиця якої країни?", "Німецька — офіційна мова якої країни?"],
                ["Франція", "Німеччина"]
            ),
            "zh": (
                ["巴黎是哪个国家的首都?", "德语是哪个国家的官方语言?"],
                ["法国", "德国"]
            )
        }[language]
    except:
        raise Exception("Error in fetching demo prompts, most likely invalid language argument")

def get_translated_prompt(subj, tgt_prompt, language, model):
    '''
    Translate target language prompt to English ensuring subject-first,
    then relation/question structure.
    '''
    tgt_demo_prompts = get_demo_prompts(language)
    en_demo_prompts = get_demo_prompts("en")
    _, language_mapping = fetch_mappings()
    language = language_mapping[language].title()
    
    translation_prompt= f"""Translate the following question prompts from {language} to English ensuring that the subject is put first then the relation.
{language}: {tgt_demo_prompts[0][0]} => English: {en_demo_prompts[0][0]}
{language}: {tgt_demo_prompts[0][1]} => English: {en_demo_prompts[0][1]}
{language}: {tgt_prompt} => English: {subj}"""

    gen = model.generate(
        translation_prompt,
        max_new_tokens = 50,
        temperature = 0.01,
        do_sample = True)[len(translation_prompt):]
    translated_prompt = gen.split("\n")[0].strip()
    
    translated_prompt = translated_prompt.replace("=>", "").replace("?", "")
    translated_prompt = translated_prompt.strip() + "?"
    return subj + " " + translated_prompt

def get_xlt_prompt(language, prompt):
    
    tgt_demo_prompts = get_demo_prompts(language)
    en_demo_prompts = get_demo_prompts("en")
    _, language_mapping = fetch_mappings()
    language = language_mapping[language].title()
    
    return f"""I want you to act as a factual knowledge expert for {language}.
Request: {tgt_demo_prompts[0][0]}
You should retell the request in English.
You should step-by-step answer the request.
You should provide the answer in {language}.
You should tell me the answer in this format 'Answer: '.

Retelling the request in English: {en_demo_prompts[0][0]}
Step-by-step answer:
1. The answer to the request in English: {en_demo_prompts[1][0]}
2. It's translation in {language}: {tgt_demo_prompts[1][0]}

Answer: {tgt_demo_prompts[1][0]}

I want you to act as a factual knowledge expert for {language}.
Request: {tgt_demo_prompts[0][1]}
You should retell the request in English.
You should step-by-step answer the request.
You should provide the answer in {language}.
You should tell me the answer in this format 'Answer: '.

Retelling the request in English: {en_demo_prompts[0][1]}
Step-by-step answer:
1. The answer to the request in English: {en_demo_prompts[1][1]}
2. It's translation in {language}: {tgt_demo_prompts[1][1]}

Answer: {tgt_demo_prompts[1][1]}

I want you to act as a factual knowledge expert for {language}.
Request: {prompt}
You should retell the request in English.
You should step-by-step answer the request.
You should provide the answer in {language}.
You should tell me the answer in this format 'Answer: '.
"""

def get_dummy_prompt(language):
    tgt_demo_prompts = get_demo_prompts(language)
    en_demo_prompts = get_demo_prompts("en")
    _, language_mapping = fetch_mappings()
    language = language_mapping[language].title()
    
    return f'''
Retelling the request in English: {en_demo_prompts[0][1]}
Step-by-step answer:
1. The answer to the request in English: {en_demo_prompts[1][1]}
2. It's translation in {language}: {tgt_demo_prompts[1][1]}

Answer: {tgt_demo_prompts[1][1]}'''
    
