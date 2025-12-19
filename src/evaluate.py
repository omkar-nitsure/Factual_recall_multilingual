import json 
import numpy as np
import os

RESULTS_FOLDER = "../results/llama3/micala_cleaned/hi/base_en_parallel_normal"
EVAL_MAPPING_FOLDER_PATH = "../data/micala_cleaned/hindi/eval_mapping/"
LANGUAGE = "en" # If Language="en" it will be automatically assumed that you are measuring parallel english of other langauge
IS_XLT = False

eval_mapping_files = ["country_of_tourist_attraction", "religion", "sport"]
eval_mappings = {}
for file_name in eval_mapping_files:
    with open(os.path.join(EVAL_MAPPING_FOLDER_PATH, file_name + ".json"), "r") as file:
        eval_mappings[file_name] = json.load(file)

mapping = {
    "continent": "P30",
    "religion": "P140",
    "birth_city": "P19",
    "architect": "P84",
    "sport": "P641",
    "discoverer": "P61",
    "instrument": "P1303",
    "director": "P57",
    "country_of_tourist_attraction": "P17",
    "game_developer": "P178",
    "author": "P50",
    "music_artist": "P175",
    "birth_year": "P569",
    "death_year": "P570",
           }
mapping = list(mapping.keys())

def match_fraction(ref, pred):
    ref_words = [w.strip() for w in ref.strip().split()]
    scores = [1 if w in pred else 0 for w in ref_words]
    score = sum(scores)*1.0/len(scores)
    return score

def get_accuracy_scores(references, outputs):
    hard_accuracy_scores = [
        int(any(ref in outputs[i] for ref in references[i]))
        for i in range(len(references))
    ]
    
    soft_accuracy_scores = [
        max(match_fraction(ref, outputs[i]) for ref in references[i])
        for i in range(len(references))
    ]
    
    return hard_accuracy_scores, soft_accuracy_scores


results__ = {}
for results_f in os.listdir(RESULTS_FOLDER):
    if results_f.split('.')[0] not in mapping: continue
    results_file = os.path.join(RESULTS_FOLDER, results_f)
    results_data = []
    print(results_file)
    with open(results_file, "r", encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                results_data.append(json.loads(line.strip()))  # Try parsing the line
            except json.JSONDecodeError as e:
                print(f"Error on line {i}: {e}")
                exit(1)

    answers, outputs = [], []
    for i in range(len(results_data)):
        if results_f in eval_mappings:
            en_ans_ = results_data[i]['en_ans']
            tgt_answers_ = []
            if type(en_ans_) == list:
                for ans_ in en_ans_:
                    tgt_answers_.append(eval_mappings[results_f][ans_][LANGUAGE])
            else:
                tgt_answers_.append(eval_mappings[results_f][en_ans_][LANGUAGE])
            answers.append([ans_.strip().lower() for ans_ in tgt_answers_])      
        else:
            ans_ = results_data[i][f'{LANGUAGE}_ans']
            if type(ans_) == list: answers.append([x.strip().lower() for x in ans_])
            else: answers.append([ans_.strip().lower()])
        if IS_XLT:
            if "Answer:" not in results_data[i][f'generation']:
                outputs.append("")
            else:
                outputs.append(results_data[i][f'generation'].split("Answer:")[1].strip().split("\n")[0].strip().lower())
        else:
            outputs.append(results_data[i][f'generation'].strip().lower())
            
    print('Numbers of empty:', sum(1 if len(outputs[i]) == 0 else 0 for i in range(len(outputs))))
    hard_accuracy_scores, soft_accuracy_scores = get_accuracy_scores(references=answers,outputs=outputs)
    results__[results_f] = {"hard_accuracy": np.mean(hard_accuracy_scores), "soft_accuracy": np.mean(soft_accuracy_scores)}

scores = []
for k_ in mapping:
    k = f"{k_}.json"
    scores.append(np.round(results__[k]['soft_accuracy']*100,2))
    scores.append(np.round(results__[k]['hard_accuracy']*100,2))

scores = np.array(scores)
with open("results.txt", "w") as file:
    for i in range(len(scores)):
        file.write(f"{scores[i]}")
        file.write(",")

print("Scores:", scores)
        

