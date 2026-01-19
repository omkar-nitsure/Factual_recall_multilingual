import json
import numpy as np
import pandas as pd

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

file = "subj_obj.xlsx"
file_en = "subj_obj_eng.xlsx"
file_hi = "subj_obj_hindi.xlsx"
file_bn = "subj_obj_bengali.xlsx"

data = pd.read_excel(file)
data_en = pd.read_excel(file_en)
data_hi = pd.read_excel(file_hi)
data_bn = pd.read_excel(file_bn)

# idx = list(data["qid"])
# print(idx[:10])
sub_files = {}

for i in range(len(list(mapping))):
    key = mapping[list(mapping)[i]]
    val = []
    sub_files[key] = val
    
# print(len(data_bn), len(data))
    
for i in range(len(data)):
    qid = data["qid"][i]
    subj_en = data_en["subj"][i].strip()
    obj_en = data_en["obj"][i].strip()
    subj_hi = data_hi["subj"][i].strip()
    obj_hi = data_hi["obj"][i].strip()
    subj_bn = data_bn["subj"][i].strip()
    obj_bn = data_bn["obj"][i].strip()
    
    sub_files[mapping[qid]].append({"en":{"subj":subj_en, "obj":obj_en}, "hi":{"subj":subj_hi, "obj":obj_hi}, "bn":{"subj":subj_bn, "obj":obj_bn}})
    
for i in range(len(sub_files)):
    key = list(sub_files)[i]
    val = sub_files[key]
    with open(key + ".json", "w", encoding="utf-8") as f:
        for v in val:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")