# %%
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.utils.data as data
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

# %%
device = "cuda:0" if torch.cuda.is_available() else "cpu"
# Set seed
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class Probe(nn.Module):
    def __init__(self, input_size, inter_size):
        super(Probe, self).__init__()
        self.fc1 = nn.Linear(input_size, inter_size, bias=False)
        self.fc2 = nn.Linear(inter_size, input_size, bias=False)
        
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# % Hyperparameters %
rels = ["birth_city", "birth_year", "death_year", "architect", "sport", "discoverer", "continent", "religion", "instrument", "director", "country_of_tourist_attraction", "game_developer", "author"]
exclude_rels = rels[1:]
NUM_LAYERS = 12
PROBE_INPUT_SIZE = 4096
PROBE_INTER_SIZE = 512
# PROBE_LANGUAGE = ["bengali", "bn"] # language_name, iso_code
PROBE_LANGUAGE = ["hindi", "hi"] # language_name, iso_code
BATCH_SIZE = 256
OPTIM_LR = 0.00001
NUM_EPOCHS = 100
PROBE_TYPE = "relation"

PROBE_TYPE = "_subj" if PROBE_TYPE == "subject" else ""

for EXCLUDE in exclude_rels:

    for i in [12]:
        torch.manual_seed(42)
        np.random.seed(42)

        p = Probe(PROBE_INPUT_SIZE, PROBE_INTER_SIZE).to(device)

        # %%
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
        folders = os.listdir(f"../activations/{PROBE_LANGUAGE[0]}")

        en = []
        target = []

        for fol in folders:
            if((fol in rels) and (fol != EXCLUDE)):
                os.makedirs(f"../probes/{PROBE_LANGUAGE[0]}/{EXCLUDE}", exist_ok=True)
                en.append(np.load(f"../activations/{PROBE_LANGUAGE[0]}/"+fol+f"/layer_{i}/en{PROBE_TYPE}.npy"))
                target.append(np.load(f"../activations/{PROBE_LANGUAGE[0]}/"+fol+f"/layer_{i}/{PROBE_LANGUAGE[1]}{PROBE_TYPE}.npy"))
                
        en = np.concatenate(en, axis=0)
        target = np.concatenate(target, axis=0)

        idx = np.random.permutation(len(en))
        en = en[idx]
        target = target[idx]
        en = torch.from_numpy(en).float().squeeze(1)
        target = torch.from_numpy(target).float().squeeze(1)

        dl = DataLoader(data.TensorDataset(target, en), batch_size=BATCH_SIZE, shuffle=True)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(p.parameters(), lr=OPTIM_LR)

        for epoch in range(NUM_EPOCHS):
            p.train()
            for target_batch, en_batch in dl:
                optimizer.zero_grad()
                en_batch = en_batch.to(device)
                target_batch = target_batch.to(device)
                output = p(target_batch)
                loss = criterion(output, en_batch)
                loss.backward()
                optimizer.step()
            print("Epoch:", epoch, "Loss:", loss.item())

        torch.save(p.state_dict(), f"../probes/{PROBE_LANGUAGE[0]}/{EXCLUDE}/probe{PROBE_TYPE}_{i}.pt")