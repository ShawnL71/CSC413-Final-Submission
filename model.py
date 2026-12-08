from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from features import FEATURES

SPLIT_DIR = Path("data/splits")
SPLITS = ["train", "val", "test"]
TARGET_SCALE = 100.0

# LSTM model
class VolLSTM(nn.Module):
    def __init__(self, n_features: int = len(FEATURES), hidden_size: int = 32,
                 dense_size: int = 16, dropout: float = 0.0): #h=32, d=16, d=1
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        #fully connected layers
        self.fc1 = nn.Linear(hidden_size, dense_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_size, 1)
        self.softplus = nn.Softplus()
    #forward pass
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x) 
        h = self.dropout(h_n[-1]) #last hidden 
        return self.softplus(self.fc2(self.relu(self.fc1(h)))).squeeze(-1) #squeeze


#count the parameters
def count_parameters(model: nn.Module) -> dict:
    counts = {}
    for name_mod, module in model.named_children():
        trainables = 0
        for para in module.parameters():
            if para.requires_grad:
                trainables += para.numel() #number of elements
        if trainables > 0:
            counts[name_mod] = trainables
    counts["total"] = sum(counts.values()) 
    return counts

#load the split
def load_split(ticker: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_dat = np.load(SPLIT_DIR / f"{ticker}_{split}.npz", allow_pickle=True) 
    return out_dat["X"], out_dat["y"], out_dat["dates"]

#make loaders
def make_loaders(ticker: str, batch_size: int = 32, target_scale: float = TARGET_SCALE,
                 seed: int = 0) -> tuple[dict, dict]:
    splt_loaders, dates = {}, {}
    for split in SPLITS:
        X, y, split_dates = load_split(ticker, split)
        #create dat 
        dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y * target_scale).float())
        #shuffle
        if split == "train":
            shuffle = True
        else:
            shuffle = False
        
        if shuffle:
            generator = torch.Generator().manual_seed(seed)
        else:
            generator = None
        #create loader
        splt_loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
        dates[split] = split_dates
    return splt_loaders, dates


def main() -> None:
    counts = count_parameters(VolLSTM())
    print(f"VolLSTM parameters: {counts}")


if __name__ == "__main__":
    main()
