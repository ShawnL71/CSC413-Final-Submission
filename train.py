import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from model import VolLSTM, count_parameters, make_loaders
from target import TICKERS

HIDDEN_SIZE = 32
DENSE_SIZE = 16
DROPOUT = 0.0
LR = 1e-3
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 10
SEED = 0
RUNS_DIR = Path("results/runs")

#set random seed
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

#predict
@torch.no_grad() 
def predict(model: nn.Module, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, targs = [], []
    for X, y in loader: 
        preds.append(model(X)) #pred
        targs.append(y) #targ
    return torch.cat(preds).numpy(), torch.cat(targs).numpy() #concat 

#mean squared error
def mse(model: nn.Module, loader) -> float:
    preds, targs = predict(model, loader)
    return float(np.mean((preds - targs) ** 2)) #(y-y_hat)^2


def save_run(model: nn.Module, config: dict, history: list, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True) 
    torch.save(model.state_dict(), run_dir / "best.pt") #save bestt
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False) 
    with open(run_dir / "config.json", "w", encoding="utf-8") as f: 
        json.dump(config, f, indent=2)


def train(ticker: str, hidden_size: int = HIDDEN_SIZE, dense_size: int = DENSE_SIZE, dropout: float = DROPOUT,
          lr: float = LR, batch_size: int = BATCH_SIZE, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
          seed: int = SEED, run_name: str | None = None, save: bool = True) -> tuple[nn.Module, dict, list]:
    set_seed(seed)
    loaders, _ = make_loaders(ticker, batch_size=batch_size, seed=seed)
    model = VolLSTM(hidden_size=hidden_size, dense_size=dense_size, dropout=dropout)
    our_optimizer = torch.optim.Adam(model.parameters(), lr=lr) #adam optimizer
    loss_fn = nn.MSELoss()

    history = []
    #preset vals
    top_val, best_epoc, top_state, time_waitd = float("inf"), 0, None, 0
    for epoch in range(1, max_epochs + 1): #train max epochs
        model.train()
        #train
        for X, y in loaders["train"]:
            our_optimizer.zero_grad()
            our_loss = loss_fn(model(X), y)
            our_loss.backward()
            our_optimizer.step()

        train_loss = mse(model, loaders["train"]) #update train loss
        val_loss = mse(model, loaders["val"]) #update val loss
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss}) #update history

        if val_loss < top_val: #update top val
            top_val, best_epoc, time_waitd = val_loss, epoch, 0
            top_state = {} #upd state
            for name, weights in model.state_dict().items(): 
                top_state[name] = weights.detach().clone() 
        else:
            time_waitd += 1
            if time_waitd >= patience: #break if too long
                break

    model.load_state_dict(top_state)

    config = {
        "hidden_size": hidden_size, "dropout": dropout, "lr": lr, "batch_size": batch_size,
        "seed": seed, "parameters": count_parameters(model)["total"], "best_epoch": best_epoc,
        "best_val_mse": top_val, "train_mse_at_best": history[best_epoc - 1]["train_mse"],
    }

    if save:
        name = run_name or f"{ticker}_h{hidden_size}_lr{lr:g}_bs{batch_size}_do{dropout:g}_s{seed}"
        run_dir = RUNS_DIR / name
        save_run(model, config, history, run_dir)
        config["run_dir"] = str(run_dir)

    return model, config, history

def main() -> None:
    for ticker in TICKERS:
        _, config, _ = train(ticker)
        print(f"{ticker} trained successfully: best epoch {config['best_epoch']}, "
              f"val MSE {config['best_val_mse']:.5f}")


if __name__ == "__main__":
    main()
