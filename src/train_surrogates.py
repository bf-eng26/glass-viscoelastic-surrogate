"""
Train and compare five surrogate architectures against the synthetic
Prony+WLF viscoelastic relaxation dataset:
  - Gradient Boosted Trees on raw features (T, log t)
  - Gradient Boosted Trees, Random Forest, Gaussian Process, and an MLP
    on physics-informed features (T, log t, log t_red), where
    log_t_red = log10(t) - log10(a_T(T)) encodes WLF time-temperature
    superposition explicitly.

Run from the repo root:  python src/train_surrogates.py
Requires data/viscoelastic_dataset.csv (see src/generate_dataset.py).
"""
import json
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
RANDOM_STATE = 42


class ViscoSurrogate(nn.Module):
    """Feed-forward MLP surrogate for log10(E) from (T, log t, log t_red)."""

    def __init__(self, n_in=3, hidden=(64, 128, 128, 64)):
        super().__init__()
        layers, in_dim = [], n_in
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.SiLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xte, epochs=250, lr=3e-3, batch_size=256):
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)

    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)
    model = ViscoSurrogate(n_in=Xtr.shape[1])
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return model(Xte_t).numpy()


def main():
    df = pd.read_csv("data/viscoelastic_dataset.csv")
    X_raw = df[["T_K", "log_t_s"]].values
    X_phy = df[["T_K", "log_t_s", "log_t_red"]].values
    y = df["log_E_Pa"].values

    X_tr_r, X_te_r, y_tr, y_te = train_test_split(X_raw, y, test_size=0.2, random_state=RANDOM_STATE)
    X_tr_p, X_te_p, _, _ = train_test_split(X_phy, y, test_size=0.2, random_state=RANDOM_STATE)

    sc_r, sc_p = StandardScaler().fit(X_tr_r), StandardScaler().fit(X_tr_p)
    sc_y = StandardScaler().fit(y_tr.reshape(-1, 1))

    Xtr_r_s, Xte_r_s = sc_r.transform(X_tr_r), sc_r.transform(X_te_r)
    Xtr_p_s, Xte_p_s = sc_p.transform(X_tr_p), sc_p.transform(X_te_p)
    ytr_s = sc_y.transform(y_tr.reshape(-1, 1)).ravel()

    def inv(p):
        return sc_y.inverse_transform(p.reshape(-1, 1)).ravel()

    results = {}

    gbt_r = GradientBoostingRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                       subsample=0.8, random_state=RANDOM_STATE)
    gbt_r.fit(Xtr_r_s, ytr_s)
    p = inv(gbt_r.predict(Xte_r_s))
    results["GBT (raw)"] = {"R2": r2_score(y_te, p), "MAE_log_E": mean_absolute_error(y_te, p)}

    gbt_p = GradientBoostingRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                       subsample=0.8, random_state=RANDOM_STATE)
    gbt_p.fit(Xtr_p_s, ytr_s)
    p = inv(gbt_p.predict(Xte_p_s))
    results["GBT (physics)"] = {"R2": r2_score(y_te, p), "MAE_log_E": mean_absolute_error(y_te, p)}

    rf = RandomForestRegressor(n_estimators=300, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(Xtr_p_s, ytr_s)
    p = inv(rf.predict(Xte_p_s))
    results["RF (physics)"] = {"R2": r2_score(y_te, p), "MAE_log_E": mean_absolute_error(y_te, p)}

    n_gp = 800
    idx = np.random.default_rng(0).choice(len(Xtr_p_s), n_gp, replace=False)
    kern = Matern(nu=2.5) + WhiteKernel(noise_level=0.01)
    gpr = GaussianProcessRegressor(kernel=kern, normalize_y=True, n_restarts_optimizer=3,
                                    random_state=RANDOM_STATE)
    gpr.fit(Xtr_p_s[idx], ytr_s[idx])
    p = inv(gpr.predict(Xte_p_s))
    results["GPR (physics)"] = {"R2": r2_score(y_te, p), "MAE_log_E": mean_absolute_error(y_te, p)}

    p_mlp = inv(train_mlp(Xtr_p_s, ytr_s, Xte_p_s))
    results["MLP (physics)"] = {"R2": r2_score(y_te, p_mlp), "MAE_log_E": mean_absolute_error(y_te, p_mlp)}

    print("=== Surrogate comparison ===")
    for k, v in results.items():
        print(f"  {k:22s}  R2={v['R2']:.4f}  MAE(log E)={v['MAE_log_E']:.4f} decades")

    with open("data/surrogate_summary.json", "w") as f:
        json.dump({"surrogate_results": results}, f, indent=2)


if __name__ == "__main__":
    main()
