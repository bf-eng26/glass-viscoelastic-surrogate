"""
Reproduce figures/viscoelastic_surrogate.png: master relaxation curve,
surrogate accuracy comparison, parity plots, and isothermal predictions.

Run after src/train_surrogates.py has populated data/surrogate_summary.json
(this script retrains GBT/MLP internally for the parity/isotherm panels,
so it is self-contained given data/viscoelastic_dataset.csv).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from generate_dataset import log10_aT, prony_modulus_log
from train_surrogates import train_mlp

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
})


def main():
    df = pd.read_csv("data/viscoelastic_dataset.csv")
    with open("data/surrogate_summary.json") as f:
        results = json.load(f)["surrogate_results"]

    X_phy = df[["T_K", "log_t_s", "log_t_red"]].values
    y = df["log_E_Pa"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X_phy, y, test_size=0.2, random_state=42)
    sc_p = StandardScaler().fit(X_tr)
    sc_y = StandardScaler().fit(y_tr.reshape(-1, 1))
    Xtr_s, Xte_s = sc_p.transform(X_tr), sc_p.transform(X_te)
    ytr_s = sc_y.transform(y_tr.reshape(-1, 1)).ravel()

    def inv(p):
        return sc_y.inverse_transform(p.reshape(-1, 1)).ravel()

    gbt = GradientBoostingRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                     subsample=0.8, random_state=42)
    gbt.fit(Xtr_s, ytr_s)
    p_gbt = inv(gbt.predict(Xte_s))
    p_mlp = inv(train_mlp(Xtr_s, ytr_s, Xte_s))

    T_plot = np.array([750, 800, 850, 900, 950])
    cmap, norm = plt.cm.plasma, Normalize(vmin=750, vmax=950)
    colors = [cmap(norm(T)) for T in T_plot]
    log_t_fine = np.linspace(-6, 2, 400)
    log_tr_grid = np.linspace(-20, 8, 500)
    E_master = prony_modulus_log(log_tr_grid) / 1e9

    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38)
    ax0, ax1 = fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2])
    ax2, ax3, ax4 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])

    ax0.plot(log_tr_grid, np.log10(E_master), color="#333333", lw=1.8, label="Master curve (Prony)")
    for T, c in zip(T_plot, colors):
        log_tr_iso = log_t_fine - log10_aT(T)
        ax0.plot(log_tr_iso, np.log10(prony_modulus_log(log_tr_iso) / 1e9), color=c, lw=1.2, alpha=0.8)
    ax0.set_xlabel("log10(reduced time t/aT)  [s]"); ax0.set_ylabel("log10(E / GPa)")
    ax0.set_title("Master relaxation curve with WLF-shifted isotherms (Prony ground truth)")
    sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    fig.colorbar(sm, ax=ax0, pad=0.02, fraction=0.04).set_label("T [K]", fontsize=8)
    ax0.legend(handles=[Line2D([0], [0], color="#333333", lw=1.8, label="Master curve (Prony)"),
                        Line2D([0], [0], color=cmap(norm(850)), lw=1.2, label="Isotherms (WLF shift)")],
               fontsize=7, loc="lower left")

    names = list(results.keys())
    mae = [results[k]["MAE_log_E"] for k in names]
    short = ["GBT\n(raw)", "GBT\n(phys)", "RF\n(phys)", "GPR\n(phys)", "MLP\n(phys)"]
    bar_colors = ["#aec7e8", "#1f77b4", "#e8a838", "#ff7f0e", "#2ca02c"]
    bars = ax1.bar(short, mae, color=bar_colors, edgecolor="#333333", lw=0.5)
    ax1.set_ylabel("MAE log10(E) [decades]"); ax1.set_title("Surrogate accuracy")
    ax1.margins(y=0.2)
    for bar, v in zip(bars, mae):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0003, f"{v:.4f}",
                  ha="center", va="bottom", fontsize=7)

    def parity(ax, yt, yp, title, color):
        lo, hi = min(yt.min(), yp.min()) - 0.1, max(yt.max(), yp.max()) + 0.1
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.scatter(yt, yp, s=4, alpha=0.3, color=color, rasterized=True)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("True log10(E/GPa)"); ax.set_ylabel("Predicted log10(E/GPa)")
        ax.set_title(title)
        ax.text(0.05, 0.93, f"$R^2 = {r2_score(yt, yp):.4f}$", transform=ax.transAxes, fontsize=8)

    parity(ax2, y_te - np.log10(1e9), p_gbt - np.log10(1e9), "GBT (physics features)", "#1f77b4")
    parity(ax3, y_te - np.log10(1e9), p_mlp - np.log10(1e9), "MLP (physics features)", "#2ca02c")

    log_t_vis = np.linspace(-6, 2, 200)
    for T, c in zip(T_plot, colors):
        log_tr = log_t_vis - log10_aT(T)
        X_iso = sc_p.transform(np.column_stack([np.full(200, T), log_t_vis, log_tr]))
        pred = inv(gbt.predict(X_iso))
        ax4.plot(log_t_vis, pred - np.log10(1e9), color=c, lw=1.5)
        ax4.plot(log_t_vis, np.log10(prony_modulus_log(log_tr) / 1e9), color=c, lw=0.8, ls="--", alpha=0.6)
    ax4.set_xlabel("log10(t) [s]"); ax4.set_ylabel("log10(E / GPa)")
    ax4.set_title("GBT isothermal predictions vs. truth")
    ax4.legend(handles=[Line2D([0], [0], color="#333333", lw=1.5, label="GBT predict"),
                        Line2D([0], [0], color="#333333", lw=0.8, ls="--", label="Prony truth")],
               fontsize=7, loc="upper right")
    sm2 = ScalarMappable(cmap=cmap, norm=norm); sm2.set_array([])
    fig.colorbar(sm2, ax=ax4, pad=0.02, fraction=0.06).set_label("T [K]", fontsize=7)

    fig.savefig("figures/viscoelastic_surrogate.png", bbox_inches="tight")
    print("Wrote figures/viscoelastic_surrogate.png")


if __name__ == "__main__":
    main()
