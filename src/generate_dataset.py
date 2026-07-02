"""
Generate a synthetic Prony-series + WLF viscoelastic relaxation dataset
for soda-lime glass, as a stand-in for real laser-glass-forming simulation
output. Replace this generator with your FEM/simulation exporter and keep
the downstream columns (T_K, log_t_s, log_t_red, log_E_Pa) unchanged to
reuse the rest of the pipeline unmodified.
"""
import numpy as np
import pandas as pd

# ── Material parameters (soda-lime glass, literature-typical) ───────────────
E_inf = 0.30e9                                                       # Pa
E_i   = np.array([10.0, 8.0, 6.0, 4.0, 2.5, 1.5, 0.8, 0.4]) * 1e9    # Pa, 8 Prony arms
tau_i = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])    # s, at T_ref

T_ref = 823.0   # K
C1    = 8.86    # WLF constant
C2    = 101.6   # WLF constant, K  (WLF singularity at T = T_ref - C2 = 721.4 K)

# Forming temperature window: stay comfortably above the WLF singularity
T_MIN, T_MAX = 740.0, 1000.0      # K
LOG_T_MIN, LOG_T_MAX = -6.0, 2.0  # s  (1 microsecond .. 100 seconds)


def log10_aT(T, T_ref=T_ref, C1=C1, C2=C2):
    """WLF shift factor (log10 base)."""
    dT = T - T_ref
    return -C1 * dT / (C2 + dT)


def prony_modulus_log(log_t_red, E_inf=E_inf, E_i=E_i, tau_i=tau_i):
    """Prony series on a log10 reduced-time grid -> relaxation modulus E [Pa]."""
    t_red = 10.0 ** log_t_red
    exps = np.exp(-t_red[:, None] / tau_i[None, :])
    return E_inf + exps @ E_i


def generate_dataset(n=3000, seed=42, noise_sigma=0.02):
    rng = np.random.default_rng(seed)
    T_s = rng.uniform(T_MIN, T_MAX, n)
    log_t_s = rng.uniform(LOG_T_MIN, LOG_T_MAX, n)
    log_aT_s = log10_aT(T_s)
    log_t_red = log_t_s - log_aT_s

    E_true = prony_modulus_log(log_t_red)
    noise = rng.normal(0, noise_sigma, n)      # lognormal multiplicative noise
    E_obs = E_true * np.exp(noise)

    return pd.DataFrame({
        "T_K": T_s,
        "log_t_s": log_t_s,
        "log_aT": log_aT_s,
        "log_t_red": log_t_red,
        "E_Pa": E_obs,
        "log_E_Pa": np.log10(E_obs),
        "E_GPa": E_obs / 1e9,
    })


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/viscoelastic_dataset.csv", index=False)
    print(f"Wrote data/viscoelastic_dataset.csv  ({len(df)} rows)")
