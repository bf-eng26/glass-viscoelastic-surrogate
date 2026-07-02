# Glass Viscoelastic Surrogate Model

Surrogate machine-learning models for the temperature-dependent viscoelastic
relaxation modulus of soda-lime glass, trained on synthetic Prony-series +
WLF (Williams–Landel–Ferry) time-temperature-superposition data as a stand-in
for laser-glass-forming process simulation output.

## Motivation

Laser glass forming involves local softening and temperature-dependent
viscoelasticity. A full constitutive/FEM simulation is expensive to query
repeatedly (e.g. inside a process-control loop or an optimization). This
repo demonstrates a surrogate-modeling workflow: fit a fast ML model to
simulation data so that a digital-twin representation of material, process,
and product can be queried in real time.

## Key finding

Adding a **physics-informed feature** — reduced time
`log_t_red = log10(t) - log10(a_T(T))`, derived from the WLF shift factor —
cuts surrogate error roughly in half versus using raw `(T, log t)` features
alone. This confirms that time-temperature superposition is the dominant
physical structure in the data, and that encoding it explicitly is worth
more than adding model capacity.

| Model            | R²     | MAE (log₁₀ E, decades) |
|------------------|--------|-------------------------|
| GBT (raw features)     | 0.9992 | 0.0154 |
| GBT (physics features) | 0.9999 | 0.0075 |
| RF (physics features)  | 0.9999 | 0.0077 |
| GPR (physics features) | 0.9998 | 0.0090 |
| MLP (physics features) | 0.9997 | 0.0111 |

(MLP training has no fixed torch seed, so its MAE varies by a few percent
run to run — 0.010–0.011 across repeats. The qualitative conclusion, physics
features roughly halving MAE versus raw features, is stable.)

(GBT = gradient-boosted trees, RF = random forest, GPR = Gaussian process
regression with a Matérn + white-noise kernel, MLP = a small feed-forward
network with WLF-aware inputs.)

![Surrogate diagnostics](figures/viscoelastic_surrogate.png)

*Panel A:* master relaxation curve with WLF-shifted isotherms (ground truth).
*Panel B:* MAE comparison across the five architectures. *Panels C–D:* parity
plots for the two best models. *Panel E:* GBT isothermal predictions vs. the
analytic Prony truth.

## Repository layout

```
src/
  generate_dataset.py   synthetic Prony+WLF dataset generator (swap in real
                         simulation output here — keep the T_K/log_t_s/
                         log_t_red/log_E_Pa columns to reuse the rest as-is)
  train_surrogates.py   trains and compares the 5 surrogate models
  make_figure.py        reproduces figures/viscoelastic_surrogate.png
data/
  viscoelastic_dataset.csv   generated dataset (3000 samples)
  surrogate_summary.json    model comparison metrics
figures/
  viscoelastic_surrogate.png
```

## Reproducing

```bash
pip install -r requirements.txt
python src/generate_dataset.py
python src/train_surrogates.py
PYTHONPATH=src python src/make_figure.py
```

## Extending to real simulation data

Replace `generate_dataset.py`'s synthetic generator with your FEM/process
simulation exporter, producing a CSV with columns:
- `T_K` — local temperature [K]
- `log_t_s` — log₁₀ of process/loading time [s]
- `log_t_red` — log₁₀ of WLF-reduced time (if a shift model is available;
  otherwise engineer an equivalent physics-informed feature)
- `log_E_Pa` — log₁₀ of the target modulus [Pa]

`train_surrogates.py` and `make_figure.py` require no other changes.

## Caveats

- The dataset here is synthetic (8-arm Prony series, single WLF shift
  function) and does not include real laser-forming simulation output.
- The WLF form has a pole at `T = T_ref - C2`; the sampling window
  (740–1000 K) is chosen to stay clear of it. Any real data pipeline
  built on this template should apply the same guard.
