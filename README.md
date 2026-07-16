# adme-lab

A multi-endpoint **ADMET panel** trained on the **Therapeutics Data Commons ADMET Benchmark Group**
(scaffold splits). Each endpoint: RDKit **ECFP** → a small MLP → **ONNX**, with **split-conformal**
uncertainty (regression) and calibrated probabilities (classification), plus a similarity-based
**applicability-domain** reference. Feeds the in-browser `/adme-lab` panel on mlavanga.github.io.

## Run

```
conda env create -f environment.yml && conda activate adme
make install
make fetch      # one-time: pull TDC datasets to data/tdc_csv/ (needs PyTDC, heavy)
make run        # train all endpoints -> out/ (models + panel.json + ad.json + examples.json)
make test       # pytest
make web        # copy out/ artifacts into the website (SITE=... to override)
```

`make fetch` uses PyTDC only to export CSVs; training/export read those CSVs, so the core deps stay
light (RDKit, scikit-learn, skl2onnx, onnx).

## Endpoints

13 across A/D/M/E/T (see `src/adme_lab/endpoints.py`): solubility, lipophilicity, Caco-2, HIA,
BBB, plasma protein binding, CYP3A4/2D6 inhibition, hepatocyte clearance, hERG, Ames, DILI, LD50.

## Layout

- `endpoints.py` — endpoint config (task, metric, MPO direction).
- `features.py` — SMILES → 1024-bit Morgan ECFP (bit-identical in RDKit-JS).
- `fetch.py` — PyTDC → per-endpoint CSVs (one-time).
- `model.py` — MLP regressor / classifier (core ONNX ops, so it runs in onnxruntime-web).
- `conformal.py` — split-conformal interval half-width + coverage.
- `export.py` — skl2onnx export (+ zipmap-off for classifiers) + JSON.
- `__main__.py` — train/calibrate/evaluate each endpoint, build the AD reference, emit web assets.

## Metrics

Per-endpoint on the TDC scaffold-split test set (MAE / Spearman / AUROC / AUPRC), printed by
`make run` and shown on the site. ECFP + MLP are deliberately simple baselines; hard endpoints
(clearance, HIA) score low and are reported honestly. Reference bar: ADMET-AI (Chemprop D-MPNN).

## Reference model API (optional, T3)

`serve/modal_app.py` deploys **ADMET-AI** (Chemprop-RDKit D-MPNN, Swanson et al. 2024, MIT — the TDC
leaderboard reference) as a CPU API on Modal, to compare against the lightweight in-browser panel:

```
pip install modal && modal deploy serve/modal_app.py
# POST {"smiles": "..."} to the printed .modal.run/predict endpoint
```

Weights are baked into the image at build time; the container scales to zero when idle. The website
panel calls this endpoint to show a side-by-side `ref` prediction per endpoint.

## Note

Compact, reproducible ADMET demonstrator on open data — not a production model.
