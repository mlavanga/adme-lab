# Curated TDC ADMET Benchmark Group endpoints spanning A/D/M/E/T.
# task: "reg" | "clf"; metric: primary leaderboard metric; better: MPO-preferred direction.

ENDPOINTS = [
    {"name": "solubility_aqsoldb", "label": "Aqueous solubility (logS)", "cat": "Absorption",
     "task": "reg", "metric": "mae", "unit": "log mol/L", "better": "high"},
    {"name": "lipophilicity_astrazeneca", "label": "Lipophilicity (logD 7.4)", "cat": "Absorption",
     "task": "reg", "metric": "mae", "unit": "logD", "better": "mid"},
    {"name": "caco2_wang", "label": "Caco-2 permeability", "cat": "Absorption",
     "task": "reg", "metric": "mae", "unit": "log cm/s", "better": "high"},
    {"name": "hia_hou", "label": "Human intestinal absorption", "cat": "Absorption",
     "task": "clf", "metric": "auroc", "pos": "absorbed", "better": "high"},
    {"name": "bbb_martins", "label": "Blood–brain-barrier penetration", "cat": "Distribution",
     "task": "clf", "metric": "auroc", "pos": "penetrant", "better": "context"},
    {"name": "ppbr_az", "label": "Plasma protein binding", "cat": "Distribution",
     "task": "reg", "metric": "mae", "unit": "% bound", "better": "low"},
    {"name": "cyp3a4_veith", "label": "CYP3A4 inhibition", "cat": "Metabolism",
     "task": "clf", "metric": "auprc", "pos": "inhibitor", "better": "low"},
    {"name": "cyp2d6_veith", "label": "CYP2D6 inhibition", "cat": "Metabolism",
     "task": "clf", "metric": "auprc", "pos": "inhibitor", "better": "low"},
    {"name": "clearance_hepatocyte_az", "label": "Hepatocyte clearance", "cat": "Metabolism",
     "task": "reg", "metric": "spearman", "unit": "uL/min/10^6", "better": "low"},
    {"name": "herg", "label": "hERG blockade", "cat": "Toxicity",
     "task": "clf", "metric": "auroc", "pos": "blocker", "better": "low"},
    {"name": "ames", "label": "Ames mutagenicity", "cat": "Toxicity",
     "task": "clf", "metric": "auroc", "pos": "mutagenic", "better": "low"},
    {"name": "dili", "label": "Drug-induced liver injury", "cat": "Toxicity",
     "task": "clf", "metric": "auroc", "pos": "toxic", "better": "low"},
    {"name": "ld50_zhu", "label": "Acute toxicity (LD50)", "cat": "Toxicity",
     "task": "reg", "metric": "mae", "unit": "-log mol/kg", "better": "low"},
]

NAMES = [e["name"] for e in ENDPOINTS]
