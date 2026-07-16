# Serves ADMET-AI (Chemprop-RDKit D-MPNN, Swanson et al. 2024, MIT) as a CPU API on Modal.
# The reference model, deployed to compare against the lightweight in-browser panel.
# Deploy: modal deploy serve/modal_app.py   (weights are baked into the image at build time)
import modal


def _cache_weights():
    from admet_ai import ADMETModel
    ADMETModel()  # instantiate once so weights are baked into the image layer


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("admet-ai", "fastapi[standard]")
    .run_function(_cache_weights)
)

app = modal.App("adme-lab-dmpnn", image=image)


@app.function(cpu=2, memory=8192, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    from admet_ai import ADMETModel
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    model = ADMETModel()  # loaded once per container
    api = FastAPI(title="adme-lab D-MPNN (ADMET-AI)")
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @api.get("/health")
    def health():
        return {"ok": True}

    @api.post("/predict")
    def predict(body: dict):
        smiles = body.get("smiles")
        if not smiles:
            return {"error": "provide {'smiles': '<SMILES>'}"}
        df = model.predict(smiles=[smiles] if isinstance(smiles, str) else smiles)
        return {"model": "ADMET-AI (Chemprop D-MPNN)", "predictions": df.round(3).to_dict("index")}

    return api
