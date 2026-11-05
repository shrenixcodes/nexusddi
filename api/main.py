"""FastAPI inference service."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="NexusDDI API", version="0.1.0")


class PredictRequest(BaseModel):
    smiles: list[str] = Field(..., min_length=2, description="N >= 2 drug SMILES")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(req: PredictRequest):
    # TODO: load checkpoint, build graphs, run all pairwise inference
    return {"n_drugs": len(req.smiles), "pairs": [], "note": "model not wired yet"}
