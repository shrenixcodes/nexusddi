# NexusDDI

Multi-modal Clinical Decision Support System for polypharmacy risk forecasting.

## Architecture
- `models/gat_encoder.py`  - 3-layer GAT over molecular graphs (G_mol)
- `models/rgcn_encoder.py` - 2-layer RGCN (basis decomposition) over the knowledge graph (G_kg)
- `models/pair_decoder.py` - tri-head decoder: probability / severity / explainability
- `utils/rdkit_parser.py`  - SMILES -> PyG `Data`
- `utils/data_loader.py`   - datasets, negative sampling, cold-start splits
- `api/main.py`            - FastAPI inference service
- `app/dashboard.py`       - Streamlit clinician UI

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch                # choose build for your CUDA/CPU
pip install -r requirements.txt
```

## Run
```bash
uvicorn api.main:app --reload --port 8000
streamlit run app/dashboard.py
```
