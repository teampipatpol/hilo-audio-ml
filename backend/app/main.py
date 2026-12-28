"""FastAPI server for Hi-Lo Audio ML."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .ml import add_sample, delete_sample, get_model_status, load_metadata, predict_audio, train_models

app = FastAPI(title="Hi-Lo Audio ML API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": get_model_status()}


@app.get("/api/samples")
def list_samples():
    items = load_metadata()
    summary = {
        "total": len(items),
        "low": sum(1 for i in items if i["hilo_binary"] == "low"),
        "high": sum(1 for i in items if i["hilo_binary"] == "high"),
        "eleven": sum(1 for i in items if i["outcome"] == "eleven"),
        "triple": sum(1 for i in items if i["outcome"] == "triple"),
    }
    return {"summary": summary, "samples": list(reversed(items)), "model": get_model_status()}


@app.post("/api/samples")
async def create_sample(
    audio: UploadFile = File(...),
    die1: int = Form(...),
    die2: int = Form(...),
    die3: int = Form(...),
    note: str = Form(""),
):
    raw = await audio.read()
    try:
        record = add_sample(raw, filename=audio.filename or "sample.webm", dice=[die1, die2, die3], note=note)
        return record
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/samples/{sample_id}")
def remove_sample(sample_id: str):
    ok = delete_sample(sample_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Sample not found")
    return {"deleted": sample_id}


@app.post("/api/train")
def trigger_train():
    try:
        return train_models()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
async def run_predict(audio: UploadFile = File(...)):
    raw = await audio.read()
    try:
        return predict_audio(raw, filename=audio.filename or "predict.webm")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Serve built React frontend (single-port deployment for mobile / Docker / cloud)
FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
