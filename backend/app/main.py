"""FastAPI server for Multimodal Hi-Lo Analyzer with per-user auth & isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .auth import authenticate_user, is_admin_user, list_all_usernames, register_user, verify_token
from .ml import (
    add_sample,
    delete_sample,
    get_model_status,
    load_all_users_metadata,
    load_metadata,
    predict_audio,
    sanitize_engine,
    train_models,
)
from .storage import is_cloud_enabled

app = FastAPI(title="Hi-Lo Multimodal ML API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AuthRequest(BaseModel):
    username: str
    password: str


class TrainRequest(BaseModel):
    use_augmentation: bool = True
    use_recency: bool = True
    engine: str = "v5"


def get_current_user(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="กรุณาเข้าสู่ระบบก่อนใช้งาน")
    token = authorization[len("Bearer ") :].strip()
    try:
        return verify_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def _parse_optional_json(raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _parse_optional_int(raw: str) -> int | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


@app.get("/api/health")
async def health():
    return {"status": "ok", "storage": "supabase" if is_cloud_enabled() else "local"}


@app.post("/api/auth/register")
def api_register(body: AuthRequest):
    try:
        return register_user(body.username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/login")
def api_login(body: AuthRequest):
    try:
        return authenticate_user(body.username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/api/auth/me")
def api_me(user: str = Depends(get_current_user)):
    return {"username": user, "is_admin": is_admin_user(user)}


@app.get("/api/samples")
def list_samples(
    engine: str = "v5",
    user: str = Depends(get_current_user),
):
    eng = sanitize_engine(engine)
    admin = is_admin_user(user)
    if admin:
        all_users = list_all_usernames()
        if user not in all_users:
            all_users = sorted({*all_users, user})
        items = load_all_users_metadata(all_users)
        scope = "global"
        total_users = len(all_users)
    else:
        items = load_metadata(user)
        scope = "personal"
        total_users = 1

    multimodal = sum(
        1
        for i in items
        if isinstance(i.get("motion"), dict) and float(i["motion"].get("has_video", 0.0)) >= 0.5
    )
    verified = [i for i in items if i.get("prediction_correct") is not None]
    hits = sum(1 for i in verified if i.get("prediction_correct") is True)
    live_accuracy = round(hits / len(verified), 4) if verified else None

    summary = {
        "total": len(items),
        "multimodal": multimodal,
        "low": sum(1 for i in items if i["hilo_binary"] == "low"),
        "high": sum(1 for i in items if i["hilo_binary"] == "high"),
        "eleven": sum(1 for i in items if i["outcome"] == "eleven"),
        "triple": sum(1 for i in items if i["outcome"] == "triple"),
        "live_stats": {
            "total_verified": len(verified),
            "hits": hits,
            "accuracy": live_accuracy,
        },
    }
    return {
        "summary": summary,
        "samples": list(reversed(items)),
        "model": get_model_status(user, engine=eng),
        "engine": eng,
        "storage": "supabase" if is_cloud_enabled() else "local",
        "is_admin": admin,
        "scope": scope,
        "total_users": total_users,
    }


@app.post("/api/samples")
async def create_sample(
    audio: UploadFile = File(...),
    die1: int = Form(...),
    die2: int = Form(...),
    die3: int = Form(...),
    note: str = Form(""),
    motion: str = Form(""),
    prev_dice: str = Form(""),
    predicted_hilo: str = Form(""),
    dice_type: str = Form("opaque"),
    plate_type: str = Form("clay"),
    setup_mode: str = Form("pattern"),
    top_face: str = Form(""),
    front_face: str = Form(""),
    user: str = Depends(get_current_user),
):
    raw = await audio.read()
    motion_obj = _parse_optional_json(motion)
    prev_obj = _parse_optional_json(prev_dice)
    pred_val = predicted_hilo.strip() or None
    try:
        record = await run_in_threadpool(
            add_sample,
            user,
            raw,
            audio.filename or "sample.wav",
            [die1, die2, die3],
            note,
            motion_obj if isinstance(motion_obj, dict) else None,
            prev_obj if isinstance(prev_obj, list) else None,
            pred_val,
            dice_type,
            plate_type,
            setup_mode,
            _parse_optional_int(top_face),
            _parse_optional_int(front_face),
        )
        return record
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/samples/{sample_id}")
def remove_sample(
    sample_id: str,
    owner: str | None = None,
    user: str = Depends(get_current_user),
):
    target_user = owner if (is_admin_user(user) and owner) else user
    try:
        ok = delete_sample(target_user, sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="Sample not found")
    return {"deleted": sample_id, "owner": target_user}


@app.post("/api/train")
def trigger_train(
    body: TrainRequest | None = None,
    user: str = Depends(get_current_user),
):
    use_aug = True if body is None else body.use_augmentation
    use_rec = True if body is None else body.use_recency
    eng = "v5" if body is None else sanitize_engine(body.engine)
    try:
        if is_admin_user(user):
            all_users = list_all_usernames()
            if user not in all_users:
                all_users = sorted({*all_users, user})
            return train_models(
                user,
                pool_usernames=all_users,
                use_augmentation=use_aug,
                use_recency=use_rec,
                engine=eng,
            )
        return train_models(user, use_augmentation=use_aug, use_recency=use_rec, engine=eng)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
async def run_predict(
    audio: UploadFile = File(...),
    motion: str = Form(""),
    prev_dice: str = Form(""),
    dice_type: str = Form("opaque"),
    plate_type: str = Form("clay"),
    setup_mode: str = Form("pattern"),
    top_face: str = Form(""),
    front_face: str = Form(""),
    engine: str = Form("v5"),
    user: str = Depends(get_current_user),
):
    raw = await audio.read()
    motion_obj = _parse_optional_json(motion)
    prev_obj = _parse_optional_json(prev_dice)
    try:
        return await run_in_threadpool(
            predict_audio,
            user,
            raw,
            audio.filename or "predict.wav",
            motion_obj if isinstance(motion_obj, dict) else None,
            prev_obj if isinstance(prev_obj, list) else None,
            dice_type,
            plate_type,
            setup_mode,
            _parse_optional_int(top_face),
            _parse_optional_int(front_face),
            sanitize_engine(engine),
        )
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
