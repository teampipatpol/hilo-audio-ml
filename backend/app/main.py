"""FastAPI server for Multimodal Hi-Lo Analyzer with per-user auth & isolation."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .auth import authenticate_user, create_user_by_admin, is_admin_user, list_all_usernames, verify_token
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
from .notify import (
    dispatch_prediction_notification,
    get_public_notify_settings,
    save_notify_settings,
    send_test_notification,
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
    async_mode: bool = False


class NotifySettingsRequest(BaseModel):
    enabled: bool | None = None
    only_actionable: bool | None = None
    line_enabled: bool | None = None
    line_channel_access_token: str | None = None
    line_to_id: str | None = None
    clear_line_token: bool | None = None
    telegram_enabled: bool | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    clear_telegram_token: bool | None = None


_TRAIN_LOCK = threading.Lock()
_TRAIN_JOBS: dict[str, dict[str, Any]] = {}
_TRAIN_STALE_SECONDS = 600


def _public_job_snapshot(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": job.get("status", "idle"),
        "job_id": job.get("job_id"),
        "engine": job.get("engine", "v5"),
        "progress": int(job.get("progress", 0)),
        "stage": str(job.get("stage", "")),
        "result": job.get("result"),
        "error": job.get("error"),
    }


def _run_train_worker(
    key: str,
    job_id: str,
    user: str,
    eng: str,
    use_aug: bool,
    use_rec: bool,
) -> None:
    def _progress_cb(pct: int, stage: str) -> None:
        with _TRAIN_LOCK:
            cur = _TRAIN_JOBS.get(key)
            if cur is not None and cur.get("job_id") == job_id and cur.get("status") == "running":
                cur["progress"] = max(0, min(99, int(pct)))
                cur["stage"] = str(stage)

    try:
        if is_admin_user(user):
            all_users = list_all_usernames()
            if user not in all_users:
                all_users = sorted({*all_users, user})
            res = train_models(
                user,
                pool_usernames=all_users,
                use_augmentation=use_aug,
                use_recency=use_rec,
                engine=eng,
                progress_cb=_progress_cb,
            )
        else:
            res = train_models(
                user,
                use_augmentation=use_aug,
                use_recency=use_rec,
                engine=eng,
                progress_cb=_progress_cb,
            )
        with _TRAIN_LOCK:
            cur = _TRAIN_JOBS.get(key)
            if cur is not None and cur.get("job_id") == job_id:
                cur["status"] = "trained"
                cur["progress"] = 100
                cur["stage"] = "เทรนเสร็จสมบูรณ์"
                cur["result"] = res
                cur["error"] = None
    except Exception as exc:
        with _TRAIN_LOCK:
            cur = _TRAIN_JOBS.get(key)
            if cur is not None and cur.get("job_id") == job_id:
                cur["status"] = "error"
                cur["progress"] = 0
                cur["stage"] = "เทรนไม่สำเร็จ"
                cur["error"] = str(exc)


def _start_or_get_train_job(user: str, eng: str, use_aug: bool, use_rec: bool) -> dict[str, Any]:
    key = f"{user}:{eng}"
    now = time.time()
    with _TRAIN_LOCK:
        existing = _TRAIN_JOBS.get(key)
        if (
            existing is not None
            and existing.get("status") == "running"
            and (now - float(existing.get("started_at", 0.0))) < _TRAIN_STALE_SECONDS
        ):
            return _public_job_snapshot(existing)
        job_id = uuid.uuid4().hex[:12]
        job = {
            "status": "running",
            "job_id": job_id,
            "engine": eng,
            "progress": 2,
            "stage": "กำลังเริ่มเทรนโมเดล...",
            "started_at": now,
            "result": None,
            "error": None,
        }
        _TRAIN_JOBS[key] = job
        snapshot = _public_job_snapshot(job)
    worker = threading.Thread(
        target=_run_train_worker,
        args=(key, job_id, user, eng, use_aug, use_rec),
        daemon=True,
    )
    worker.start()
    return snapshot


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
    raise HTTPException(
        status_code=403,
        detail="ปิดการสมัครสมาชิกทั่วไปแล้ว กรุณาติดต่อ Admin เพื่อเพิ่มบัญชี",
    )


@app.get("/api/admin/users")
def api_admin_list_users(user: str = Depends(get_current_user)):
    if not is_admin_user(user):
        raise HTTPException(status_code=403, detail="เฉพาะ Admin เท่านั้น")
    return {"users": list_all_usernames()}


@app.post("/api/admin/users")
def api_admin_create_user(body: AuthRequest, user: str = Depends(get_current_user)):
    if not is_admin_user(user):
        raise HTTPException(status_code=403, detail="เฉพาะ Admin เท่านั้น")
    try:
        return create_user_by_admin(body.username, body.password)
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
    if body is not None and body.async_mode:
        return _start_or_get_train_job(user, eng, use_aug, use_rec)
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


@app.get("/api/train/status")
def get_train_status(
    engine: str = "v5",
    user: str = Depends(get_current_user),
):
    eng = sanitize_engine(engine)
    key = f"{user}:{eng}"
    with _TRAIN_LOCK:
        job = _TRAIN_JOBS.get(key)
        if job is None:
            return {"status": "idle", "engine": eng, "progress": 0, "stage": ""}
        return _public_job_snapshot(job)


@app.get("/api/notify/settings")
def api_get_notify_settings(user: str = Depends(get_current_user)):
    return get_public_notify_settings(user)


@app.put("/api/notify/settings")
def api_update_notify_settings(
    body: NotifySettingsRequest,
    user: str = Depends(get_current_user),
):
    return save_notify_settings(user, body.model_dump(exclude_none=True))


@app.post("/api/notify/test")
def api_test_notify(user: str = Depends(get_current_user)):
    return send_test_notification(user)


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
        res = await run_in_threadpool(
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
        dispatch_prediction_notification(user, res)
        return res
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
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
