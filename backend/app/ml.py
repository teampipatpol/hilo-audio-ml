"""Dataset storage, Hi-Lo outcome derivation, and Multimodal ML Trainer/Predictor (v2)."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .audio import convert_to_wav_16k, extract_features, extract_features_and_diagnostics
from .storage import delete_object, sync_download_file, sync_upload_file

FEATURE_VERSION = 3

MOTION_KEYS = [
    "has_video",
    "shake_count",
    "shake_duration_ms",
    "peak_velocity",
    "mean_velocity",
    "std_velocity",
    "vertical_ratio",
    "horizontal_energy",
    "settle_deceleration",
    "final_impact_energy",
]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_USER_ID_RE = re.compile(r"^[a-z0-9_-]{3,24}$")
_MAX_CACHED_MODELS = 5
_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def _user_paths(user_id: str) -> dict[str, Path]:
    if not isinstance(user_id, str) or not _USER_ID_RE.fullmatch(user_id):
        raise ValueError("Invalid user identifier")
    user_data_dir = DATA_DIR / "users" / user_id
    samples_dir = user_data_dir / "samples"
    user_model_dir = MODELS_DIR / "users" / user_id
    samples_dir.mkdir(parents=True, exist_ok=True)
    user_model_dir.mkdir(parents=True, exist_ok=True)
    return {
        "data_dir": user_data_dir,
        "samples_dir": samples_dir,
        "meta_path": user_data_dir / "metadata.json",
        "model_dir": user_model_dir,
        "model_path": user_model_dir / "hilo_model.joblib",
        "model_meta_path": user_model_dir / "model_status.json",
    }


def derive_outcome(dice: list[int]) -> str:
    """Derive Hi-Lo category from 3 dice values (1..6)."""
    if len(dice) != 3 or any(d < 1 or d > 6 for d in dice):
        raise ValueError("dice must be 3 integers between 1 and 6")
    if dice[0] == dice[1] == dice[2]:
        return "triple"
    total = sum(dice)
    if total == 11:
        return "eleven"
    return "low" if total <= 10 else "high"


def derive_hilo_binary(dice: list[int]) -> str:
    """Binary High/Low label: sum <= 10 -> low, sum >= 11 -> high."""
    return "low" if sum(dice) <= 10 else "high"


def sanitize_motion(motion: dict[str, Any] | None) -> dict[str, float] | None:
    """Return clean float dict with MOTION_KEYS or None."""
    if not motion or not isinstance(motion, dict):
        return None
    cleaned: dict[str, float] = {}
    for k in MOTION_KEYS:
        try:
            val = float(motion.get(k, 0.0))
        except (TypeError, ValueError):
            val = 0.0
        cleaned[k] = round(0.0 if not np.isfinite(val) else val, 4)
    return cleaned


def sanitize_prev_dice(prev_dice: list[int] | None) -> list[int] | None:
    """Validate optional previous roll dice list."""
    if not prev_dice or not isinstance(prev_dice, list) or len(prev_dice) != 3:
        return None
    try:
        vals = [int(d) for d in prev_dice]
    except (TypeError, ValueError):
        return None
    if any(d < 1 or d > 6 for d in vals):
        return None
    return sorted(vals)


def motion_to_vector(motion: dict[str, Any] | None) -> np.ndarray:
    """Convert motion telemetry dict to a 10-dim float32 vector."""
    if not motion or not isinstance(motion, dict):
        return np.zeros(len(MOTION_KEYS), dtype=np.float32)
    vals: list[float] = []
    for k in MOTION_KEYS:
        try:
            v = float(motion.get(k, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        vals.append(v if np.isfinite(v) else 0.0)
    return np.array(vals, dtype=np.float32)


def prev_dice_to_vector(prev_dice: list[int] | None) -> np.ndarray:
    """Convert previous 3 dice values to a 9-dim float32 vector."""
    clean = sanitize_prev_dice(prev_dice)
    if clean is None:
        return np.zeros(9, dtype=np.float32)
    total = sum(clean)
    counts = [clean.count(face) / 3.0 for face in range(1, 7)]
    return np.array([1.0, total / 18.0, 1.0 if total >= 11 else 0.0, *counts], dtype=np.float32)


def build_feature_vector(
    audio_vec: np.ndarray,
    motion: dict[str, Any] | None,
    prev_dice: list[int] | None,
) -> np.ndarray:
    """Fuse audio, camera shake motion, and previous-roll context into one feature vector."""
    vec = np.concatenate(
        [
            audio_vec.astype(np.float32),
            motion_to_vector(motion),
            prev_dice_to_vector(prev_dice),
        ]
    ).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def summarize_shake_profile(
    motion: dict[str, Any] | None,
    audio_diag: dict[str, Any],
) -> dict[str, Any]:
    """Build a human-readable Thai physics breakdown of the shake & acoustics."""
    clean = sanitize_motion(motion)
    has_video = bool(clean and clean.get("has_video", 0.0) >= 0.5)

    low_ratio = float(audio_diag.get("low_band_ratio", 0.0))
    high_ratio = float(audio_diag.get("high_band_ratio", 0.0))
    if low_ratio >= 0.5:
        acoustic_tone = "เสียงทึบมาก (ดินน้ำมันชัดเจน)"
    elif high_ratio >= 0.3:
        acoustic_tone = "เสียงกระทบลูกเต๋าชัด"
    else:
        acoustic_tone = "เสียงกลางผสม"

    if not has_video or clean is None:
        return {
            "has_video": False,
            "shake_count": 0,
            "intensity_label": "ไม่ระบุ (โหมดเสียง)",
            "direction_label": "ไม่ระบุ (ไม่มีข้อมูลกล้อง)",
            "landing_label": "ไม่ระบุ",
            "acoustic_tone": acoustic_tone,
            "style_summary": (
                f"วิเคราะห์จากเสียงอย่างเดียว • {acoustic_tone} "
                f"(จับเสียงกระทบได้ {audio_diag.get('impact_count', 0)} จังหวะ)"
            ),
        }

    shake_count = int(round(clean.get("shake_count", 0.0)))
    peak_vel = clean.get("peak_velocity", 0.0)
    vert_ratio = clean.get("vertical_ratio", 0.5)
    final_impact = clean.get("final_impact_energy", 0.0)

    if peak_vel >= 65:
        intensity_label = "แรง"
    elif peak_vel >= 32:
        intensity_label = "ปานกลาง"
    else:
        intensity_label = "เบา"

    if vert_ratio >= 0.6:
        direction_label = "เขย่าขึ้น-ลง (พลิกลูก)"
    elif vert_ratio <= 0.4:
        direction_label = "ส่ายข้าง (เลื่อน/กลิ้ง)"
    else:
        direction_label = "ผสม (ขึ้น-ลง + ส่าย)"

    landing_label = "วางกระแทก" if final_impact >= 35 else "วางนุ่ม"

    if intensity_label == "เบา" and shake_count <= 2:
        hint = "เขย่าเบาและน้อยครั้ง มีแนวโน้มลูกอาจไม่พลิกจากรอบก่อนมาก"
    elif direction_label.startswith("เขย่าขึ้น-ลง"):
        hint = "แรงส่งแนวตั้งสูง ทำให้ลูกมีโอกาสพลิกหน้ามาก"
    elif direction_label.startswith("ส่ายข้าง"):
        hint = "เน้นส่ายข้าง ลูกมีโอกาสกลิ้งหรือไถลมากกว่าพลิกแรง"
    else:
        hint = "จังหวะเขย่าผสมทั้งแนวตั้งและแนวนอน"

    style_summary = (
        f"เขย่า {shake_count} ครั้ง ({intensity_label}) • {direction_label} • "
        f"{landing_label} — {hint}"
    )

    return {
        "has_video": True,
        "shake_count": shake_count,
        "intensity_label": intensity_label,
        "direction_label": direction_label,
        "landing_label": landing_label,
        "acoustic_tone": acoustic_tone,
        "style_summary": style_summary,
    }


def _make_soft_voting_ensemble() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=1)),
            ("lr", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42)),
        ],
        voting="soft",
    )


def _set_cached_model(user_id: str, mtime: float, bundle: dict[str, Any]) -> None:
    if user_id in _MODEL_CACHE:
        _MODEL_CACHE.pop(user_id)
    elif len(_MODEL_CACHE) >= _MAX_CACHED_MODELS:
        oldest_key = next(iter(_MODEL_CACHE))
        _MODEL_CACHE.pop(oldest_key, None)
    _MODEL_CACHE[user_id] = {"mtime": mtime, "bundle": bundle}


def _load_model_bundle(user_id: str) -> dict[str, Any]:
    paths = _user_paths(user_id)
    model_path = paths["model_path"]
    mtime = model_path.stat().st_mtime
    cached = _MODEL_CACHE.get(user_id)
    if cached is not None and cached["mtime"] == mtime:
        return cached["bundle"]
    bundle = joblib.load(model_path)
    _set_cached_model(user_id, mtime, bundle)
    return bundle


def _remote_prefix(user_id: str) -> str:
    return f"users/{user_id}"


def load_metadata(user_id: str) -> list[dict[str, Any]]:
    meta_path = _user_paths(user_id)["meta_path"]
    sync_download_file(meta_path, f"{_remote_prefix(user_id)}/metadata.json")
    if not meta_path.exists():
        return []
    return json.loads(meta_path.read_text(encoding="utf-8"))


def save_metadata(user_id: str, items: list[dict[str, Any]]) -> None:
    meta_path = _user_paths(user_id)["meta_path"]
    meta_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    sync_upload_file(meta_path, f"{_remote_prefix(user_id)}/metadata.json", "application/json")


def add_sample(
    user_id: str,
    raw_bytes: bytes,
    filename: str,
    dice: list[int],
    note: str = "",
    motion: dict[str, Any] | None = None,
    prev_dice: list[int] | None = None,
    predicted_hilo: str | None = None,
) -> dict[str, Any]:
    paths = _user_paths(user_id)
    outcome = derive_outcome(dice)
    hilo_binary = derive_hilo_binary(dice)
    wav_bytes = convert_to_wav_16k(raw_bytes, filename=filename)

    sample_id = uuid.uuid4().hex[:12]
    wav_file = paths["samples_dir"] / f"{sample_id}.wav"
    wav_file.write_bytes(wav_bytes)
    sync_upload_file(wav_file, f"{_remote_prefix(user_id)}/samples/{wav_file.name}", "audio/wav")

    clean_motion = sanitize_motion(motion)
    clean_prev = sanitize_prev_dice(prev_dice)
    pred = predicted_hilo if predicted_hilo in ("low", "high") else None
    prediction_correct = (pred == hilo_binary) if pred is not None else None

    record = {
        "id": sample_id,
        "dice": sorted(dice),
        "sum": sum(dice),
        "outcome": outcome,
        "hilo_binary": hilo_binary,
        "note": note,
        "motion": clean_motion,
        "prev_dice": clean_prev,
        "predicted_hilo": pred,
        "prediction_correct": prediction_correct,
        "file": str(wav_file.name),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    items = load_metadata(user_id)
    items.append(record)
    save_metadata(user_id, items)
    return record


def delete_sample(user_id: str, sample_id: str) -> bool:
    paths = _user_paths(user_id)
    items = load_metadata(user_id)
    new_items = [it for it in items if it["id"] != sample_id]
    if len(new_items) == len(items):
        return False
    wav_file = paths["samples_dir"] / f"{sample_id}.wav"
    if wav_file.exists():
        wav_file.unlink()
    delete_object(f"{_remote_prefix(user_id)}/samples/{sample_id}.wav")
    save_metadata(user_id, new_items)
    return True


def train_models(user_id: str) -> dict[str, Any]:
    """Train multimodal ensemble models isolated for a specific user."""
    paths = _user_paths(user_id)
    items = load_metadata(user_id)
    if len(items) < 6:
        raise ValueError("ต้องมีข้อมูลเสียงอย่างน้อย 6 ตัวอย่างก่อนเริ่มเทรนโมเดลครับ")

    X_list: list[np.ndarray] = []
    y_hilo: list[str] = []
    y_outcome: list[str] = []
    y_faces: list[list[int]] = []
    multimodal_count = 0

    for it in items:
        wav_path = paths["samples_dir"] / it["file"]
        sync_download_file(wav_path, f"{_remote_prefix(user_id)}/samples/{it['file']}")
        if not wav_path.exists():
            continue
        audio_feats = extract_features(wav_path)
        motion = it.get("motion")
        prev_dice = it.get("prev_dice")
        if isinstance(motion, dict) and float(motion.get("has_video", 0.0)) >= 0.5:
            multimodal_count += 1
        fused = build_feature_vector(audio_feats, motion, prev_dice)
        X_list.append(fused)
        y_hilo.append(it["hilo_binary"])
        y_outcome.append(it["outcome"])
        dice_set = set(it["dice"])
        y_faces.append([1 if face in dice_set else 0 for face in range(1, 7)])

    if len(X_list) < 6:
        raise ValueError("ไฟล์เสียงที่ใช้งานได้มีน้อยกว่า 6 ตัวอย่าง")

    X = np.vstack(X_list)
    Y_faces = np.array(y_faces, dtype=np.int32)

    if len(set(y_hilo)) < 2:
        raise ValueError("ต้องมีข้อมูลทั้งฝั่ง 'ต่ำ' และ 'สูง' อย่างน้อยอย่างละ 1 ตัวอย่างครับ")

    # 1. Binary High/Low soft-voting ensemble
    hilo_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", _make_soft_voting_ensemble()),
        ]
    )
    hilo_pipe.fit(X, y_hilo)

    min_class_count = min(y_hilo.count("low"), y_hilo.count("high"))
    if min_class_count >= 3:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(hilo_pipe, X, y_hilo, cv=cv)
        hilo_cv_acc = float(np.mean(cv_scores))
    else:
        hilo_cv_acc = float(accuracy_score(y_hilo, hilo_pipe.predict(X)))

    # 2. Detailed Outcome model (low / high / eleven / triple)
    if len(set(y_outcome)) >= 2:
        outcome_clf: Any = _make_soft_voting_ensemble()
    else:
        outcome_clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=1)

    outcome_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", outcome_clf),
        ]
    )
    outcome_pipe.fit(X, y_outcome)

    # 3. Per-face (1..6) multi-label classifier
    face_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                OneVsRestClassifier(
                    ExtraTreesClassifier(n_estimators=80, random_state=42, class_weight="balanced", n_jobs=1)
                ),
            ),
        ]
    )
    face_pipe.fit(X, Y_faces)

    bundle = {
        "feature_version": FEATURE_VERSION,
        "hilo_model": hilo_pipe,
        "outcome_model": outcome_pipe,
        "face_model": face_pipe,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "num_samples": len(X_list),
        "multimodal_samples": multimodal_count,
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
    }
    joblib.dump(bundle, paths["model_path"])
    _set_cached_model(user_id, paths["model_path"].stat().st_mtime, bundle)
    sync_upload_file(
        paths["model_path"],
        f"{_remote_prefix(user_id)}/models/hilo_model.joblib",
        "application/octet-stream",
    )

    status_payload = {
        "ready": True,
        "feature_version": FEATURE_VERSION,
        "num_samples": len(X_list),
        "multimodal_samples": multimodal_count,
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
        "trained_at": bundle["trained_at"],
    }
    paths["model_meta_path"].write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    sync_upload_file(
        paths["model_meta_path"],
        f"{_remote_prefix(user_id)}/models/model_status.json",
        "application/json",
    )

    return {
        "status": "trained",
        "feature_version": FEATURE_VERSION,
        "num_samples": len(X_list),
        "multimodal_samples": multimodal_count,
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
        "trained_at": bundle["trained_at"],
    }


def get_model_status(user_id: str) -> dict[str, Any]:
    paths = _user_paths(user_id)
    sync_download_file(paths["model_meta_path"], f"{_remote_prefix(user_id)}/models/model_status.json")
    if paths["model_meta_path"].exists():
        try:
            meta = json.loads(paths["model_meta_path"].read_text(encoding="utf-8"))
            version = meta.get("feature_version")
            return {
                "ready": bool(meta.get("ready", True)),
                "num_samples": meta.get("num_samples", 0),
                "multimodal_samples": meta.get("multimodal_samples", 0),
                "hilo_cv_accuracy": meta.get("hilo_cv_accuracy"),
                "trained_at": meta.get("trained_at"),
                "feature_version": version,
                "needs_retrain": version != FEATURE_VERSION,
            }
        except Exception:
            pass
    if not paths["model_path"].exists():
        return {
            "ready": False,
            "num_samples": 0,
            "multimodal_samples": 0,
            "hilo_cv_accuracy": None,
            "trained_at": None,
            "feature_version": None,
            "needs_retrain": False,
        }
    return {
        "ready": True,
        "num_samples": 0,
        "multimodal_samples": 0,
        "hilo_cv_accuracy": None,
        "trained_at": None,
        "feature_version": None,
        "needs_retrain": True,
    }


def predict_audio(
    user_id: str,
    raw_bytes: bytes,
    filename: str = "predict.wav",
    motion: dict[str, Any] | None = None,
    prev_dice: list[int] | None = None,
) -> dict[str, Any]:
    paths = _user_paths(user_id)
    sync_download_file(paths["model_path"], f"{_remote_prefix(user_id)}/models/hilo_model.joblib")
    if not paths["model_path"].exists():
        raise ValueError("ยังไม่มีโมเดล กรุณาเก็บข้อมูลเสียงและกด Train Model ก่อนครับ")

    bundle = _load_model_bundle(user_id)
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError("อัปเกรดระบบวิเคราะห์แบบใหม่แล้ว กรุณากด Train Model ใหม่อีกครั้งครับ")

    wav_bytes = convert_to_wav_16k(raw_bytes, filename=filename)
    tmp_path = paths["model_dir"] / f"_tmp_{uuid.uuid4().hex[:8]}.wav"
    try:
        tmp_path.write_bytes(wav_bytes)
        audio_feats, audio_diag = extract_features_and_diagnostics(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    feats = build_feature_vector(audio_feats, motion, prev_dice).reshape(1, -1)

    hilo_model: Pipeline = bundle["hilo_model"]
    outcome_model: Pipeline = bundle["outcome_model"]
    face_model: Pipeline = bundle["face_model"]

    # High / Low probabilities
    hilo_classes = list(hilo_model.classes_)
    hilo_probs_raw = hilo_model.predict_proba(feats)[0]
    hilo_probs = {cls: round(float(p), 4) for cls, p in zip(hilo_classes, hilo_probs_raw)}
    hilo_pred = max(hilo_probs, key=hilo_probs.get)

    p_high = hilo_probs.get("high", 0.0)
    p_low = hilo_probs.get("low", 0.0)
    confidence_score = round(abs(p_high - p_low) * 100.0, 1)
    if confidence_score >= 35.0:
        confidence_level = "สูง"
    elif confidence_score >= 15.0:
        confidence_level = "ปานกลาง"
    else:
        confidence_level = "ต่ำ (สูสี)"

    # Detailed outcome probabilities
    out_classes = list(outcome_model.classes_)
    out_probs_raw = outcome_model.predict_proba(feats)[0]
    outcome_probs = {cls: round(float(p), 4) for cls, p in zip(out_classes, out_probs_raw)}

    # Per-face (1..6) probabilities
    face_probs_raw = face_model.predict_proba(feats)[0]
    face_probs = {str(face): round(float(p), 4) for face, p in zip(range(1, 7), face_probs_raw)}

    ranked_faces = sorted(
        [{"face": int(k), "probability": v} for k, v in face_probs.items()],
        key=lambda x: x["probability"],
        reverse=True,
    )

    shake_profile = summarize_shake_profile(motion, audio_diag)

    return {
        "hilo_prediction": hilo_pred,
        "hilo_probabilities": hilo_probs,
        "outcome_probabilities": outcome_probs,
        "face_probabilities": face_probs,
        "top_1_die": ranked_faces[0],
        "top_3_dice": ranked_faces[:3],
        "confidence_score": confidence_score,
        "confidence_level": confidence_level,
        "shake_profile": shake_profile,
        "audio_diagnostics": audio_diag,
    }
