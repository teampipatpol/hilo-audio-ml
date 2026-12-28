"""Dataset storage, Hi-Lo outcome derivation, and Multi-Output ML Trainer/Predictor."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .audio import convert_to_wav_16k, extract_features

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
META_PATH = DATA_DIR / "metadata.json"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "hilo_model.joblib"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def derive_outcome(dice: list[int]) -> str:
    """Derive Hi-Lo category from 3 dice values (1..6).

    - triple: all 3 dice equal (ตอง)
    - eleven: sum == 11 (11 ไฮโล)
    - low: sum 4..10 (ต่ำ)
    - high: sum 12..17 (สูง)
    """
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


def load_metadata() -> list[dict[str, Any]]:
    if not META_PATH.exists():
        return []
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def save_metadata(items: list[dict[str, Any]]) -> None:
    META_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def add_sample(raw_bytes: bytes, filename: str, dice: list[int], note: str = "") -> dict[str, Any]:
    outcome = derive_outcome(dice)
    hilo_binary = derive_hilo_binary(dice)
    wav_bytes = convert_to_wav_16k(raw_bytes, filename=filename)

    sample_id = uuid.uuid4().hex[:12]
    wav_file = SAMPLES_DIR / f"{sample_id}.wav"
    wav_file.write_bytes(wav_bytes)

    record = {
        "id": sample_id,
        "dice": sorted(dice),
        "sum": sum(dice),
        "outcome": outcome,
        "hilo_binary": hilo_binary,
        "note": note,
        "file": str(wav_file.name),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    items = load_metadata()
    items.append(record)
    save_metadata(items)
    return record


def delete_sample(sample_id: str) -> bool:
    items = load_metadata()
    new_items = [it for it in items if it["id"] != sample_id]
    if len(new_items) == len(items):
        return False
    wav_file = SAMPLES_DIR / f"{sample_id}.wav"
    if wav_file.exists():
        wav_file.unlink()
    save_metadata(new_items)
    return True


def train_models() -> dict[str, Any]:
    """Train both:
    1) High/Low binary classifier (low vs high)
    2) Outcome classifier (low / high / eleven / triple - whatever exists in data)
    3) Per-face multi-label classifier (probability of each face 1..6 appearing in the 3 dice)
    """
    items = load_metadata()
    if len(items) < 6:
        raise ValueError("ต้องมีข้อมูลเสียงอย่างน้อย 6 ตัวอย่างก่อนเริ่มเทรนโมเดลครับ")

    X_list: list[np.ndarray] = []
    y_hilo: list[str] = []
    y_outcome: list[str] = []
    y_faces: list[list[int]] = []

    for it in items:
        wav_path = SAMPLES_DIR / it["file"]
        if not wav_path.exists():
            continue
        feats = extract_features(wav_path)
        X_list.append(feats)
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

    # 1. Binary High/Low model
    hilo_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
        ]
    )
    hilo_pipe.fit(X, y_hilo)

    # Cross-validation score if enough samples per class
    min_class_count = min(y_hilo.count("low"), y_hilo.count("high"))
    if min_class_count >= 3:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(hilo_pipe, X, y_hilo, cv=cv)
        hilo_cv_acc = float(np.mean(cv_scores))
    else:
        hilo_cv_acc = float(accuracy_score(y_hilo, hilo_pipe.predict(X)))

    # 2. Detailed Outcome model (low / high / eleven / triple)
    outcome_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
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
                    RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
                ),
            ),
        ]
    )
    face_pipe.fit(X, Y_faces)

    bundle = {
        "hilo_model": hilo_pipe,
        "outcome_model": outcome_pipe,
        "face_model": face_pipe,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "num_samples": len(X_list),
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
    }
    joblib.dump(bundle, MODEL_PATH)

    return {
        "status": "trained",
        "num_samples": len(X_list),
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
        "trained_at": bundle["trained_at"],
    }


def get_model_status() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        return {"ready": False, "num_samples": 0, "hilo_cv_accuracy": None, "trained_at": None}
    bundle = joblib.load(MODEL_PATH)
    return {
        "ready": True,
        "num_samples": bundle.get("num_samples", 0),
        "hilo_cv_accuracy": bundle.get("hilo_cv_accuracy"),
        "trained_at": bundle.get("trained_at"),
    }


def predict_audio(raw_bytes: bytes, filename: str = "predict.webm") -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise ValueError("ยังไม่มีโมเดล กรุณาเก็บข้อมูลเสียงและกด Train Model ก่อนครับ")

    wav_bytes = convert_to_wav_16k(raw_bytes, filename=filename)
    tmp_path = MODELS_DIR / f"_tmp_{uuid.uuid4().hex[:8]}.wav"
    try:
        tmp_path.write_bytes(wav_bytes)
        feats = extract_features(tmp_path).reshape(1, -1)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    bundle = joblib.load(MODEL_PATH)
    hilo_model: Pipeline = bundle["hilo_model"]
    outcome_model: Pipeline = bundle["outcome_model"]
    face_model: Pipeline = bundle["face_model"]

    # High / Low probabilities
    hilo_classes = list(hilo_model.classes_)
    hilo_probs_raw = hilo_model.predict_proba(feats)[0]
    hilo_probs = {cls: round(float(p), 4) for cls, p in zip(hilo_classes, hilo_probs_raw)}
    hilo_pred = max(hilo_probs, key=hilo_probs.get)

    # Detailed outcome probabilities
    out_classes = list(outcome_model.classes_)
    out_probs_raw = outcome_model.predict_proba(feats)[0]
    outcome_probs = {cls: round(float(p), 4) for cls, p in zip(out_classes, out_probs_raw)}

    # Per-face (1..6) probabilities
    face_probs_raw = face_model.predict_proba(feats)[0]
    face_probs = {str(face): round(float(p), 4) for face, p in zip(range(1, 7), face_probs_raw)}

    # Rank faces by probability
    ranked_faces = sorted(
        [{"face": int(k), "probability": v} for k, v in face_probs.items()],
        key=lambda x: x["probability"],
        reverse=True,
    )

    return {
        "hilo_prediction": hilo_pred,
        "hilo_probabilities": hilo_probs,
        "outcome_probabilities": outcome_probs,
        "face_probabilities": face_probs,
        "top_1_die": ranked_faces[0],
        "top_3_dice": ranked_faces[:3],
    }
