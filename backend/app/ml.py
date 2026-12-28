"""Dataset storage, Hi-Lo outcome derivation, and Multimodal ML Trainer/Predictor (v2)."""

from __future__ import annotations

import json
import math
import re
import uuid
import warnings
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .audio import (
    convert_to_wav_16k,
    extract_features_and_diagnostics,
    extract_features_with_augmentations,
)
from .storage import delete_object, sync_download_file, sync_upload_file

FEATURE_VERSION = 5

VALID_DICE_TYPES = ("translucent", "opaque")
VALID_PLATE_TYPES = ("clay", "normal")
VALID_SETUP_MODES = ("pattern", "face4", "custom")
VALID_ENGINES = ("v5", "v4.2")


def sanitize_engine(engine: str | None) -> str:
    raw = (engine or "v5").strip().lower()
    if raw in ("v4.2", "v42", "4.2"):
        return "v4.2"
    return "v5"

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
    "active_start_ms",
    "active_end_ms",
]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_USER_ID_RE = re.compile(r"^[a-z0-9_-]{3,24}$")
_MAX_CACHED_MODELS = 6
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


# Precompute all 56 unique sorted 3-dice combinations with exact multinomial multiplicities (sum = 216)
_ALL_3DICE_COMBOS: list[tuple[tuple[int, int, int], int, int, str]] = []
for _a in range(1, 7):
    for _b in range(_a, 7):
        for _c in range(_b, 7):
            _uniq = len({_a, _b, _c})
            _mult = 1 if _uniq == 1 else (3 if _uniq == 2 else 6)
            _total = _a + _b + _c
            _out = derive_outcome([_a, _b, _c])
            _ALL_3DICE_COMBOS.append(((_a, _b, _c), _mult, _total, _out))


def _face_confidence_tier(prob: float) -> str:
    if prob >= 0.75:
        return "high"
    if prob >= 0.55:
        return "medium"
    return "low"


def _joint_bayes_3dice(
    p_high_model: float,
    raw_face_probs: dict[str, float],
    outcome_probs: dict[str, float],
) -> dict[str, Any]:
    """Exact 56-combo (216-outcome) Bayesian fusion over High/Low, per-face 1..6, and outcome probs.

    Guarantees mathematically consistent High/Low prediction, per-face probabilities, Top-3 dice,
    and best 3-dice combo on the winning High/Low side.
    """
    p_h = min(0.97, max(0.03, float(p_high_model)))
    p_l = 1.0 - p_h
    q = {f: min(0.95, max(0.05, float(raw_face_probs.get(str(f), 0.5)))) for f in range(1, 7)}

    weights: list[float] = []
    for (a, b, c), mult, total, outcome in _ALL_3DICE_COMBOS:
        present = {a, b, c}
        like_face = 1.0
        for f in range(1, 7):
            like_face *= q[f] if f in present else (1.0 - q[f])
        like_hilo = p_h if total >= 11 else p_l
        like_out = 0.85 + 0.30 * float(outcome_probs.get(outcome, 0.25)) if outcome in outcome_probs else 1.0
        weights.append(float(mult) * like_face * like_hilo * like_out)

    total_w = sum(weights)
    if total_w <= 1e-12:
        combo_probs = [m / 216.0 for _, m, _, _ in _ALL_3DICE_COMBOS]
    else:
        combo_probs = [w / total_w for w in weights]

    p_high_joint = sum(p for (_, _, total, _), p in zip(_ALL_3DICE_COMBOS, combo_probs) if total >= 11)
    p_low_joint = 1.0 - p_high_joint
    hilo_pred = "high" if p_high_joint >= p_low_joint else "low"
    expected_sum = sum(total * p for (_, _, total, _), p in zip(_ALL_3DICE_COMBOS, combo_probs))

    joint_face_probs: dict[str, float] = {}
    for f in range(1, 7):
        pf = sum(p for (combo, _, _, _), p in zip(_ALL_3DICE_COMBOS, combo_probs) if f in combo)
        joint_face_probs[str(f)] = round(float(pf), 4)

    ranked_faces = sorted(
        [
            {
                "face": int(k),
                "probability": v,
                "tier": _face_confidence_tier(v),
            }
            for k, v in joint_face_probs.items()
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )

    # Best 3-dice combo matching the winning High/Low side
    best_idx = -1
    best_prob = -1.0
    for idx, ((_, _, total, _), p) in enumerate(zip(_ALL_3DICE_COMBOS, combo_probs)):
        side_ok = (total >= 11) if hilo_pred == "high" else (total <= 10)
        if side_ok and p > best_prob:
            best_prob = p
            best_idx = idx
    combo_tuple, _, combo_sum, combo_out = _ALL_3DICE_COMBOS[best_idx]
    best_combo = {
        "dice": list(combo_tuple),
        "sum": int(combo_sum),
        "outcome": combo_out,
        "probability": round(float(best_prob), 4),
    }

    return {
        "p_high_joint": p_high_joint,
        "p_low_joint": p_low_joint,
        "hilo_pred": hilo_pred,
        "expected_sum": expected_sum,
        "joint_face_probs": joint_face_probs,
        "ranked_faces": ranked_faces,
        "best_combo": best_combo,
    }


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


def sanitize_equipment(dice_type: str | None, plate_type: str | None) -> tuple[str, str]:
    d = (dice_type or "opaque").strip().lower()
    p = (plate_type or "clay").strip().lower()
    return (
        d if d in VALID_DICE_TYPES else "opaque",
        p if p in VALID_PLATE_TYPES else "clay",
    )


def equipment_to_vector(dice_type: str | None, plate_type: str | None) -> np.ndarray:
    d, p = sanitize_equipment(dice_type, plate_type)
    is_trans = 1.0 if d == "translucent" else 0.0
    is_opq = 1.0 if d == "opaque" else 0.0
    is_clay = 1.0 if p == "clay" else 0.0
    is_norm = 1.0 if p == "normal" else 0.0
    return np.array(
        [is_trans, is_opq, is_clay, is_norm, is_trans * is_clay, is_opq * is_norm],
        dtype=np.float32,
    )


def _extract_active_window(motion: dict[str, Any] | None) -> tuple[float, float] | None:
    if not motion or not isinstance(motion, dict):
        return None
    try:
        has_vid = float(motion.get("has_video", 0.0))
        start_ms = float(motion.get("active_start_ms", 0.0))
        end_ms = float(motion.get("active_end_ms", 0.0))
    except (TypeError, ValueError):
        return None
    if has_vid >= 0.5 and end_ms > start_ms:
        return (start_ms, end_ms)
    return None


def _safe_f_classif(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores, pvals = f_classif(X, y)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    pvals = np.nan_to_num(pvals, nan=1.0, posinf=1.0, neginf=1.0)
    return scores, pvals


def _load_or_extract_audio_features(
    samples_dir: Path,
    sample_id: str,
    wav_path: Path,
    active_window_ms: tuple[float, float] | None,
    plate_type: str,
    n_aug: int,
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load cached per-sample acoustic features from local ephemeral disk or extract and save."""
    if active_window_ms is not None:
        win_tag = f"{int(round(active_window_ms[0]))}_{int(round(active_window_ms[1]))}"
    else:
        win_tag = "none"
    cache_path = samples_dir / f"{sample_id}.feat_v{FEATURE_VERSION}_{plate_type}_{win_tag}_a{n_aug}.npz"
    if cache_path.exists():
        try:
            with np.load(cache_path) as data:
                base = data["base"].astype(np.float32)
                augs_arr = data["augs"].astype(np.float32)
                if base.ndim == 1 and augs_arr.ndim == 2 and augs_arr.shape[0] == n_aug:
                    return base, [augs_arr[i] for i in range(n_aug)]
        except Exception:
            try:
                cache_path.unlink()
            except Exception:
                pass
    base_audio, aug_audios = extract_features_with_augmentations(
        wav_path,
        active_window_ms=active_window_ms,
        plate_type=plate_type,
        n_aug=n_aug,
        seed=seed,
    )
    try:
        augs_to_save = (
            np.stack(aug_audios).astype(np.float32)
            if aug_audios
            else np.empty((0, base_audio.shape[0]), dtype=np.float32)
        )
        np.savez(cache_path, base=base_audio.astype(np.float32), augs=augs_to_save)
    except Exception:
        pass
    return base_audio, aug_audios


def sanitize_orientation(
    setup_mode: str | None,
    top_face: int | str | None = None,
    front_face: int | str | None = None,
) -> tuple[str, int | None, int | None]:
    mode = (setup_mode or "pattern").strip().lower()
    if mode not in VALID_SETUP_MODES or mode == "pattern":
        return ("pattern", None, None)

    if mode == "face4":
        top: int | None = 4
    else:
        try:
            top = int(top_face) if top_face not in (None, "") else None
        except (TypeError, ValueError):
            top = None
        if top is None or top < 1 or top > 6:
            return ("pattern", None, None)

    front: int | None = None
    if front_face not in (None, ""):
        try:
            f_val = int(front_face)
            if 1 <= f_val <= 6 and f_val not in (top, 7 - top):
                front = f_val
        except (TypeError, ValueError):
            front = None
    return (mode, top, front)


def orientation_to_vector(
    setup_mode: str | None,
    top_face: int | str | None,
    front_face: int | str | None,
    motion: dict[str, Any] | None = None,
) -> np.ndarray:
    """Encode starting die orientation + 3D kinematic axis coupled with camera vertical_ratio (15 dims)."""
    mode, top, front = sanitize_orientation(setup_mode, top_face, front_face)
    if mode == "pattern" or top is None:
        return np.zeros(15, dtype=np.float32)

    is_fixed = 1.0
    is_face4 = 1.0 if top == 4 else 0.0
    has_front = 1.0 if front is not None else 0.0
    bottom = 7 - top

    top_bottom_enc = [
        1.0 if face == top else (0.5 if face == bottom else 0.0)
        for face in range(1, 7)
    ]

    if isinstance(motion, dict) and float(motion.get("has_video", 0.0)) >= 0.5:
        try:
            vr = float(motion.get("vertical_ratio", 0.5))
        except (TypeError, ValueError):
            vr = 0.5
        vr = max(0.0, min(1.0, vr if np.isfinite(vr) else 0.5))
    else:
        vr = 0.5

    if front is not None:
        back = 7 - front
        kinematic_wheel = [
            1.0 if face in (top, bottom) else (vr if face in (front, back) else 1.0 - vr)
            for face in range(1, 7)
        ]
    else:
        kinematic_wheel = [
            1.0 if face in (top, bottom) else 0.5
            for face in range(1, 7)
        ]

    return np.array([is_fixed, is_face4, has_front, *top_bottom_enc, *kinematic_wheel], dtype=np.float32)


def describe_orientation(
    setup_mode: str | None,
    top_face: int | str | None = None,
    front_face: int | str | None = None,
) -> dict[str, Any]:
    mode, top, front = sanitize_orientation(setup_mode, top_face, front_face)
    if mode == "pattern" or top is None:
        return {
            "setup_mode": "pattern",
            "top_face": None,
            "front_face": None,
            "label": "หน้าลาย (ตามรอบก่อน)",
            "axis_hint": None,
        }
    bottom = 7 - top
    if front is None:
        return {
            "setup_mode": mode,
            "top_face": top,
            "front_face": None,
            "label": f"ตั้งหน้า {top} (ไม่ระบุหน้าหัน)",
            "axis_hint": f"บน-ล่าง {{{top},{bottom}}}",
        }
    back = 7 - front
    sides = [f for f in range(1, 7) if f not in (top, bottom, front, back)]
    pitch_axis = f"{{{top},{front},{bottom},{back}}}"
    roll_axis = f"{{{top},{sides[0]},{bottom},{sides[1]}}}"
    return {
        "setup_mode": mode,
        "top_face": top,
        "front_face": front,
        "label": f"ตั้งหน้า {top} หัน {front}",
        "axis_hint": f"แกนขึ้น-ลง {pitch_axis} • แกนข้าง {roll_axis}",
    }


def build_feature_vector(
    audio_vec: np.ndarray,
    motion: dict[str, Any] | None,
    prev_dice: list[int] | None,
    dice_type: str | None = None,
    plate_type: str | None = None,
    setup_mode: str | None = "pattern",
    top_face: int | str | None = None,
    front_face: int | str | None = None,
) -> np.ndarray:
    """Fuse audio, camera shake motion, previous-roll context, equipment, and 3D orientation."""
    vec = np.concatenate(
        [
            audio_vec.astype(np.float32),
            motion_to_vector(motion),
            prev_dice_to_vector(prev_dice),
            equipment_to_vector(dice_type, plate_type),
            orientation_to_vector(setup_mode, top_face, front_face, motion=motion),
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


def _make_soft_voting_ensemble(lr_c: float = 0.5, n_trees: int = 90) -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=n_trees, random_state=42, class_weight="balanced", n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=n_trees, random_state=42, class_weight="balanced", n_jobs=1)),
            ("lr", LogisticRegression(max_iter=1000, C=lr_c, class_weight="balanced", random_state=42)),
        ],
        voting="soft",
    )


def _compute_recency_weights(n: int, enabled: bool) -> np.ndarray:
    """Exponential recency weights from 0.45 (oldest) to 1.0 (newest)."""
    if not enabled or n <= 1:
        return np.ones(n, dtype=np.float32)
    return np.exp(np.linspace(math.log(0.45), 0.0, n)).astype(np.float32)


def _engine_model_paths(user_id: str, engine: str = "v5") -> tuple[Path, Path, str, str]:
    eng = sanitize_engine(engine)
    paths = _user_paths(user_id)
    if eng == "v4.2":
        return (
            paths["model_dir"] / "hilo_model_v42.joblib",
            paths["model_dir"] / "model_status_v42.json",
            f"{_remote_prefix(user_id)}/models/hilo_model_v42.joblib",
            f"{_remote_prefix(user_id)}/models/model_status_v42.json",
        )
    return (
        paths["model_path"],
        paths["model_meta_path"],
        f"{_remote_prefix(user_id)}/models/hilo_model.joblib",
        f"{_remote_prefix(user_id)}/models/model_status.json",
    )


def _set_cached_model(user_id: str, mtime: float, bundle: dict[str, Any], engine: str = "v5") -> None:
    key = f"{user_id}:{sanitize_engine(engine)}"
    if key in _MODEL_CACHE:
        _MODEL_CACHE.pop(key)
    elif len(_MODEL_CACHE) >= _MAX_CACHED_MODELS:
        oldest_key = next(iter(_MODEL_CACHE))
        _MODEL_CACHE.pop(oldest_key, None)
    _MODEL_CACHE[key] = {"mtime": mtime, "bundle": bundle}


def _load_model_bundle(user_id: str, engine: str = "v5") -> dict[str, Any]:
    eng = sanitize_engine(engine)
    model_path, _, _, _ = _engine_model_paths(user_id, eng)
    mtime = model_path.stat().st_mtime
    key = f"{user_id}:{eng}"
    cached = _MODEL_CACHE.get(key)
    if cached is not None and cached["mtime"] == mtime:
        return cached["bundle"]
    bundle = joblib.load(model_path)
    _set_cached_model(user_id, mtime, bundle, eng)
    return bundle


def _remote_prefix(user_id: str) -> str:
    return f"users/{user_id}"


def load_metadata(user_id: str) -> list[dict[str, Any]]:
    meta_path = _user_paths(user_id)["meta_path"]
    sync_download_file(meta_path, f"{_remote_prefix(user_id)}/metadata.json")
    if not meta_path.exists():
        return []
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_all_users_metadata(usernames: list[str]) -> list[dict[str, Any]]:
    """Aggregate metadata across all users from Supabase Storage (Admin-only)."""
    combined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for u in usernames:
        if not u or u in seen:
            continue
        seen.add(u)
        try:
            meta_path = _user_paths(u)["meta_path"]
            sync_download_file(meta_path, f"{_remote_prefix(u)}/metadata.json", force=True)
            if not meta_path.exists():
                continue
            rows = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict):
                    item = dict(row)
                    item["owner"] = u
                    combined.append(item)
        except Exception:
            continue
    combined.sort(key=lambda it: str(it.get("created_at", "")))
    return combined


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
    dice_type: str = "opaque",
    plate_type: str = "clay",
    setup_mode: str = "pattern",
    top_face: int | None = None,
    front_face: int | None = None,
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
    clean_dice_type, clean_plate_type = sanitize_equipment(dice_type, plate_type)
    clean_mode, clean_top, clean_front = sanitize_orientation(setup_mode, top_face, front_face)
    pred = predicted_hilo if predicted_hilo in ("low", "high") else None
    prediction_correct = (pred == hilo_binary) if pred is not None else None

    record = {
        "id": sample_id,
        "dice": sorted(dice),
        "sum": sum(dice),
        "outcome": outcome,
        "hilo_binary": hilo_binary,
        "note": note,
        "dice_type": clean_dice_type,
        "plate_type": clean_plate_type,
        "setup_mode": clean_mode,
        "top_face": clean_top,
        "front_face": clean_front,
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
    for cache_file in paths["samples_dir"].glob(f"{sample_id}.feat_*.npz"):
        try:
            cache_file.unlink()
        except Exception:
            pass
    delete_object(f"{_remote_prefix(user_id)}/samples/{sample_id}.wav")
    save_metadata(user_id, new_items)
    return True


def train_models(
    user_id: str,
    pool_usernames: list[str] | None = None,
    use_augmentation: bool = True,
    use_recency: bool = True,
    engine: str = "v5",
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Train multimodal ensemble models for the selected engine slot ("v5" or locked "v4.2").

    - "v5": Stage-2 Brain (full/selected/hgb/mlp/pca + optional augmentation & recency)
    - "v4.2": Strictly locked formula (full/selected/pca only, NO augmentation/recency/MLP/HGB)
    """
    def _report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(pct, stage)
            except Exception:
                pass

    eng = sanitize_engine(engine)
    if eng == "v4.2":
        use_augmentation = False
        use_recency = False

    _report(5, "กำลังโหลดข้อมูลเสียง...")
    model_path, model_meta_path, remote_model, remote_meta = _engine_model_paths(user_id, eng)
    is_global = bool(pool_usernames)
    if is_global and pool_usernames is not None:
        items = load_all_users_metadata(pool_usernames)
    else:
        items = [{**it, "owner": user_id} for it in load_metadata(user_id)]

    items.sort(key=lambda it: str(it.get("created_at", "")))

    if len(items) < 6:
        raise ValueError("ต้องมีข้อมูลเสียงอย่างน้อย 6 ตัวอย่างก่อนเริ่มเทรนโมเดลครับ")

    n_aug = 0 if not use_augmentation else 1

    X_list: list[np.ndarray] = []
    X_aug_groups: list[list[np.ndarray]] = []
    y_hilo: list[str] = []
    y_outcome: list[str] = []
    y_faces: list[list[int]] = []
    is_mistake: list[bool] = []
    multimodal_count = 0
    source_users_set: set[str] = set()

    audio_dim = 0
    total_items = len(items)
    for idx, it in enumerate(items):
        if idx == 0 or (idx + 1) % 3 == 0 or idx + 1 == total_items:
            pct = 8 + int(20 * (idx + 1) / max(total_items, 1))
            _report(pct, f"กำลังวิเคราะห์ไฟล์เสียง ({idx + 1}/{total_items})...")
        owner = str(it.get("owner") or user_id)
        try:
            owner_paths = _user_paths(owner)
            wav_path = owner_paths["samples_dir"] / it["file"]
            sync_download_file(wav_path, f"{_remote_prefix(owner)}/samples/{it['file']}")
            if not wav_path.exists():
                continue
            motion = it.get("motion")
            prev_dice = it.get("prev_dice")
            d_type, p_type = sanitize_equipment(it.get("dice_type"), it.get("plate_type"))
            sample_id = str(it.get("id") or Path(str(it["file"])).stem)
            base_audio, aug_audios = _load_or_extract_audio_features(
                owner_paths["samples_dir"],
                sample_id,
                wav_path,
                active_window_ms=_extract_active_window(motion),
                plate_type=p_type,
                n_aug=n_aug,
                seed=42 + idx,
            )
        except Exception:
            if is_global:
                continue
            raise
        audio_dim = int(base_audio.shape[0])
        source_users_set.add(owner)
        if isinstance(motion, dict) and float(motion.get("has_video", 0.0)) >= 0.5:
            multimodal_count += 1
        s_mode = it.get("setup_mode")
        s_top = it.get("top_face")
        s_front = it.get("front_face")
        fused_base = build_feature_vector(base_audio, motion, prev_dice, d_type, p_type, s_mode, s_top, s_front)
        fused_augs = [
            build_feature_vector(aug_audio, motion, prev_dice, d_type, p_type, s_mode, s_top, s_front)
            for aug_audio in aug_audios
        ]
        X_list.append(fused_base)
        X_aug_groups.append(fused_augs)
        y_hilo.append(it["hilo_binary"])
        y_outcome.append(it["outcome"])
        dice_set = set(it["dice"])
        y_faces.append([1 if face in dice_set else 0 for face in range(1, 7)])
        is_mistake.append(it.get("prediction_correct") is False)

    source_users = sorted(source_users_set)
    scope = "global" if is_global else "personal"
    mistake_samples_count = sum(1 for m in is_mistake if m)

    if len(X_list) < 6:
        raise ValueError("ไฟล์เสียงที่ใช้งานได้มีน้อยกว่า 6 ตัวอย่าง")

    X = np.vstack(X_list)
    y_arr = np.array(y_hilo)
    Y_faces = np.array(y_faces, dtype=np.int32)
    mistake_arr = np.array(is_mistake, dtype=bool)

    if len(set(y_hilo)) < 2:
        raise ValueError("ต้องมีข้อมูลทั้งฝั่ง 'ต่ำ' และ 'สูง' อย่างน้อยอย่างละ 1 ตัวอย่างครับ")

    n_samples = X.shape[0]
    recency_w = _compute_recency_weights(n_samples, use_recency)
    if eng == "v5" and mistake_samples_count > 0:
        sample_w = np.where(mistake_arr, recency_w * 1.85, recency_w).astype(np.float32)
    else:
        sample_w = recency_w
    k_best = min(28, X.shape[1])

    min_class_count = min(y_hilo.count("low"), y_hilo.count("high"))
    cv_splitter = None
    if min_class_count >= 3:
        n_splits = min(3, min_class_count)
        cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        min_train_fold = n_samples - math.ceil(n_samples / n_splits)
    else:
        min_train_fold = n_samples

    def _build_training_fold(train_idx: np.ndarray, include_aug: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = [X[train_idx]]
        ys: list[str] = list(y_arr[train_idx])
        ws: list[float] = list(sample_w[train_idx].astype(float))
        if include_aug:
            for i in train_idx:
                for aug_vec in X_aug_groups[int(i)]:
                    xs.append(aug_vec.reshape(1, -1))
                    ys.append(str(y_arr[int(i)]))
                    ws.append(float(0.65 * sample_w[int(i)]))
        return np.vstack(xs), np.array(ys), np.array(ws, dtype=np.float32)

    def _make_candidate(name: str, cv_mode: bool = False) -> Pipeline:
        n_trees = 45 if cv_mode else 90
        hgb_iters = 50 if cv_mode else 100
        mlp_hidden = (48, 24) if cv_mode else (64, 32)
        mlp_iters = 180 if cv_mode else 300
        if name == "full_ensemble":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", _make_soft_voting_ensemble(lr_c=0.5, n_trees=n_trees)),
                ]
            )
        if name == "selected_ensemble":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("select", SelectKBest(score_func=_safe_f_classif, k=k_best)),
                    ("clf", _make_soft_voting_ensemble(lr_c=0.3, n_trees=n_trees)),
                ]
            )
        if name == "hgb_ensemble":
            leaf = max(2, min(8, max(2, min_train_fold // 6)))
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("select", SelectKBest(score_func=_safe_f_classif, k=k_best)),
                    (
                        "clf",
                        VotingClassifier(
                            estimators=[
                                (
                                    "hgb",
                                    HistGradientBoostingClassifier(
                                        max_iter=hgb_iters,
                                        max_depth=4,
                                        learning_rate=0.06,
                                        min_samples_leaf=leaf,
                                        l2_regularization=1.0,
                                        early_stopping=False,
                                        random_state=42,
                                    ),
                                ),
                                (
                                    "et",
                                    ExtraTreesClassifier(
                                        n_estimators=n_trees,
                                        random_state=42,
                                        class_weight="balanced",
                                        n_jobs=1,
                                    ),
                                ),
                                (
                                    "lr",
                                    LogisticRegression(
                                        max_iter=1000,
                                        C=0.3,
                                        class_weight="balanced",
                                        random_state=42,
                                    ),
                                ),
                            ],
                            voting="soft",
                        ),
                    ),
                ]
            )
        if name == "mlp_neural":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("select", SelectKBest(score_func=_safe_f_classif, k=k_best)),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=mlp_hidden,
                            activation="relu",
                            alpha=0.02,
                            max_iter=mlp_iters,
                            early_stopping=False,
                            random_state=42,
                        ),
                    ),
                ]
            )
        n_comp = min(10, max(2, min_train_fold - 2), X.shape[1])
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_comp, random_state=42)),
                (
                    "clf",
                    VotingClassifier(
                        estimators=[
                            ("et", ExtraTreesClassifier(n_estimators=n_trees, random_state=42, class_weight="balanced", n_jobs=1)),
                            ("lr", LogisticRegression(max_iter=1000, C=0.3, class_weight="balanced", random_state=42)),
                        ],
                        voting="soft",
                    ),
                ),
            ]
        )

    def _fit_candidate(
        name: str,
        pipe: Pipeline,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        sw_tr: np.ndarray,
        train_idx_orig: np.ndarray,
    ) -> None:
        if name == "mlp_neural":
            X_fit, y_fit = X_tr, y_tr
            if use_recency and len(train_idx_orig) >= 8:
                sorted_orig = np.sort(train_idx_orig)
                recent_n = max(1, len(sorted_orig) // 4)
                recent_idx = sorted_orig[-recent_n:]
                X_fit = np.vstack([X_fit, X[recent_idx]])
                y_fit = np.concatenate([y_fit, y_arr[recent_idx]])
            if eng == "v5":
                err_idx = [int(i) for i in train_idx_orig if mistake_arr[int(i)]]
                if err_idx:
                    X_fit = np.vstack([X_fit, X[err_idx]])
                    y_fit = np.concatenate([y_fit, y_arr[err_idx]])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                pipe.fit(X_fit, y_fit)
        elif name == "full_ensemble":
            pipe.fit(X_tr, y_tr)
        else:
            if use_recency or use_augmentation or (eng == "v5" and mistake_samples_count > 0):
                pipe.fit(X_tr, y_tr, clf__sample_weight=sw_tr)
            else:
                pipe.fit(X_tr, y_tr)

    candidate_names: list[str] = ["full_ensemble", "selected_ensemble"]
    if eng == "v5" and n_samples >= 10:
        candidate_names.extend(["hgb_ensemble", "mlp_neural"])
    if n_samples >= 15 and min_train_fold >= 10 and min(10, min_train_fold - 2, X.shape[1]) >= 2:
        candidate_names.append("compact_pca")

    # Leak-free Cross-Validation Leaderboard (val_idx strictly uses ORIGINAL un-augmented audio)
    candidate_scores: dict[str, float] = {}
    n_cands = max(len(candidate_names), 1)
    for c_idx, name in enumerate(candidate_names):
        _report(32 + int(38 * c_idx / n_cands), f"กำลังแข่งโมเดล {name}...")
        is_baseline = name == "full_ensemble"
        if cv_splitter is not None:
            fold_accs: list[float] = []
            for train_idx, val_idx in cv_splitter.split(X, y_arr):
                pipe = _make_candidate(name, cv_mode=True)
                if is_baseline:
                    pipe.fit(X[train_idx], y_arr[train_idx])
                else:
                    X_tr, y_tr, sw_tr = _build_training_fold(train_idx, include_aug=use_augmentation)
                    _fit_candidate(name, pipe, X_tr, y_tr, sw_tr, train_idx)
                fold_accs.append(float(accuracy_score(y_arr[val_idx], pipe.predict(X[val_idx]))))
            candidate_scores[name] = float(np.mean(fold_accs))
        else:
            all_idx = np.arange(n_samples)
            pipe = _make_candidate(name, cv_mode=True)
            if is_baseline:
                pipe.fit(X, y_arr)
            else:
                X_tr, y_tr, sw_tr = _build_training_fold(all_idx, include_aug=use_augmentation)
                _fit_candidate(name, pipe, X_tr, y_tr, sw_tr, all_idx)
            candidate_scores[name] = float(accuracy_score(y_arr, pipe.predict(X)))

    baseline_cv_acc = candidate_scores["full_ensemble"]
    best_strategy = max(candidate_scores, key=candidate_scores.get)
    best_score = candidate_scores[best_strategy]

    # If tied within 0.005 of unregularized baseline, prefer best v4/v5 candidate for better generalization
    if best_strategy == "full_ensemble":
        non_base = {k: v for k, v in candidate_scores.items() if k != "full_ensemble"}
        if non_base:
            alt_best = max(non_base, key=non_base.get)
            if non_base[alt_best] >= baseline_cv_acc - 0.005:
                best_strategy = alt_best
                best_score = non_base[alt_best]

    # Fit winning High/Low model on full dataset
    _report(75, "กำลังฝึกโมเดลหลักที่ชนะ (สูง/ต่ำ)...")
    all_idx = np.arange(n_samples)
    hilo_pipe = _make_candidate(best_strategy, cv_mode=False)
    if best_strategy == "full_ensemble":
        hilo_pipe.fit(X, y_arr)
        augmented_train_samples = n_samples
    else:
        X_full, y_full, sw_full = _build_training_fold(all_idx, include_aug=use_augmentation)
        _fit_candidate(best_strategy, hilo_pipe, X_full, y_full, sw_full, all_idx)
        augmented_train_samples = int(X_full.shape[0])
    hilo_cv_acc = best_score

    # Modality weights breakdown via lightweight ExtraTrees on scaled original features
    X_scaled = StandardScaler().fit_transform(X)
    imp_clf = ExtraTreesClassifier(n_estimators=60, random_state=42, class_weight="balanced", n_jobs=1)
    if use_recency:
        imp_clf.fit(X_scaled, y_arr, sample_weight=recency_w)
    else:
        imp_clf.fit(X_scaled, y_arr)
    importances = imp_clf.feature_importances_
    m_end = audio_dim + len(MOTION_KEYS)
    p_end = m_end + 9
    e_end = p_end + 6
    o_end = e_end + 15
    raw_weights = {
        "audio": float(np.sum(importances[:audio_dim])),
        "motion": float(np.sum(importances[audio_dim:m_end])),
        "prev_dice": float(np.sum(importances[m_end:p_end])),
        "equipment": float(np.sum(importances[p_end:e_end])),
        "orientation": float(np.sum(importances[e_end:o_end])),
    }
    total_w = sum(raw_weights.values())
    if total_w > 1e-8:
        pct_raw = {k: (v / total_w) * 100.0 for k, v in raw_weights.items()}
        modality_weights = {k: int(round(v)) for k, v in pct_raw.items()}
        diff = 100 - sum(modality_weights.values())
        if diff != 0:
            top_k = max(modality_weights, key=modality_weights.get)
            modality_weights[top_k] = max(0, modality_weights[top_k] + diff)
    else:
        modality_weights = {"audio": 45, "motion": 25, "prev_dice": 10, "equipment": 10, "orientation": 10}

    # 2. Detailed Outcome model (low / high / eleven / triple)
    if len(set(y_outcome)) >= 2:
        outcome_clf: Any = _make_soft_voting_ensemble(lr_c=0.3)
    else:
        outcome_clf = RandomForestClassifier(n_estimators=90, random_state=42, class_weight="balanced", n_jobs=1)

    if best_strategy in ("selected_ensemble", "hgb_ensemble", "mlp_neural"):
        outcome_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=_safe_f_classif, k=k_best)),
                ("clf", outcome_clf),
            ]
        )
    else:
        outcome_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", outcome_clf),
            ]
        )
    if use_recency or (eng == "v5" and mistake_samples_count > 0):
        outcome_pipe.fit(X, y_outcome, clf__sample_weight=sample_w)
    else:
        outcome_pipe.fit(X, y_outcome)

    # 3. Per-face (1..6) multi-label classifier
    _report(85, "กำลังฝึกโมเดลทำนายหน้าลูกเต๋า 1-6...")
    if eng == "v5":
        face_xs: list[np.ndarray] = [X]
        face_ys: list[np.ndarray] = [Y_faces]
        if use_augmentation:
            for i in range(n_samples):
                for aug_vec in X_aug_groups[i]:
                    face_xs.append(aug_vec.reshape(1, -1))
                    face_ys.append(Y_faces[i : i + 1])
        if mistake_samples_count > 0:
            err_indices = np.where(mistake_arr)[0]
            face_xs.append(X[err_indices])
            face_ys.append(Y_faces[err_indices])
        X_face_fit = np.vstack(face_xs)
        Y_face_fit = np.vstack(face_ys)
        face_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    OneVsRestClassifier(
                        VotingClassifier(
                            estimators=[
                                ("et", ExtraTreesClassifier(n_estimators=60, random_state=42, class_weight="balanced", n_jobs=1)),
                                ("lr", LogisticRegression(max_iter=1000, C=0.4, class_weight="balanced", random_state=42)),
                            ],
                            voting="soft",
                        )
                    ),
                ),
            ]
        )
        face_pipe.fit(X_face_fit, Y_face_fit)
    else:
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

    sorted_scores = dict(
        sorted(
            ((k, round(v, 4)) for k, v in candidate_scores.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    bundle = {
        "feature_version": FEATURE_VERSION,
        "engine": eng,
        "brain_stage": eng,
        "scope": scope,
        "source_users": source_users,
        "source_user_count": len(source_users),
        "selected_strategy": best_strategy,
        "baseline_cv_accuracy": round(baseline_cv_acc, 4),
        "candidate_scores": sorted_scores,
        "use_augmentation": use_augmentation,
        "use_recency": use_recency,
        "augmented_train_samples": augmented_train_samples,
        "mistake_samples_count": mistake_samples_count if eng == "v5" else 0,
        "modality_weights": modality_weights,
        "hilo_model": hilo_pipe,
        "outcome_model": outcome_pipe,
        "face_model": face_pipe,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "num_samples": len(X_list),
        "multimodal_samples": multimodal_count,
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
    }
    _report(94, "กำลังบันทึกและอัปโหลดโมเดลขึ้นคลาวด์...")
    joblib.dump(bundle, model_path)
    _set_cached_model(user_id, model_path.stat().st_mtime, bundle, eng)
    sync_upload_file(model_path, remote_model, "application/octet-stream")

    status_payload = {
        "ready": True,
        "feature_version": FEATURE_VERSION,
        "engine": eng,
        "brain_stage": eng,
        "scope": scope,
        "source_users": source_users,
        "source_user_count": len(source_users),
        "selected_strategy": best_strategy,
        "baseline_cv_accuracy": round(baseline_cv_acc, 4),
        "candidate_scores": sorted_scores,
        "use_augmentation": use_augmentation,
        "use_recency": use_recency,
        "augmented_train_samples": augmented_train_samples,
        "mistake_samples_count": mistake_samples_count if eng == "v5" else 0,
        "modality_weights": modality_weights,
        "num_samples": len(X_list),
        "multimodal_samples": multimodal_count,
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
        "trained_at": bundle["trained_at"],
    }
    model_meta_path.write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    sync_upload_file(model_meta_path, remote_meta, "application/json")
    _report(100, "เทรนเสร็จสมบูรณ์")

    return {
        "status": "trained",
        "feature_version": FEATURE_VERSION,
        "engine": eng,
        "brain_stage": eng,
        "scope": scope,
        "source_users": source_users,
        "source_user_count": len(source_users),
        "selected_strategy": best_strategy,
        "baseline_cv_accuracy": round(baseline_cv_acc, 4),
        "candidate_scores": sorted_scores,
        "use_augmentation": use_augmentation,
        "use_recency": use_recency,
        "augmented_train_samples": augmented_train_samples,
        "mistake_samples_count": mistake_samples_count if eng == "v5" else 0,
        "modality_weights": modality_weights,
        "num_samples": len(X_list),
        "multimodal_samples": multimodal_count,
        "hilo_cv_accuracy": round(hilo_cv_acc, 4),
        "trained_at": bundle["trained_at"],
    }


def get_model_status(user_id: str, engine: str = "v5") -> dict[str, Any]:
    eng = sanitize_engine(engine)
    model_path, model_meta_path, _, remote_meta = _engine_model_paths(user_id, eng)
    sync_download_file(model_meta_path, remote_meta)
    if model_meta_path.exists():
        try:
            meta = json.loads(model_meta_path.read_text(encoding="utf-8"))
            version = meta.get("feature_version")
            return {
                "ready": bool(meta.get("ready", True)),
                "engine": eng,
                "brain_stage": meta.get("brain_stage") or eng,
                "scope": meta.get("scope", "personal"),
                "source_users": meta.get("source_users", []),
                "source_user_count": meta.get("source_user_count", 0),
                "num_samples": meta.get("num_samples", 0),
                "multimodal_samples": meta.get("multimodal_samples", 0),
                "hilo_cv_accuracy": meta.get("hilo_cv_accuracy"),
                "baseline_cv_accuracy": meta.get("baseline_cv_accuracy"),
                "candidate_scores": meta.get("candidate_scores"),
                "use_augmentation": meta.get("use_augmentation"),
                "use_recency": meta.get("use_recency"),
                "augmented_train_samples": meta.get("augmented_train_samples"),
                "mistake_samples_count": meta.get("mistake_samples_count", 0),
                "selected_strategy": meta.get("selected_strategy"),
                "modality_weights": meta.get("modality_weights"),
                "trained_at": meta.get("trained_at"),
                "feature_version": version,
                "needs_retrain": version != FEATURE_VERSION,
            }
        except Exception:
            pass
    if not model_path.exists():
        return {
            "ready": False,
            "engine": eng,
            "brain_stage": None,
            "scope": "personal",
            "source_users": [],
            "source_user_count": 0,
            "num_samples": 0,
            "multimodal_samples": 0,
            "hilo_cv_accuracy": None,
            "baseline_cv_accuracy": None,
            "candidate_scores": None,
            "use_augmentation": None,
            "use_recency": None,
            "augmented_train_samples": None,
            "selected_strategy": None,
            "modality_weights": None,
            "trained_at": None,
            "feature_version": None,
            "needs_retrain": False,
        }
    return {
        "ready": True,
        "engine": eng,
        "brain_stage": None,
        "scope": "personal",
        "source_users": [],
        "source_user_count": 0,
        "num_samples": 0,
        "multimodal_samples": 0,
        "hilo_cv_accuracy": None,
        "baseline_cv_accuracy": None,
        "candidate_scores": None,
        "use_augmentation": None,
        "use_recency": None,
        "augmented_train_samples": None,
        "selected_strategy": None,
        "modality_weights": None,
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
    dice_type: str = "opaque",
    plate_type: str = "clay",
    setup_mode: str = "pattern",
    top_face: int | None = None,
    front_face: int | None = None,
    engine: str = "v5",
) -> dict[str, Any]:
    eng = sanitize_engine(engine)
    paths = _user_paths(user_id)
    model_path, _, remote_model, _ = _engine_model_paths(user_id, eng)
    sync_download_file(model_path, remote_model)
    if not model_path.exists():
        raise ValueError(f"ยังไม่มีโมเดล {eng} กรุณากดเทรนโมเดล {eng} ในแท็บ 2 ก่อนครับ")

    bundle = _load_model_bundle(user_id, eng)
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"อัปเกรดระบบแล้ว กรุณากดเทรนโมเดล {eng} ใหม่อีกครั้งครับ")

    clean_dice_type, clean_plate_type = sanitize_equipment(dice_type, plate_type)
    clean_mode, clean_top, clean_front = sanitize_orientation(setup_mode, top_face, front_face)
    wav_bytes = convert_to_wav_16k(raw_bytes, filename=filename)
    tmp_path = paths["model_dir"] / f"_tmp_{uuid.uuid4().hex[:8]}.wav"
    try:
        tmp_path.write_bytes(wav_bytes)
        audio_feats, audio_diag = extract_features_and_diagnostics(
            tmp_path,
            active_window_ms=_extract_active_window(motion),
            plate_type=clean_plate_type,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    feats = build_feature_vector(
        audio_feats,
        motion,
        prev_dice,
        clean_dice_type,
        clean_plate_type,
        clean_mode,
        clean_top,
        clean_front,
    ).reshape(1, -1)

    hilo_model: Pipeline = bundle["hilo_model"]
    outcome_model: Pipeline = bundle["outcome_model"]
    face_model: Pipeline = bundle["face_model"]

    # Raw High / Low probabilities from ensemble
    hilo_classes = list(hilo_model.classes_)
    hilo_probs_raw = hilo_model.predict_proba(feats)[0]
    raw_hilo_map = {cls: float(p) for cls, p in zip(hilo_classes, hilo_probs_raw)}
    p_high_model = raw_hilo_map.get("high", 1.0 - raw_hilo_map.get("low", 0.5))

    # Detailed outcome probabilities
    out_classes = list(outcome_model.classes_)
    out_probs_raw = outcome_model.predict_proba(feats)[0]
    outcome_probs = {cls: round(float(p), 4) for cls, p in zip(out_classes, out_probs_raw)}

    # Raw per-face (1..6) probabilities
    face_probs_raw = face_model.predict_proba(feats)[0]
    raw_face_probs = {str(face): round(float(p), 4) for face, p in zip(range(1, 7), face_probs_raw)}

    # Raw agreement check BEFORE Joint Bayes fusion
    raw_face_weight_sum = sum(raw_face_probs.values()) + 1e-6
    raw_expected_sum = 3.0 * sum(face * raw_face_probs[str(face)] for face in range(1, 7)) / raw_face_weight_sum
    model_side = "high" if p_high_model >= 0.5 else "low"
    raw_face_side = "high" if raw_expected_sum >= 10.5 else "low"
    models_agree = model_side == raw_face_side

    # Exact 56-combo (216-outcome) Joint Bayes Inference
    jb = _joint_bayes_3dice(p_high_model, raw_face_probs, outcome_probs)

    if eng == "v5":
        p_high_final = round(float(jb["p_high_joint"]), 4)
        p_low_final = round(float(jb["p_low_joint"]), 4)
        hilo_probs = {"low": p_low_final, "high": p_high_final}
        hilo_pred = jb["hilo_pred"]
        face_probs = jb["joint_face_probs"]
        expected_sum = round(float(jb["expected_sum"]), 2)
        ranked_faces = jb["ranked_faces"]
        best_combo = jb["best_combo"]
    else:
        # Locked v4.2 original formula (with tier + best_combo attached for consistent UI)
        face_probs = raw_face_probs
        expected_sum = round(raw_expected_sum, 2)
        p_high_face = 1.0 / (1.0 + math.exp(-(expected_sum - 10.5) / 1.8))
        p_high_final = round(0.80 * p_high_model + 0.20 * p_high_face, 4)
        p_low_final = round(1.0 - p_high_final, 4)
        hilo_probs = {"low": p_low_final, "high": p_high_final}
        hilo_pred = "high" if p_high_final >= p_low_final else "low"
        ranked_faces = sorted(
            [
                {
                    "face": int(k),
                    "probability": v,
                    "tier": _face_confidence_tier(v),
                }
                for k, v in face_probs.items()
            ],
            key=lambda x: x["probability"],
            reverse=True,
        )
        best_combo = jb["best_combo"]

    confidence_score = round(abs(p_high_final - p_low_final) * 100.0, 1)
    if confidence_score >= 35.0:
        confidence_level = "สูง"
    elif confidence_score >= 15.0:
        confidence_level = "ปานกลาง"
    else:
        confidence_level = "ต่ำ (สูสี)"

    # Smart skip-round recommendation
    sig_q = audio_diag.get("signal_quality", "good")
    if sig_q == "too_short":
        recommendation = {"action": "skip", "label": "แนะนำ: ข้ามรอบนี้", "reason": "เสียงสั้นเกินไป อาจอัดไม่ทันช่วงเขย่า/หยุด"}
    elif sig_q == "quiet":
        recommendation = {"action": "skip", "label": "แนะนำ: ข้ามรอบนี้", "reason": "เสียงเบาเกินไป สัญญาณรบกวนอาจกลบเสียงลูกเต๋า"}
    elif confidence_score < 12.0:
        recommendation = {"action": "skip", "label": "แนะนำ: ข้ามรอบนี้", "reason": "ความน่าจะเป็นสูง-ต่ำสูสีกันมากเกินไป"}
    elif not models_agree and confidence_score < 22.0:
        recommendation = {"action": "skip", "label": "แนะนำ: ข้ามรอบนี้", "reason": "ผลสูง-ต่ำกับแต้มคาดการณ์หน้า 1-6 ขัดแย้งกัน"}
    else:
        side_th = "สูง" if hilo_pred == "high" else "ต่ำ"
        reason = (
            "สัญญาณชัดและชุดลูก 3 ลูกสอดคล้องกับสูง-ต่ำ"
            if eng == "v5" and models_agree
            else ("สัญญาณชัดและโมเดลสอดคล้องกัน" if models_agree else f"สัญญาณฝั่ง{side_th}ชัดกว่าแต้มรวมเฉลี่ย")
        )
        recommendation = {"action": hilo_pred, "label": f"แนะนำ: {side_th}", "reason": reason}

    shake_profile = summarize_shake_profile(motion, audio_diag)

    return {
        "engine": eng,
        "hilo_prediction": hilo_pred,
        "hilo_probabilities": hilo_probs,
        "outcome_probabilities": outcome_probs,
        "face_probabilities": face_probs,
        "top_1_die": ranked_faces[0],
        "top_3_dice": ranked_faces[:3],
        "best_combo": best_combo,
        "mistake_samples_count": bundle.get("mistake_samples_count", 0),
        "confidence_score": confidence_score,
        "confidence_level": confidence_level,
        "expected_sum": expected_sum,
        "models_agree": models_agree,
        "recommendation": recommendation,
        "modality_weights": bundle.get("modality_weights"),
        "selected_strategy": bundle.get("selected_strategy"),
        "equipment": {"dice_type": clean_dice_type, "plate_type": clean_plate_type},
        "orientation": describe_orientation(clean_mode, clean_top, clean_front),
        "shake_profile": shake_profile,
        "audio_diagnostics": audio_diag,
    }
