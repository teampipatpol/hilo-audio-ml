"""Post-prediction notification helper supporting LINE Messaging API and Telegram Bot.

Stdlib-only (zero extra dependencies).
- Per-user config persisted in Supabase private Storage (`users/{user_id}/notify_config.json`)
- Cached in RAM with thread safety so POST /api/predict stays fast
- Dispatched in a daemon background thread so notifications never slow down or fail predictions
- Never exposes raw tokens via public API responses
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .storage import sync_download_file, sync_upload_file

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

_USER_ID_RE = re.compile(r"^[a-z0-9_-]{3,24}$")
_NOTIFY_LOCK = threading.Lock()
_NOTIFY_CACHE: dict[str, dict[str, Any]] = {}

_DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "only_actionable": False,
    "line_enabled": False,
    "line_channel_access_token": "",
    "line_to_id": "",
    "telegram_enabled": False,
    "telegram_bot_token": "",
    "telegram_chat_id": "",
}


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not _USER_ID_RE.fullmatch(user_id):
        raise ValueError("Invalid user identifier")
    return user_id


def _config_paths(user_id: str) -> tuple[Path, str]:
    uid = _validate_user_id(user_id)
    user_dir = DATA_DIR / "users" / uid
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir / "notify_config.json", f"users/{uid}/notify_config.json"


def _mask_token(token: str) -> str:
    raw = (token or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "****"
    return f"{raw[:4]}...{raw[-4:]}"


def _normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(_DEFAULT_CONFIG)
    if not isinstance(raw, dict):
        return cfg
    cfg["enabled"] = bool(raw.get("enabled", False))
    cfg["only_actionable"] = bool(raw.get("only_actionable", False))
    cfg["line_enabled"] = bool(raw.get("line_enabled", False))
    cfg["line_channel_access_token"] = str(raw.get("line_channel_access_token") or "").strip()
    cfg["line_to_id"] = str(raw.get("line_to_id") or "").strip()
    cfg["telegram_enabled"] = bool(raw.get("telegram_enabled", False))
    cfg["telegram_bot_token"] = str(raw.get("telegram_bot_token") or "").strip()
    cfg["telegram_chat_id"] = str(raw.get("telegram_chat_id") or "").strip()
    return cfg


def _load_notify_config(user_id: str, force_download: bool = False) -> dict[str, Any]:
    uid = _validate_user_id(user_id)
    if not force_download:
        with _NOTIFY_LOCK:
            cached = _NOTIFY_CACHE.get(uid)
            if cached is not None:
                return dict(cached)
    local_path, remote_key = _config_paths(uid)
    try:
        sync_download_file(local_path, remote_key, force=force_download)
    except Exception:
        pass
    data: dict[str, Any] = {}
    if local_path.exists():
        try:
            loaded = json.loads(local_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    cfg = _normalize_config(data)
    with _NOTIFY_LOCK:
        _NOTIFY_CACHE[uid] = dict(cfg)
    return dict(cfg)


def _effective_credentials(cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    line_token = str(cfg.get("line_channel_access_token") or "").strip() or os.environ.get(
        "LINE_CHANNEL_ACCESS_TOKEN", ""
    ).strip()
    line_to = str(cfg.get("line_to_id") or "").strip() or os.environ.get("LINE_TO_ID", "").strip()
    tg_token = str(cfg.get("telegram_bot_token") or "").strip() or os.environ.get(
        "TELEGRAM_BOT_TOKEN", ""
    ).strip()
    tg_chat = str(cfg.get("telegram_chat_id") or "").strip() or os.environ.get(
        "TELEGRAM_CHAT_ID", ""
    ).strip()
    return line_token, line_to, tg_token, tg_chat


def get_public_notify_settings(user_id: str) -> dict[str, Any]:
    cfg = _load_notify_config(user_id)
    line_token = str(cfg.get("line_channel_access_token") or "").strip()
    tg_token = str(cfg.get("telegram_bot_token") or "").strip()
    env_line_tok = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    env_tg_tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    eff_line_tok = line_token or env_line_tok
    eff_tg_tok = tg_token or env_tg_tok
    return {
        "enabled": bool(cfg["enabled"]),
        "only_actionable": bool(cfg["only_actionable"]),
        "line_enabled": bool(cfg["line_enabled"]),
        "has_line_token": bool(eff_line_tok),
        "line_token_preview": _mask_token(eff_line_tok),
        "line_to_id": str(cfg["line_to_id"] or ""),
        "telegram_enabled": bool(cfg["telegram_enabled"]),
        "has_telegram_token": bool(eff_tg_tok),
        "telegram_token_preview": _mask_token(eff_tg_tok),
        "telegram_chat_id": str(cfg["telegram_chat_id"] or ""),
    }


def save_notify_settings(user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    uid = _validate_user_id(user_id)
    cfg = _load_notify_config(uid)

    for bool_key in ("enabled", "only_actionable", "line_enabled", "telegram_enabled"):
        if bool_key in updates and updates[bool_key] is not None:
            cfg[bool_key] = bool(updates[bool_key])

    if "line_to_id" in updates and updates["line_to_id"] is not None:
        cfg["line_to_id"] = str(updates["line_to_id"]).strip()
    if "telegram_chat_id" in updates and updates["telegram_chat_id"] is not None:
        cfg["telegram_chat_id"] = str(updates["telegram_chat_id"]).strip()

    if updates.get("clear_line_token"):
        cfg["line_channel_access_token"] = ""
    elif "line_channel_access_token" in updates and updates["line_channel_access_token"] is not None:
        val = str(updates["line_channel_access_token"]).strip()
        if val:
            cfg["line_channel_access_token"] = val

    if updates.get("clear_telegram_token"):
        cfg["telegram_bot_token"] = ""
    elif "telegram_bot_token" in updates and updates["telegram_bot_token"] is not None:
        val = str(updates["telegram_bot_token"]).strip()
        if val:
            cfg["telegram_bot_token"] = val

    local_path, remote_key = _config_paths(uid)
    local_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        sync_upload_file(local_path, remote_key, "application/json")
    except Exception:
        pass
    with _NOTIFY_LOCK:
        _NOTIFY_CACHE[uid] = dict(cfg)
    return get_public_notify_settings(uid)


def _tier_emoji(prob: float, tier: str | None = None) -> tuple[str, str]:
    t = tier
    if not t:
        t = "high" if prob >= 0.75 else ("medium" if prob >= 0.55 else "low")
    if t == "high":
        return "🟢", "ชัวร์มาก"
    if t == "medium":
        return "🟡", "มีลุ้น"
    return "⚪", "รอง"


def format_prediction_message(result: dict[str, Any], username: str) -> str:
    eng = str(result.get("engine") or "v5")
    rec = result.get("recommendation") or {}
    rec_label = str(rec.get("label") or ("สูง" if result.get("hilo_prediction") == "high" else "ต่ำ"))
    conf_level = str(result.get("confidence_level") or "-")
    conf_score = result.get("confidence_score")
    conf_str = f"{conf_score:.1f}%" if isinstance(conf_score, (int, float)) else "-"

    probs = result.get("hilo_probabilities") or {}
    p_high = round(float(probs.get("high", 0.0)) * 100)
    p_low = round(float(probs.get("low", 0.0)) * 100)
    exp_sum = result.get("expected_sum")
    exp_str = f"{float(exp_sum):.1f}" if isinstance(exp_sum, (int, float)) else "-"

    lines = [
        f"🎲 Hi-Lo {eng} (@{username}) | {rec_label}",
        f"ความมั่นใจ: {conf_level} ({conf_str})",
        f"สูง {p_high}% / ต่ำ {p_low}% | แต้มรวม ~{exp_str}",
    ]

    top1 = result.get("top_1_die")
    if isinstance(top1, dict) and top1.get("face") is not None:
        t1_prob = float(top1.get("probability", 0.0))
        t1_emoji, t1_label = _tier_emoji(t1_prob, top1.get("tier"))
        lines.append(f"{t1_emoji} เต็ง 1: หน้า {top1['face']} ({round(t1_prob * 100)}% {t1_label})")

    top3 = result.get("top_3_dice")
    if isinstance(top3, list) and top3:
        parts = [
            f"{d.get('face')} ({round(float(d.get('probability', 0.0)) * 100)}%)"
            for d in top3[:3]
            if isinstance(d, dict) and d.get("face") is not None
        ]
        if parts:
            lines.append(f"🎯 3 ลูกเด่น: {', '.join(parts)}")

    best_combo = result.get("best_combo")
    if isinstance(best_combo, dict) and isinstance(best_combo.get("dice"), list):
        combo_text = "-".join(str(x) for x in best_combo["dice"])
        lines.append(f"ชุดสอดคล้อง: [{combo_text}] (รวม {best_combo.get('sum', '-')})")

    return "\n".join(lines)


def _send_line_push(token: str, to_id: str, text: str) -> dict[str, Any]:
    if not token or not to_id:
        return {"ok": False, "error": "กรุณากรอก LINE Channel Access Token และ User/Group ID"}
    body = json.dumps(
        {
            "to": to_id,
            "messages": [{"type": "text", "text": text[:4900]}],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://api.line.me/v2/bot/message/push",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            resp.read()
        return {"ok": True}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:220]
        return {"ok": False, "error": f"LINE HTTP {exc.code}: {err_body}"}
    except Exception as exc:
        return {"ok": False, "error": f"LINE error: {exc}"}


def _send_telegram_message(token: str, chat_id: str, text: str) -> dict[str, Any]:
    if not token or not chat_id:
        return {"ok": False, "error": "กรุณากรอก Telegram Bot Token และ Chat ID"}
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps(
        {
            "chat_id": chat_id,
            "text": text[:4000],
            "disable_web_page_preview": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            resp.read()
        return {"ok": True}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:220]
        return {"ok": False, "error": f"Telegram HTTP {exc.code}: {err_body}"}
    except Exception as exc:
        return {"ok": False, "error": f"Telegram error: {exc}"}


def send_test_notification(user_id: str) -> dict[str, Any]:
    cfg = _load_notify_config(user_id)
    line_token, line_to, tg_token, tg_chat = _effective_credentials(cfg)
    text = (
        f"✅ ทดสอบแจ้งเตือน Hi-Lo Multimodal ML สำเร็จ!\n"
        f"บัญชี: @{user_id}\n"
        f"เมื่อทำนายคลิปเสียงเสร็จ ผลจะเด้งแจ้งเตือนที่นี่อัตโนมัติครับ"
    )
    results: dict[str, Any] = {}
    any_attempted = False
    if cfg.get("line_enabled"):
        any_attempted = True
        results["line"] = _send_line_push(line_token, line_to, text)
    if cfg.get("telegram_enabled"):
        any_attempted = True
        results["telegram"] = _send_telegram_message(tg_token, tg_chat, text)

    if not any_attempted:
        return {
            "ok": False,
            "results": results,
            "detail": "กรุณาเปิดใช้งานอย่างน้อย 1 ช่องทาง (LINE หรือ Telegram) ก่อนกดทดสอบครับ",
        }
    all_ok = all(bool(v.get("ok")) for v in results.values())
    if all_ok:
        names = ", ".join("LINE" if k == "line" else "Telegram" for k in results.keys())
        return {"ok": True, "results": results, "detail": f"ส่งข้อความทดสอบเข้า {names} สำเร็จแล้ว!"}
    errs = [f"{k.upper()}: {v.get('error', 'failed')}" for k, v in results.items() if not v.get("ok")]
    return {"ok": False, "results": results, "detail": " | ".join(errs)}


def _dispatch_worker(user_id: str, result: dict[str, Any]) -> None:
    try:
        cfg = _load_notify_config(user_id)
        if not cfg.get("enabled"):
            return
        if cfg.get("only_actionable"):
            rec = result.get("recommendation") or {}
            if rec.get("action") == "skip":
                return
        line_enabled = bool(cfg.get("line_enabled"))
        tg_enabled = bool(cfg.get("telegram_enabled"))
        if not line_enabled and not tg_enabled:
            return
        line_token, line_to, tg_token, tg_chat = _effective_credentials(cfg)
        text = format_prediction_message(result, user_id)
        if line_enabled and line_token and line_to:
            _send_line_push(line_token, line_to, text)
        if tg_enabled and tg_token and tg_chat:
            _send_telegram_message(tg_token, tg_chat, text)
    except Exception:
        pass


def dispatch_prediction_notification(user_id: str, result: dict[str, Any]) -> None:
    """Fire-and-forget post-prediction notification in a daemon background thread."""
    try:
        worker = threading.Thread(
            target=_dispatch_worker,
            args=(user_id, dict(result)),
            daemon=True,
        )
        worker.start()
    except Exception:
        pass
