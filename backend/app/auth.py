"""Lightweight stdlib-only authentication for per-user Hi-Lo data & model isolation.

Uses:
- PBKDF2-SHA256 password hashing with random 16-byte salt
- HMAC-SHA256 signed bearer tokens (30-day TTL, no external JWT dependency)
- Strict username sanitization (^[a-z0-9_-]{3,24}$) to prevent path traversal
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

from .storage import sync_download_file, sync_upload_file

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
USERS_DB_PATH = DATA_DIR / "users.json"
SECRET_PATH = DATA_DIR / ".auth_secret"

DATA_DIR.mkdir(parents=True, exist_ok=True)

USERNAME_RE = re.compile(r"^[a-z0-9_-]{3,24}$")
ADMIN_USERNAME = "admin"
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days
PBKDF2_ITERATIONS = 120_000


def is_admin_user(username: str) -> bool:
    return (username or "").strip().lower() == ADMIN_USERNAME


def list_all_usernames() -> list[str]:
    try:
        sync_download_file(USERS_DB_PATH, "users.json", force=True)
    except Exception:
        pass
    users = _load_users()
    return sorted(u for u in users.keys() if isinstance(u, str) and USERNAME_RE.fullmatch(u))


def _get_secret() -> bytes:
    env_secret = os.environ.get("AUTH_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    sync_download_file(SECRET_PATH, ".auth_secret")
    if SECRET_PATH.exists():
        stored = SECRET_PATH.read_text(encoding="utf-8").strip()
        if stored:
            return stored.encode("utf-8")
    generated = secrets.token_hex(32)
    SECRET_PATH.write_text(generated, encoding="utf-8")
    sync_upload_file(SECRET_PATH, ".auth_secret", "text/plain")
    return generated.encode("utf-8")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def normalize_username(username: str) -> str:
    uname = (username or "").strip().lower()
    if not USERNAME_RE.fullmatch(uname):
        raise ValueError("ชื่อผู้ใช้ต้องเป็นตัวอักษรอังกฤษ ตัวเลข _ หรือ - ความยาว 3-24 ตัว")
    return uname


def validate_password(password: str) -> str:
    pw = password or ""
    if len(pw) < 4 or len(pw) > 128:
        raise ValueError("รหัสผ่าน/PIN ต้องมีอย่างน้อย 4 ตัวอักษร")
    return pw


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _load_users() -> dict[str, dict[str, Any]]:
    sync_download_file(USERS_DB_PATH, "users.json")
    if not USERS_DB_PATH.exists():
        return {}
    try:
        data = json.loads(USERS_DB_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_users(users: dict[str, dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    USERS_DB_PATH.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    sync_upload_file(USERS_DB_PATH, "users.json", "application/json")


def create_token(username: str) -> str:
    uname = normalize_username(username)
    payload = {"sub": uname, "exp": int(time.time()) + TOKEN_TTL_SECONDS}
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_token(token: str) -> str:
    raw = (token or "").strip()
    if "." not in raw:
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่")
    parts = raw.split(".")
    if len(parts) != 2:
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่")
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    try:
        given_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่") from exc
    if not hmac.compare_digest(expected_sig, given_sig):
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่")
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่") from exc
    sub = payload.get("sub", "")
    exp = payload.get("exp", 0)
    if not isinstance(sub, str) or not USERNAME_RE.fullmatch(sub):
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่")
    if not isinstance(exp, (int, float)) or exp <= time.time():
        raise ValueError("เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่")
    return sub


def register_user(username: str, password: str) -> dict[str, str]:
    uname = normalize_username(username)
    pw = validate_password(password)
    users = _load_users()
    if uname in users:
        raise ValueError("ชื่อผู้ใช้นี้มีคนใช้แล้ว กรุณาใช้ชื่ออื่นหรือกดเข้าสู่ระบบ")
    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(pw, salt_hex)
    users[uname] = {
        "username": uname,
        "salt": salt_hex,
        "password_hash": pw_hash,
        "created_at": int(time.time()),
    }
    _save_users(users)
    return {"username": uname, "token": create_token(uname), "is_admin": is_admin_user(uname)}


def create_user_by_admin(username: str, password: str) -> dict[str, Any]:
    uname = normalize_username(username)
    pw = validate_password(password)
    try:
        sync_download_file(USERS_DB_PATH, "users.json", force=True)
    except Exception:
        pass
    users = _load_users()
    if uname in users:
        raise ValueError("ชื่อผู้ใช้นี้มีอยู่ในระบบแล้ว")
    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(pw, salt_hex)
    users[uname] = {
        "username": uname,
        "salt": salt_hex,
        "password_hash": pw_hash,
        "created_at": int(time.time()),
    }
    _save_users(users)
    return {
        "username": uname,
        "created": True,
        "users": sorted(u for u in users.keys() if isinstance(u, str) and USERNAME_RE.fullmatch(u)),
    }


def authenticate_user(username: str, password: str) -> dict[str, str]:
    try:
        uname = normalize_username(username)
    except ValueError as exc:
        raise ValueError("ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง") from exc
    pw = password or ""
    users = _load_users()
    record = users.get(uname)
    if not record:
        raise ValueError("ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง")
    salt_hex = str(record.get("salt", ""))
    expected_hash = str(record.get("password_hash", ""))
    try:
        given_hash = _hash_password(pw, salt_hex)
    except ValueError as exc:
        raise ValueError("ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง") from exc
    if not hmac.compare_digest(expected_hash, given_hash):
        raise ValueError("ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง")
    return {"username": uname, "token": create_token(uname), "is_admin": is_admin_user(uname)}
