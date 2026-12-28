"""Lightweight stdlib-only Supabase Storage sync helper (zero extra dependencies).

Provides transparent cloud persistence for Render Free Tier's ephemeral disk:
- Disabled cleanly when SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY is unset (local mode).
- Uploads with x-upsert: true so overwrites (metadata.json, users.json, model files) work atomically.
- Downloads into local cache on demand after container restarts/cold starts.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote


def _supabase_url() -> str:
    return os.environ.get("SUPABASE_URL", "").strip().rstrip("/")


def _supabase_key() -> str:
    return os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()


def _bucket() -> str:
    return os.environ.get("SUPABASE_BUCKET", "hilo-storage").strip() or "hilo-storage"


def is_cloud_enabled() -> bool:
    return bool(_supabase_url() and _supabase_key())


def _object_url(remote_key: str) -> str:
    encoded_key = quote(remote_key.lstrip("/"), safe="/")
    return f"{_supabase_url()}/storage/v1/object/{_bucket()}/{encoded_key}"


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    key = _supabase_key()
    base = {
        "Authorization": f"Bearer {key}",
        "apikey": key,
    }
    if extra:
        base.update(extra)
    return base


def upload_bytes(
    remote_key: str,
    data: bytes,
    content_type: str = "application/octet-stream",
) -> None:
    if not is_cloud_enabled():
        return
    req = urllib.request.Request(
        _object_url(remote_key),
        data=data,
        headers=_headers({"Content-Type": content_type, "x-upsert": "true"}),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:250]
        raise RuntimeError(f"Supabase upload failed ({exc.code}) for {remote_key}: {body}") from exc


def download_bytes(remote_key: str) -> bytes | None:
    if not is_cloud_enabled():
        return None
    req = urllib.request.Request(
        _object_url(remote_key),
        headers=_headers(),
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            return None
        body = exc.read().decode("utf-8", errors="ignore")[:250]
        raise RuntimeError(f"Supabase download failed ({exc.code}) for {remote_key}: {body}") from exc


def delete_object(remote_key: str) -> None:
    if not is_cloud_enabled():
        return
    req = urllib.request.Request(
        _object_url(remote_key),
        headers=_headers(),
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            return
        body = exc.read().decode("utf-8", errors="ignore")[:250]
        raise RuntimeError(f"Supabase delete failed ({exc.code}) for {remote_key}: {body}") from exc


def sync_upload_file(
    local_path: Path,
    remote_key: str,
    content_type: str = "application/octet-stream",
) -> None:
    if is_cloud_enabled() and local_path.exists():
        upload_bytes(remote_key, local_path.read_bytes(), content_type=content_type)


def sync_download_file(
    local_path: Path,
    remote_key: str,
    force: bool = False,
) -> bool:
    if local_path.exists() and not force:
        return True
    if not is_cloud_enabled():
        return local_path.exists()
    data = download_bytes(remote_key)
    if data is None:
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(data)
    return True
