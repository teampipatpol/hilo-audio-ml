"""Audio preprocessing and feature extraction tuned for damped (clay-backed) Hi-Lo cups."""

from __future__ import annotations

import io
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000


def convert_to_wav_16k(raw_bytes: bytes, filename: str = "audio.webm") -> bytes:
    """Convert uploaded browser audio (webm/ogg/mp4/wav) to 16kHz mono WAV."""
    # Try reading directly with soundfile first (works for wav/flac/ogg)
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != TARGET_SR:
            data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
        out = io.BytesIO()
        sf.write(out, data.astype(np.float32), TARGET_SR, format="WAV", subtype="PCM_16")
        return out.getvalue()
    except Exception:
        pass

    # Fallback to ffmpeg for webm/mp4/m4a from browser MediaRecorder
    suffix = Path(filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as src_tmp, tempfile.NamedTemporaryFile(
        suffix=".wav", delete=True
    ) as dst_tmp:
        src_tmp.write(raw_bytes)
        src_tmp.flush()
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            src_tmp.name,
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-f",
            "wav",
            dst_tmp.name,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to decode audio (ensure ffmpeg is installed for WebM/MP4): {proc.stderr.decode(errors='ignore')[:300]}"
            )
        return Path(dst_tmp.name).read_bytes()


def load_and_preprocess(wav_path: Path | str) -> tuple[np.ndarray, int]:
    """Load WAV, trim leading/trailing silence, and apply peak normalization.

    Clay-damped cups produce quieter, muffled impacts; trimming + peak normalization
    ensures consistent signal energy before feature extraction.
    """
    y, sr = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)
    if y.size == 0:
        raise ValueError("Empty audio file")

    # Trim silence gently (top_db=35 preserves soft muffled dice taps)
    y_trimmed, _ = librosa.effects.trim(y, top_db=35)
    if y_trimmed.size >= int(0.15 * sr):
        y = y_trimmed

    # Peak normalization
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak

    # Light pre-emphasis to lift muffled high-mid transients
    y = librosa.effects.preemphasis(y, coef=0.95)
    return y, sr


def extract_features(wav_path: Path | str) -> np.ndarray:
    """Extract acoustic feature vector tuned for clay-damped cup dice impacts.

    Includes:
    - 20 MFCCs (mean, std) + 20 Delta MFCCs (mean, std) focused on 50Hz-4000Hz
    - 7 Spectral Contrast bands (mean, std)
    - Spectral Centroid, Bandwidth, Rolloff, Zero-Crossing Rate, RMS (mean, std)
    - Onset Strength (mean, std, max) to capture transient dice clicks
    - Duration (seconds)
    """
    y, sr = load_and_preprocess(wav_path)

    # MFCCs focused on 50Hz - 4000Hz (where damped cup + dice impact energy lives)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, fmin=50, fmax=4000)
    mfcc_delta = librosa.feature.delta(mfcc)

    # Spectral contrast & shape features
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, fmin=50.0, n_bands=6)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)

    feats: list[np.ndarray] = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mfcc_delta, axis=1),
        np.std(mfcc_delta, axis=1),
        np.mean(contrast, axis=1),
        np.std(contrast, axis=1),
        np.array(
            [
                float(np.mean(centroid)),
                float(np.std(centroid)),
                float(np.mean(bandwidth)),
                float(np.std(bandwidth)),
                float(np.mean(rolloff)),
                float(np.std(rolloff)),
                float(np.mean(zcr)),
                float(np.std(zcr)),
                float(np.mean(rms)),
                float(np.std(rms)),
                float(np.mean(onset_env)),
                float(np.std(onset_env)),
                float(np.max(onset_env)) if onset_env.size else 0.0,
                float(len(y) / sr),
            ],
            dtype=np.float32,
        ),
    ]
    vec = np.concatenate(feats).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
