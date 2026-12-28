"""Audio preprocessing and feature extraction tuned for damped (clay-backed) Hi-Lo cups.

v2 adds:
- Pre-normalization signal quality diagnostics (quiet / too_short / good)
- Settle-phase acoustic slice (last 35% of the clip) to capture dice final landing
- Impulse / impact timing features via onset detection (count, rate, IOI, last impact)
- Sub-band STFT energy ratios (50-300 Hz thud, 300-1200 Hz roll, 1200-4000 Hz clack)
"""

from __future__ import annotations

import io
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000


def convert_to_wav_16k(raw_bytes: bytes, filename: str = "audio.webm") -> bytes:
    """Convert uploaded browser audio (webm/ogg/mp4/wav) to 16kHz mono WAV."""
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


def load_and_preprocess(wav_path: Path | str) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Load WAV, measure raw signal stats, trim silence, pad short clips, normalize, and pre-emphasize.

    Clay-damped cups produce quieter, muffled impacts; gentle trimming + peak normalization
    ensures consistent signal energy before feature extraction.
    """
    y, sr = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)
    if y.size == 0:
        raise ValueError("Empty audio file")

    # Trim silence gently (top_db=35 preserves soft muffled dice taps)
    y_trimmed, _ = librosa.effects.trim(y, top_db=35)
    if y_trimmed.size >= int(0.15 * sr):
        y = y_trimmed

    # Measure raw quality BEFORE normalization and padding
    raw_peak = float(np.max(np.abs(y)))
    raw_rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    raw_rms_db = float(20.0 * np.log10(max(raw_rms, 1e-6)))
    duration_sec = float(len(y) / sr)

    if duration_sec < 0.25:
        signal_quality = "too_short"
    elif raw_peak < 0.015:
        signal_quality = "quiet"
    else:
        signal_quality = "good"

    raw_stats: dict[str, Any] = {
        "raw_peak": round(raw_peak, 5),
        "raw_rms_db": round(raw_rms_db, 2),
        "duration_sec": round(duration_sec, 3),
        "signal_quality": signal_quality,
    }

    # Peak normalization
    if raw_peak > 1e-6:
        y = y / raw_peak

    # Light pre-emphasis to lift muffled high-mid transients
    y = librosa.effects.preemphasis(y, coef=0.95)

    # Ensure minimum 0.5s length so librosa.feature.delta(width=9) always has >= 9 STFT frames
    min_samples = int(0.5 * sr)
    if y.size < min_samples:
        y = np.pad(y, (0, min_samples - y.size), mode="constant")

    return y, sr, raw_stats


def extract_features_and_diagnostics(wav_path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract v2 acoustic feature vector and human-readable diagnostics.

    Includes:
    1. Full-clip: 20 MFCCs (mean, std) + 20 Delta MFCCs (mean, std) [50-4000 Hz],
       7 Spectral Contrast bands (mean, std), centroid/bandwidth/rolloff/ZCR/RMS (mean, std),
       onset_env (mean, std, max), duration_sec.
    2. Settle-phase slice (last 35% of y, padded to >= 0.25s, NO delta):
       13 MFCCs (mean, std) + settle onset (mean, max), settle centroid mean, settle RMS mean.
    3. Impulse / impact timing features:
       impact_count, impact_rate, mean_ioi, std_ioi, last_impact_ratio.
    4. Sub-band STFT energy ratios:
       low_band_ratio (50-300 Hz), mid_band_ratio (300-1200 Hz),
       high_band_ratio (1200-4000 Hz), settle_energy_ratio.
    """
    y, sr, raw_stats = load_and_preprocess(wav_path)
    duration_sec = max(float(raw_stats["duration_sec"]), 1e-3)

    # 1. Full-clip features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, fmin=50, fmax=4000)
    mfcc_delta = librosa.feature.delta(mfcc)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, fmin=50.0, n_bands=6)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)

    # 2. Settle-phase slice (last 35%)
    settle_start = int(len(y) * 0.65)
    y_settle = y[settle_start:]
    min_settle_samples = int(0.25 * sr)
    if y_settle.size < min_settle_samples:
        y_settle = np.pad(y_settle, (0, min_settle_samples - y_settle.size), mode="constant")

    settle_mfcc = librosa.feature.mfcc(y=y_settle, sr=sr, n_mfcc=13, fmin=50, fmax=4000)
    settle_onset = librosa.onset.onset_strength(y=y_settle, sr=sr)
    settle_centroid = librosa.feature.spectral_centroid(y=y_settle, sr=sr)
    settle_rms = librosa.feature.rms(y=y_settle)

    # 3. Impulse / impact timing features
    onset_times = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, units="time", backtrack=False
    )
    impact_count = int(len(onset_times))
    impact_rate = float(impact_count / max(duration_sec, 0.1))
    if len(onset_times) >= 2:
        iois = np.diff(onset_times)
        mean_ioi = float(np.mean(iois))
        std_ioi = float(np.std(iois))
    else:
        mean_ioi = 0.0
        std_ioi = 0.0
    last_impact_ratio = float(min(1.0, onset_times[-1] / duration_sec)) if impact_count > 0 else 0.0

    # 4. Sub-band STFT energy ratios
    stft_power = np.abs(librosa.stft(y)) ** 2
    freqs = librosa.fft_frequencies(sr=sr)
    band_total = float(np.sum(stft_power[(freqs >= 50) & (freqs <= 4000)])) + 1e-8
    low_band_ratio = float(np.sum(stft_power[(freqs >= 50) & (freqs < 300)]) / band_total)
    mid_band_ratio = float(np.sum(stft_power[(freqs >= 300) & (freqs < 1200)]) / band_total)
    high_band_ratio = float(np.sum(stft_power[(freqs >= 1200) & (freqs <= 4000)]) / band_total)

    full_rms_scalar = float(np.sqrt(np.mean(y ** 2))) + 1e-6
    settle_rms_scalar = float(np.sqrt(np.mean(y[settle_start:] ** 2))) if len(y) > settle_start else 0.0
    settle_energy_ratio = float(settle_rms_scalar / full_rms_scalar)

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
        np.mean(settle_mfcc, axis=1),
        np.std(settle_mfcc, axis=1),
        np.array(
            [
                float(np.mean(settle_onset)),
                float(np.max(settle_onset)) if settle_onset.size else 0.0,
                float(np.mean(settle_centroid)),
                float(np.mean(settle_rms)),
                float(impact_count),
                impact_rate,
                mean_ioi,
                std_ioi,
                last_impact_ratio,
                low_band_ratio,
                mid_band_ratio,
                high_band_ratio,
                settle_energy_ratio,
            ],
            dtype=np.float32,
        ),
    ]

    vec = np.concatenate(feats).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    diagnostics: dict[str, Any] = {
        "signal_quality": raw_stats["signal_quality"],
        "duration_sec": raw_stats["duration_sec"],
        "raw_rms_db": raw_stats["raw_rms_db"],
        "impact_count": impact_count,
        "low_band_ratio": round(low_band_ratio, 4),
        "mid_band_ratio": round(mid_band_ratio, 4),
        "high_band_ratio": round(high_band_ratio, 4),
        "settle_energy_ratio": round(settle_energy_ratio, 4),
    }
    return vec, diagnostics


def extract_features(wav_path: Path | str) -> np.ndarray:
    """Thin wrapper returning only the v2 acoustic feature vector."""
    vec, _ = extract_features_and_diagnostics(wav_path)
    return vec
