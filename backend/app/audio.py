"""Audio preprocessing and feature extraction using pure NumPy + SciPy + SoundFile.

Replaces librosa/numba to eliminate 50s+ JIT compilation freezes on low-CPU (0.15 CPU) servers.
Tuned for clay-damped Hi-Lo cups:
- Pre-normalization signal quality diagnostics (quiet / too_short / good)
- Settle-phase acoustic slice (last 35% of the clip) to capture dice final landing
- Impulse / impact timing features via onset peak detection
- Sub-band STFT energy ratios (50-300 Hz thud, 300-1200 Hz roll, 1200-4000 Hz clack)
"""

from __future__ import annotations

import io
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft

TARGET_SR = 16000
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 40
FMIN = 50.0
FMAX = 4000.0

# Precompute 4th-order Butterworth band-pass filter (80-4000 Hz) to cut rumble & hiss
_BANDPASS_SOS = butter(4, [80.0, 4000.0], btype="bandpass", fs=TARGET_SR, output="sos")


def _resample_audio(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or y.size == 0:
        return y.astype(np.float32)
    g = math.gcd(target_sr, orig_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(y.astype(np.float32), up, down).astype(np.float32)


def _trim_silence(y: np.ndarray, top_db: float = 35.0, frame_len: int = 512, hop_len: int = 256) -> np.ndarray:
    if y.size < frame_len:
        return y
    num_frames = 1 + (y.size - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(num_frames, frame_len),
        strides=(y.strides[0] * hop_len, y.strides[0]),
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms <= 1e-8:
        return y
    thresh = peak_rms * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return y
    start = int(active[0] * hop_len)
    end = int(min(y.size, active[-1] * hop_len + frame_len))
    return y[start:end]


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(
    sr: int,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        left_slope = (freqs - f_left) / max(f_center - f_left, 1e-8)
        right_slope = (f_right - freqs) / max(f_right - f_center, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))
    # Area normalization
    enorm = 2.0 / np.maximum(hz_points[2 : n_mels + 2] - hz_points[:n_mels], 1e-8)
    fb *= enorm[:, np.newaxis]
    return fb.astype(np.float32)


# Precompute mel filterbank once at module import (fast, ~160 KB)
_MEL_FB = _mel_filterbank(TARGET_SR, N_FFT, N_MELS, FMIN, FMAX)


def _compute_mfcc(power_spec: np.ndarray, n_mfcc: int) -> np.ndarray:
    mel_energy = np.maximum(_MEL_FB @ power_spec, 1e-10)
    log_mel = np.log(mel_energy)
    coeffs = dct(log_mel, type=2, axis=0, norm="ortho")
    return coeffs[:n_mfcc].astype(np.float32)


def _compute_delta(feat_2d: np.ndarray) -> np.ndarray:
    if feat_2d.shape[1] < 2:
        return np.zeros_like(feat_2d, dtype=np.float32)
    return np.gradient(feat_2d, axis=1).astype(np.float32)


def _compute_spectral_contrast(mag: np.ndarray, freqs: np.ndarray, n_bands: int = 6) -> np.ndarray:
    edges = np.geomspace(FMIN, FMAX, n_bands + 1)
    bands: list[np.ndarray] = []
    for i in range(n_bands):
        low, high = edges[i], edges[i + 1]
        if i == n_bands - 1:
            mask = (freqs >= low) & (freqs <= high)
        else:
            mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            bands.append(np.zeros(mag.shape[1], dtype=np.float32))
            continue
        sub = np.log1p(mag[mask, :])
        peak = np.percentile(sub, 90, axis=0)
        valley = np.percentile(sub, 10, axis=0)
        bands.append((peak - valley).astype(np.float32))
    return np.vstack(bands)


def _frame_zcr_and_rms(y: np.ndarray, frame_len: int = N_FFT, hop_len: int = HOP_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    if y.size < frame_len:
        y = np.pad(y, (0, frame_len - y.size), mode="constant")
    num_frames = 1 + (y.size - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(num_frames, frame_len),
        strides=(y.strides[0] * hop_len, y.strides[0]),
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1).astype(np.float32)
    return zcr, rms


def _compute_stft(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, _, zxx = stft(
        y,
        fs=sr,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx).astype(np.float32)
    power = (mag * mag).astype(np.float32)
    return freqs.astype(np.float32), mag, power


def _compute_onset_env(power: np.ndarray) -> np.ndarray:
    if power.shape[1] < 2:
        return np.zeros(1, dtype=np.float32)
    diff = np.diff(np.log1p(power), axis=1)
    env = np.mean(np.maximum(0.0, diff), axis=0)
    return env.astype(np.float32)


def convert_to_wav_16k(raw_bytes: bytes, filename: str = "audio.wav") -> bytes:
    """Convert uploaded browser audio to 16kHz mono 16-bit PCM WAV using SoundFile + SciPy."""
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data_f32 = _resample_audio(data.astype(np.float32), int(sr), TARGET_SR)
        out = io.BytesIO()
        sf.write(out, data_f32, TARGET_SR, format="WAV", subtype="PCM_16")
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


def load_and_preprocess(
    wav_path: Path | str,
    active_window_ms: tuple[float, float] | None = None,
    plate_type: str = "clay",
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Load WAV, apply optional AV-Sync windowing, trim silence, bandpass filter, normalize, pre-emphasize, and pad."""
    data, sr = sf.read(str(wav_path), always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    y = _resample_audio(data.astype(np.float32), int(sr), TARGET_SR)
    if y.size == 0:
        raise ValueError("Empty audio file")

    # 1. Audio-Video Sync Windowing (safe fallback for short 1-shake rounds)
    av_synced = False
    if active_window_ms is not None:
        start_ms, end_ms = active_window_ms
        if end_ms > start_ms:
            s_idx = max(0, int(((start_ms - 150.0) / 1000.0) * TARGET_SR))
            e_idx = min(len(y), int(((end_ms + 450.0) / 1000.0) * TARGET_SR))
            y_win = y[s_idx:e_idx]
            if y_win.size >= int(0.35 * TARGET_SR) and float(np.max(np.abs(y_win))) >= 0.005:
                y = y_win
                av_synced = True

    # 2. Gentle silence trim
    y_trimmed = _trim_silence(y, top_db=35.0)
    if y_trimmed.size >= int(0.15 * TARGET_SR):
        y = y_trimmed

    # 3. Butterworth band-pass filter (80-4000 Hz)
    if y.size >= 128:
        y = sosfiltfilt(_BANDPASS_SOS, y).astype(np.float32)

    raw_peak = float(np.max(np.abs(y)))
    raw_rms = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
    raw_rms_db = float(20.0 * np.log10(max(raw_rms, 1e-6)))
    duration_sec = float(len(y) / TARGET_SR)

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
        "av_synced": av_synced,
    }

    if raw_peak > 1e-6:
        y = y / raw_peak

    # Plate-aware pre-emphasis: clay-damped plates need stronger lift for muffled dice clicks
    coef = 0.97 if plate_type == "clay" else 0.90
    y = np.append(y[0], y[1:] - coef * y[:-1]).astype(np.float32)

    min_samples = int(0.5 * TARGET_SR)
    if y.size < min_samples:
        y = np.pad(y, (0, min_samples - y.size), mode="constant")

    return y, TARGET_SR, raw_stats


def _extract_features_from_waveform(
    y: np.ndarray,
    sr: int,
    raw_stats: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract v5 pure-SciPy acoustic feature vector and diagnostics from a preprocessed waveform."""
    duration_sec = max(float(raw_stats["duration_sec"]), 1e-3)

    freqs, mag, power = _compute_stft(y, sr)
    mag_sum = np.maximum(np.sum(mag, axis=0), 1e-8)

    # 1. Full-clip features
    mfcc = _compute_mfcc(power, n_mfcc=20)
    mfcc_delta = _compute_delta(mfcc)
    contrast = _compute_spectral_contrast(mag, freqs, n_bands=6)

    centroid = (freqs[:, np.newaxis] * mag).sum(axis=0) / mag_sum
    bandwidth = np.sqrt(np.maximum((((freqs[:, np.newaxis] - centroid) ** 2) * mag).sum(axis=0) / mag_sum, 0.0))

    cum_mag = np.cumsum(mag, axis=0)
    rolloff_thresh = 0.85 * cum_mag[-1, :]
    rolloff_idx = np.argmax(cum_mag >= rolloff_thresh[np.newaxis, :], axis=0)
    rolloff = freqs[rolloff_idx]

    zcr, rms = _frame_zcr_and_rms(y)
    onset_env = _compute_onset_env(power)

    # 2. Settle-phase slice (last 35%)
    settle_start = int(len(y) * 0.65)
    y_settle = y[settle_start:]
    min_settle_samples = int(0.25 * sr)
    if y_settle.size < min_settle_samples:
        y_settle = np.pad(y_settle, (0, min_settle_samples - y_settle.size), mode="constant")

    s_freqs, s_mag, s_power = _compute_stft(y_settle, sr)
    s_mag_sum = np.maximum(np.sum(s_mag, axis=0), 1e-8)
    settle_mfcc = _compute_mfcc(s_power, n_mfcc=13)
    settle_onset = _compute_onset_env(s_power)
    settle_centroid = (s_freqs[:, np.newaxis] * s_mag).sum(axis=0) / s_mag_sum
    _, settle_rms = _frame_zcr_and_rms(y_settle)

    # Settle decay slope & settle impact count (helps distinguish damped stops vs rolling bounces)
    if settle_rms.size >= 2:
        t_axis = np.linspace(0.0, 1.0, settle_rms.size, dtype=np.float32)
        mean_s_rms = float(np.mean(settle_rms)) + 1e-6
        decay_slope = float(np.polyfit(t_axis, settle_rms, 1)[0] / mean_s_rms)
    else:
        decay_slope = 0.0

    s_peak_h = float(np.mean(settle_onset) + 0.6 * np.std(settle_onset))
    s_peaks, _ = find_peaks(settle_onset, height=max(s_peak_h, 1e-5), distance=2)
    settle_impact_count = int(len(s_peaks))

    # 3. Impulse / impact timing features via scipy peak detection
    peak_height = float(np.mean(onset_env) + 0.75 * np.std(onset_env))
    peaks, _ = find_peaks(onset_env, height=max(peak_height, 1e-5), distance=3)
    hop_sec = HOP_LENGTH / float(sr)
    onset_times = peaks.astype(np.float32) * hop_sec
    impact_count = int(len(onset_times))
    impact_rate = float(impact_count / max(duration_sec, 0.1))
    if impact_count >= 2:
        iois = np.diff(onset_times)
        mean_ioi = float(np.mean(iois))
        std_ioi = float(np.std(iois))
    else:
        mean_ioi = 0.0
        std_ioi = 0.0
    last_impact_ratio = float(min(1.0, onset_times[-1] / duration_sec)) if impact_count > 0 else 0.0

    # 4. Sub-band STFT energy ratios
    band_total = float(np.sum(power[(freqs >= 50) & (freqs <= 4000)])) + 1e-8
    low_band_ratio = float(np.sum(power[(freqs >= 50) & (freqs < 300)]) / band_total)
    mid_band_ratio = float(np.sum(power[(freqs >= 300) & (freqs < 1200)]) / band_total)
    high_band_ratio = float(np.sum(power[(freqs >= 1200) & (freqs <= 4000)]) / band_total)

    full_rms_scalar = float(np.sqrt(np.mean(y * y))) + 1e-6
    raw_tail = y[settle_start:]
    settle_rms_scalar = float(np.sqrt(np.mean(raw_tail * raw_tail))) if raw_tail.size else 0.0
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
                decay_slope,
                float(settle_impact_count),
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
        "av_synced": raw_stats["av_synced"],
        "impact_count": impact_count,
        "settle_impact_count": settle_impact_count,
        "decay_slope": round(decay_slope, 4),
        "low_band_ratio": round(low_band_ratio, 4),
        "mid_band_ratio": round(mid_band_ratio, 4),
        "high_band_ratio": round(high_band_ratio, 4),
        "settle_energy_ratio": round(settle_energy_ratio, 4),
    }
    return vec, diagnostics


def extract_features_and_diagnostics(
    wav_path: Path | str,
    active_window_ms: tuple[float, float] | None = None,
    plate_type: str = "clay",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract v5 pure-SciPy acoustic feature vector and human-readable diagnostics."""
    y, sr, raw_stats = load_and_preprocess(
        wav_path,
        active_window_ms=active_window_ms,
        plate_type=plate_type,
    )
    return _extract_features_from_waveform(y, sr, raw_stats)


def extract_features_with_augmentations(
    wav_path: Path | str,
    active_window_ms: tuple[float, float] | None = None,
    plate_type: str = "clay",
    n_aug: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract original acoustic feature vector plus realistic augmented variants for training folds only."""
    y, sr, raw_stats = load_and_preprocess(
        wav_path,
        active_window_ms=active_window_ms,
        plate_type=plate_type,
    )
    base_vec, _ = _extract_features_from_waveform(y, sr, raw_stats)
    if n_aug <= 0:
        return base_vec, []

    rng = np.random.default_rng(seed)
    aug_vecs: list[np.ndarray] = []

    if n_aug >= 1:
        # Variant 0: gentle room noise + slightly lower mic gain
        noise0 = rng.normal(0.0, 0.012, size=y.shape).astype(np.float32)
        y0 = y * 0.88 + noise0
        p0 = float(np.max(np.abs(y0)))
        if p0 > 1e-6:
            y0 = (y0 / p0).astype(np.float32)
        v0, _ = _extract_features_from_waveform(y0, sr, raw_stats)
        aug_vecs.append(v0)

    if n_aug >= 2:
        # Variant 1: +20ms micro time-shift + slightly higher gain + mild room noise
        shift = min(320, max(1, y.size // 20))
        y_shift = np.zeros_like(y)
        y_shift[shift:] = y[:-shift]
        noise1 = rng.normal(0.0, 0.008, size=y.shape).astype(np.float32)
        y1 = y_shift * 1.12 + noise1
        p1 = float(np.max(np.abs(y1)))
        if p1 > 1e-6:
            y1 = (y1 / p1).astype(np.float32)
        v1, _ = _extract_features_from_waveform(y1, sr, raw_stats)
        aug_vecs.append(v1)

    return base_vec, aug_vecs


def extract_features(
    wav_path: Path | str,
    active_window_ms: tuple[float, float] | None = None,
    plate_type: str = "clay",
) -> np.ndarray:
    """Thin wrapper returning only the v5 acoustic feature vector."""
    vec, _ = extract_features_and_diagnostics(
        wav_path,
        active_window_ms=active_window_ms,
        plate_type=plate_type,
    )
    return vec
