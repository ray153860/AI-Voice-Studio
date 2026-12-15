from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def inspect_audio(path: Path):
    info = sf.info(path)
    if info.frames < 1 or info.samplerate < 1:
        raise ValueError("Audio is empty or invalid")
    return {"sample_rate": info.samplerate, "channels": info.channels, "duration": info.duration, "format": info.format}

def process_audio(source: Path, target: Path):
    data, sr = sf.read(source, dtype="float32", always_2d=True)
    peak = float(np.max(np.abs(data)))
    if peak == 0:
        raise ValueError("Cannot normalize silent audio")
    data = data * min(0.98 / peak, 1.0)
    fade = min(int(sr * .01), len(data) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        data[:fade] *= ramp
        data[-fade:] *= ramp[::-1]
    sf.write(target, data, sr, subtype="PCM_16")
    return {"sample_rate": sr, "duration": len(data) / sr, "peak": float(np.max(np.abs(data)))}


def mix_audio(
    vocals_path: Path,
    accompaniment_path: Path,
    target: Path,
    vocal_gain_db: float = 0,
    accompaniment_gain_db: float = 0,
):
    vocals, vocals_sr = sf.read(vocals_path, dtype="float32", always_2d=True)
    accompaniment, accompaniment_sr = sf.read(accompaniment_path, dtype="float32", always_2d=True)
    channels = max(vocals.shape[1], accompaniment.shape[1])
    if vocals.shape[1] != accompaniment.shape[1] and channels > 2:
        raise ValueError("Only mono and stereo channel layouts can be combined")
    if vocals_sr != accompaniment_sr:
        if min(vocals_sr, accompaniment_sr) < 8000 or max(vocals_sr, accompaniment_sr) > 192000:
            raise ValueError("Automatic resampling requires rates between 8000 and 192000 Hz")
        frames = (len(vocals) * accompaniment_sr + vocals_sr - 1) // vocals_sr
        if frames * channels > 64_000_000:
            raise ValueError("Resampled track too large. Split it into shorter clips.")
        vocals = resample_poly(vocals, accompaniment_sr, vocals_sr, axis=0)
    # Keep mono tracks as (frames, 1) so NumPy broadcasts across stereo.
    length = max(len(vocals), len(accompaniment))
    vocals = np.pad(vocals, ((0, length - len(vocals)), (0, 0)))
    accompaniment = np.pad(accompaniment, ((0, length - len(accompaniment)), (0, 0)))
    mixed = vocals * (10 ** (vocal_gain_db / 20)) + accompaniment * (10 ** (accompaniment_gain_db / 20))
    source_peak = float(np.max(np.abs(mixed)))
    limiter_gain = min(0.98 / source_peak, 1.0) if source_peak else 1.0
    mixed *= limiter_gain
    sf.write(target, mixed, accompaniment_sr, subtype="PCM_16")
    return {
        "sample_rate": accompaniment_sr,
        "vocals_sample_rate": vocals_sr,
        "channels": channels,
        "duration": length / accompaniment_sr,
        "peak_before_limiter": source_peak,
        "limiter_gain": limiter_gain,
        "peak": float(np.max(np.abs(mixed))),
    }
