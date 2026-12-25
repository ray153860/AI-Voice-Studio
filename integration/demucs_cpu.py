"""Opt-in real inference. No audio, weights or logs are uploaded as artifacts."""
import asyncio
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

# Free Spoken Digit Dataset, Jackson, CC BY-SA 4.0. See docs/DEMUCS_CPU.md.
FIXTURE = (
    "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/"
    "26eb9aaf76e81b692f806f9140c2d2777410d7a1/recordings/7_jackson_32.wav"
)
MODEL = "955717e8-8726e21a.th"


def decode(wav):
    samples, rate = sf.read(io.BytesIO(wav), always_2d=True)
    if rate != 44100 or not np.isfinite(samples).all() or samples.shape[1] != 2:
        raise ValueError("Unexpected output format or non-finite audio")
    if not len(samples) or np.max(np.abs(samples)) >= 1 or not samples.any():
        raise ValueError("Empty, silent or clipped output")
    return samples


async def exercise():
    from voice_studio.app import app

    source = httpx.get(FIXTURE, timeout=45).raise_for_status().content
    info = sf.info(io.BytesIO(source))
    if info.samplerate != 8000 or info.channels != 1 or not 0.1 < info.duration < 2:
        raise ValueError("Unexpected test recording")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/api/workflow/separate",
            data={"device": "cpu", "model": "htdemucs"},
            files={"input_audio": ("digit.wav", source, "audio/wav")},
        )
        job_id = response.raise_for_status().json()["id"]
        job = (await client.get(f"/api/jobs/{job_id}")).raise_for_status().json()
        if job["status"] != "completed":
            raise RuntimeError(str(job.get("error", job["log"]))[-1800:])
        if job["result"]["engine"] != "demucs-cli":
            raise RuntimeError("Unexpected engine")
        stems = {}
        for key in ("vocals", "accompaniment"):
            data = (await client.get(job["artifacts"][key])).raise_for_status().content
            stems[key] = decode(data)
    vocals, backing = stems.values()
    if vocals.shape != backing.shape or abs(len(vocals) - info.duration * 44100) > 2:
        raise ValueError("Stem length mismatch")
    if np.array_equal(vocals, backing):
        raise ValueError("Duplicate stems")
    # Allow small differences between FFmpeg and libsndfile resamplers.
    from scipy.signal import resample_poly

    raw, _ = sf.read(io.BytesIO(source))
    reference = resample_poly(raw, 441, 80)
    n = min(len(reference), len(vocals))
    remix = (vocals + backing)[:n].mean(axis=1)
    correlation = float(np.corrcoef(remix, reference[:n])[0, 1])
    if not np.isfinite(correlation) or correlation < 0.90:
        raise ValueError(f"Unexpected reconstruction correlation {correlation}")
    checkpoint = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / MODEL
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not digest.startswith("8726e21a"):
        raise ValueError("Checkpoint does not match upstream hash prefix")
    print(json.dumps({
        "engine": job["result"]["engine"], "device": "cpu", "model_sha256": digest,
        "rate": 44100, "frames": len(vocals), "channels": 2,
        "correlation": correlation,
        "peaks": {name: float(np.max(np.abs(x))) for name, x in stems.items()},
    }, allow_nan=False))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as runtime:
        os.environ["AI_VOICE_STUDIO_DATA_DIR"] = runtime
        asyncio.run(exercise())
