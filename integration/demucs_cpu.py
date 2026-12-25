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


def prepare_checkpoint():
    # Pin the file observed from the official server in the first CPU run.
    target = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / MODEL
    target.parent.mkdir(parents=True, exist_ok=True)
    url = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + MODEL
    digest = hashlib.sha256()
    with httpx.stream("GET", url, timeout=90) as response, target.open("xb") as output:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4":
        raise ValueError("Checkpoint changed, review before use")
    return digest.hexdigest()


def decode(wav):
    samples, rate = sf.read(io.BytesIO(wav), always_2d=True)
    if rate != 44100 or not np.isfinite(samples).all() or samples.shape[1] != 2:
        raise ValueError("Unexpected output format or non-finite audio")
    if not len(samples) or np.max(np.abs(samples)) >= 1 or not samples.any():
        raise ValueError("Empty, silent or clipped output")
    return samples


async def exercise():
    from voice_studio.app import app

    digest = prepare_checkpoint()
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
        mixed = (await client.post("/api/workflow/mix", data={"separation_job_id": job_id})).raise_for_status().json()
        mix_job = (await client.get("/api/jobs/" + mixed["id"])).raise_for_status().json()
        if mix_job["status"] != "completed":
            raise RuntimeError("Studio remix failed")
        rendered = decode((await client.get(mix_job["output"])).raise_for_status().content)
        if list(Path(os.environ["AI_VOICE_STUDIO_DATA_DIR"]).glob("outputs/demucs-*")):
            raise RuntimeError("Temporary stems left behind")
    await check_browser(app, job_id)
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
    if rendered.shape != vocals.shape:
        raise ValueError("Unexpected remix dimensions")
    remix = rendered[:n].mean(axis=1)
    correlation = float(np.corrcoef(remix, reference[:n])[0, 1])
    if not np.isfinite(correlation) or correlation < 0.90:
        raise ValueError(f"Unexpected reconstruction correlation {correlation}")
    print(json.dumps({
        "engine": job["result"]["engine"], "device": "cpu", "model_sha256": digest,
        "rate": 44100, "frames": len(vocals), "channels": 2,
        "correlation": correlation,
        "peaks": {name: float(np.max(np.abs(x))) for name, x in stems.items()},
    }, allow_nan=False))


async def check_browser(app, job_id):
    import uvicorn
    from playwright.async_api import async_playwright, expect

    origin = "http://127.0.0.1:8765"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765, access_log=False))
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(60):
            while not server.started:
                if task.done():
                    raise RuntimeError("API failed to start")
                await asyncio.sleep(0.1)
            async with async_playwright() as driver:
                browser = await driver.chromium.launch(channel="chrome")
                page = await browser.new_page()
                errors = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                await page.goto(origin)
                await page.locator("#stemJob").select_option(value=job_id)
                await expect(page.locator("#stemPreview")).to_be_visible()
                await expect(page.locator("#individualTracks")).to_be_hidden()
                for selector in ("#stemVoice", "#stemBacking"):
                    seconds = await page.locator(selector).evaluate(
                        """el => new Promise((resolve, reject) => {
                            el.onloadedmetadata = () => resolve(el.duration);
                            el.onerror = () => reject(Error("Cannot decode stem"));
                            el.load();
                        })"""
                    )
                    if seconds <= 0:
                        raise ValueError("Empty browser preview")
                async with page.expect_response(origin + "/api/workflow/mix") as submitted:
                    await page.get_by_role("button", name="对齐并混合").click()
                response = await submitted.value
                if not response.ok:
                    raise RuntimeError(f"Browser mix request failed: {response.status}")
                await expect(page.locator("#mixPlayer")).to_be_visible()
                if errors:
                    raise RuntimeError(str(errors))
                await browser.close()
                print("Chrome verified both stem previews and the remix workflow")
    finally:
        server.should_exit = True
        await task


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as runtime:
        os.environ["AI_VOICE_STUDIO_DATA_DIR"] = runtime
        asyncio.run(exercise())
