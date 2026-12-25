"""Real GPT-SoVITS v2 integration on a disposable CPU runner. No audio artifacts."""
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import httpx
import numpy as np
import soundfile as sf

REVISION = "8f8857563c040d542de108a2c18b0425abd6c9c5"
WEIGHTS = {
    "chinese-hubert-base/pytorch_model.bin":
        "24164f129c66499d1346e2aa55f183250c223161ec2770c0da3d3b08cf432d3c",
    "chinese-roberta-wwm-ext-large/pytorch_model.bin":
        "e53a693acc59ace251d143d068096ae0d7b79e4b1b503fa84c9dcf576448c1d8",
    "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt":
        "732f94e63b148066e24c7f9d2637f3374083e637635f07fbdb695dee20ddbe1f",
    "gsv-v2final-pretrained/s2G2333k.pth":
        "924fdccaa3c574bf139c25c9759aa1ed3b3f99e19a7c529ee996c2bc17663695",
}
FIXTURE = (
    "https://raw.githubusercontent.com/coqui-ai/TTS/"
    "dbf1a08a0d4e47fdad6172e433eeb34bc6b13b4e/tests/data/ljspeech/"
)
ORIGIN = "http://127.0.0.1:9880"


def prepare(root):
    # The zh segmenter sets a custom fast-langdetect cache; provision it first.
    (root / "GPT_SoVITS/pretrained_models/fast_langdetect").mkdir(parents=True, exist_ok=True)
    configs = [
        "chinese-hubert-base/config.json",
        "chinese-hubert-base/preprocessor_config.json",
        "chinese-roberta-wwm-ext-large/config.json",
        "chinese-roberta-wwm-ext-large/tokenizer.json",
    ]
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for name in [*configs, *WEIGHTS]:
            path = root / "GPT_SoVITS" / "pretrained_models" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/lj1995/GPT-SoVITS/resolve/{REVISION}/{name}"
            digest = hashlib.sha256()
            with client.stream("GET", url) as response, path.open("wb") as target:
                if response.status_code != 200:
                    raise RuntimeError(f"Failed to download {name}: {response.status_code}")
                for block in response.iter_bytes():
                    target.write(block)
                    digest.update(block)
            if name in WEIGHTS and digest.hexdigest() != WEIGHTS[name]:
                raise ValueError(f"Weight digest mismatch for {name}")
        reference = client.get(FIXTURE + "wavs/LJ001-0004.wav").raise_for_status().content
        rows = client.get(FIXTURE + "metadata.csv").raise_for_status().text.splitlines()
        transcript = next(row.split("|")[2] for row in rows if row.startswith("LJ001-0004|"))
    config = (root / "GPT_SoVITS/configs/tts_infer.yaml").read_text(encoding="utf8")
    config = config.replace("device: cuda", "device: cpu").replace("is_half: true", "is_half: false")
    (root / "cpu.yaml").write_text(config, encoding="utf8")
    if not 3 <= sf.info(io.BytesIO(reference)).duration <= 10:
        raise ValueError("Reference duration outside v2 range")
    return reference, transcript


async def browser_check(app, outputs, reference, transcript):
    import uvicorn
    from playwright.async_api import async_playwright

    origin = "http://127.0.0.1:8765"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765, access_log=False))
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(360):
            while not server.started:
                if task.done():
                    raise RuntimeError("Studio failed to start")
                await asyncio.sleep(0.1)
            async with async_playwright() as driver:
                browser = await driver.chromium.launch(channel="chrome")
                page = await browser.new_page()
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                await page.goto(origin)
                await page.locator("#ttsLanguage").select_option("zh")
                await page.locator("#ttsPromptLanguage").select_option("en")
                await page.locator("#ttsSpeed").fill("1.25")
                for url in outputs:
                    seconds = await page.locator("#ttsPlayer").evaluate(
                        """(player, url) => new Promise((resolve, reject) => {
                            player.onloadeddata = () => resolve(player.duration);
                            player.onerror = () => reject(Error("Speech decoding failed"));
                            player.preload = "auto";
                            player.src = url;
                            player.load();
                        })""", url
                    )
                    if not 0.4 <= seconds <= 20:
                        raise ValueError("Unexpected browser duration")
                await page.locator("#ttsText").fill("现在测试语速。")
                await page.locator("#ttsPrompt").fill(transcript)
                await page.locator("#ttsReference").set_input_files({
                    "name": "public.wav", "mimeType": "audio/wav", "buffer": reference,
                })
                await page.locator("#ttsSubmit").click()
                await page.locator("#ttsDownload").wait_for(state="visible", timeout=310000)
                output = await page.locator("#ttsDownload").get_attribute("href")
                if not output or output in outputs or not output.startswith("/api/outputs/"):
                    raise RuntimeError("UI did not expose a fresh output")
                if await page.locator("#ttsPlayer").get_attribute("src") != output:
                    raise RuntimeError("Player and download refer to different outputs")
                if errors:
                    raise RuntimeError(str(errors))
                await browser.close()
                print("Chrome decoded all speech outputs and submitted a new job")
    finally:
        server.should_exit = True
        await task


async def check(proc, reference, transcript):
    from voice_studio.app import app

    async with httpx.AsyncClient(base_url=ORIGIN, trust_env=False) as engine:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError("Engine exited during startup")
            try:
                if (await engine.get("/openapi.json")).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("GPT-SoVITS startup exceeded five minutes")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://studio"
    ) as client:
        outputs = []
        for lang, seed, text in [
            ("en", 834520179, "This is a test of the voice studio."),
            ("zh", 1596617372, "这是一次语音合成测试。"),
            ("zh", 42, "这是一次语音合成测试。"),
            ("zh", 2026, "这是一次语音合成测试。"),
        ]:
            response = await client.post(
                "/api/workflow/tts",
                data={"text": text, "seed": str(seed), "text_lang": lang, "prompt_lang": "en", "prompt_text": transcript},
                files={"reference_audio": ("public.wav", reference, "audio/wav")},
            )
            jid = response.raise_for_status().json()["id"]
            job = (await client.get(f"/api/jobs/{jid}")).raise_for_status().json()
            if job["status"] != "completed":
                raise RuntimeError(str(job.get("error", job["log"]))[-1400:])
            if job["result"]["seed"] != seed:
                raise RuntimeError("Unexpected TTS seed")
            if job["result"]["engine"] != "gpt-sovits-api-v2":
                raise RuntimeError("Unexpected engine")
            wav = (await client.get(job["output"])).raise_for_status().content
            outputs.append(job["output"])
            signal, rate = sf.read(io.BytesIO(wav), always_2d=True)
            if wav == reference or rate != 32000 or not 0.4 <= len(signal) / rate <= 20:
                raise ValueError("Unexpected synthesized audio")
            rms = float(np.sqrt(np.mean(signal ** 2)))
            if not np.isfinite(signal).all() or rms < 0.001:
                raise ValueError("Invalid or silent output")
            folder = Path(os.environ["AI_VOICE_STUDIO_DATA_DIR"])
            (folder / f"{lang}-{seed}.wav").write_bytes(wav)
            (folder / f"{lang}-{seed}.txt").write_text(text, encoding="utf8")
            print(json.dumps({
                "engine": "GPT-SoVITS v2", "device": "cpu", "language": lang,
                "seed": seed, "rate": rate, "frames": len(signal), "channels": signal.shape[1],
                "rms": rms, "peak": float(np.abs(signal).max()),
                "clipped_ratio": float(np.mean(np.abs(signal) >= 0.999)),
            }), flush=True)
        await browser_check(app, outputs, reference, transcript)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    reference, transcript = prepare(root)
    with tempfile.TemporaryDirectory() as runtime:
        os.environ["AI_VOICE_STUDIO_DATA_DIR"] = runtime
        os.environ["GPT_SOVITS_URL"] = ORIGIN
        proc = subprocess.Popen(
            [sys.argv[2], "api_v2.py", "-a", "127.0.0.1", "-p", "9880", "-c", "cpu.yaml"],
            cwd=root,
        )
        try:
            asyncio.run(check(proc, reference, transcript))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        subprocess.run(
            [sys.argv[2], str(Path(__file__).with_name("check_transcript.py")), runtime],
            check=True,
            timeout=360,
        )
