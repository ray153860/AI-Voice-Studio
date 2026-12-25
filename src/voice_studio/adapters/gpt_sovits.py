import uuid
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from ..engines import EngineRequest, EngineResult


class GptSovitsAdapter:
    name = "gpt-sovits-api-v2"
    capability = "tts"

    def __init__(
        self,
        base_url: str,
        output_dir: Path,
        timeout_seconds: float = 300,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.output_dir = output_dir
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    async def run(self, request: EngineRequest) -> EngineResult:
        if not request.text or not request.reference_audio:
            raise ValueError("GPT-SoVITS requires text and a reference audio path")
        params = request.parameters
        payload = {
            "text": request.text,
            "text_lang": params.get("text_lang", "zh"),
            "ref_audio_path": request.reference_audio,
            "prompt_lang": params.get("prompt_lang", "zh"),
            "prompt_text": params.get("prompt_text", ""),
            "top_k": params.get("top_k", 15),
            "top_p": params.get("top_p", 1),
            "temperature": params.get("temperature", 1),
            "text_split_method": params.get("text_split_method", "cut5"),
            "speed_factor": params.get("speed_factor", 1.0),
            "seed": params.get("seed", -1),
            "media_type": "wav",
            "streaming_mode": False,
        }
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            transport=self.transport,
            trust_env=False,
        ) as client:
            response = await client.post("/tts", json=payload)
        if response.status_code != 200:
            try:
                body = response.json()
                detail = body.get("message", response.text) if isinstance(body, dict) else response.text
                if isinstance(body, dict) and body.get("Exception"):
                    detail = f"{detail} — {body['Exception']}"
            except ValueError:
                detail = response.text
            raise RuntimeError(f"GPT-SoVITS request failed ({response.status_code}): {str(detail)[:1200]}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output = self.output_dir / f"gpt-sovits-{uuid.uuid4().hex}.wav"
        try:
            output.write_bytes(response.content)
            info = sf.info(output)
            if info.format not in {"WAV", "WAVEX"} or not info.frames:
                raise ValueError("Missing WAV frames")
            peak = 0.0
            frames = 0
            for block in sf.blocks(output, blocksize=65536, dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError("Non-finite samples")
                peak = max(peak, float(np.max(np.abs(block))))
                frames += len(block)
            if not peak or frames != info.frames:
                raise ValueError("Silent or incomplete speech")
        except (RuntimeError, ValueError, OSError) as error:
            output.unlink(missing_ok=True)
            raise RuntimeError("GPT-SoVITS returned an invalid WAV response") from error
        return EngineResult(
            output_audio=str(output),
            sample_rate=info.samplerate,
            engine=self.name,
            metadata={
                "duration": info.duration,
                "peak": peak,
                "seed": payload["seed"],
                "text_lang": payload["text_lang"],
                "prompt_lang": payload["prompt_lang"],
                "speed_factor": payload["speed_factor"],
            },
        )
