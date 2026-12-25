import asyncio
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from ..engines import EngineRequest, EngineResult
from .applio import ProcessExecutor, execute_process


class DemucsAdapter:
    name = "demucs-cli"
    capability = "vocal_separation"

    def __init__(
        self,
        executable: str,
        output_dir: Path,
        timeout_seconds: float = 1800,
        executor: ProcessExecutor = execute_process,
    ):
        self.executable = executable
        self.output_dir = output_dir
        self.timeout_seconds = timeout_seconds
        self.executor = executor

    async def run(self, request: EngineRequest) -> EngineResult:
        if not request.input_audio:
            raise ValueError("Demucs requires input audio")
        input_path = Path(request.input_audio)
        if not input_path.is_file():
            raise ValueError("Demucs input audio does not exist")
        model = str(request.parameters.get("model", "htdemucs"))
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", model):
            raise ValueError("Invalid Demucs model name")
        source = input_path.resolve()
        if source.stem in {".", ".."}:
            raise ValueError("Invalid input audio name")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="demucs-", dir=self.output_dir) as tmp:
            work_dir = Path(tmp).resolve()
            command = [
                self.executable, "--two-stems=vocals", "-n", model,
                "-o", str(work_dir), str(source),
            ]
            device = request.parameters.get("device")
            if device:
                command[1:1] = ["-d", str(device)]
            code, stdout, stderr = await self.executor(command, work_dir, self.timeout_seconds)
            if code != 0:
                raise RuntimeError(f"Demucs separation failed ({code}): {(stderr or stdout).strip()}")
            stem_dir = work_dir / model / source.stem
            paths = [stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"]
            if any(not path.is_file() or path.resolve() != path for path in paths):
                raise RuntimeError("Demucs did not create both vocals.wav and no_vocals.wav")
            info = await asyncio.to_thread(_verify_pair, *paths)
            vocals = self.output_dir / f"vocals-{uuid.uuid4().hex}.wav"
            accompaniment = self.output_dir / f"accompaniment-{uuid.uuid4().hex}.wav"
            paths[0].replace(vocals)
            try:
                paths[1].replace(accompaniment)
            except OSError:
                vocals.unlink(missing_ok=True)
                raise
        return EngineResult(
            output_audio=str(vocals),
            sample_rate=info.samplerate,
            engine=self.name,
            metadata={
                "model": model,
                "channels": info.channels,
                "frames": info.frames,
                "vocals_duration": info.duration,
                "accompaniment_duration": info.duration,
                "stdout": stdout[-2000:],
            },
            artifacts={"vocals": str(vocals), "accompaniment": str(accompaniment)},
        )


def _verify_pair(vocals: Path, backing: Path):
    """Validate both complete streams before either is exposed as a result."""
    try:
        left, right = sf.info(vocals), sf.info(backing)
        for path, info in ((vocals, left), (backing, right)):
            if info.frames < 1 or info.format not in {"WAV", "WAVEX", "RF64"}:
                raise ValueError("Expected a non-empty WAV")
            frames = 0
            for block in sf.blocks(path, blocksize=65536, dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError("Non-finite audio")
                frames += len(block)
            if frames != info.frames:
                raise ValueError("Incomplete stream")
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError("Demucs created invalid WAV stems") from error
    if (left.frames, left.samplerate, left.channels) != (right.frames, right.samplerate, right.channels):
        raise RuntimeError("Demucs stems have mismatched lengths, rates or channels")
    return left
