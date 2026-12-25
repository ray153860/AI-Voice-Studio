import io

import httpx
import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.gpt_sovits import GptSovitsAdapter
from voice_studio.engines import EngineRequest


@pytest.mark.anyio
async def test_gpt_sovits_adapter_contract(tmp_path):
    audio = io.BytesIO()
    sf.write(audio, np.full(2400, 0.1, dtype="float32"), 24000, format="WAV")

    async def handler(request):
        payload = __import__("json").loads(request.content)
        assert request.url.path == "/tts"
        assert payload["text"] == "测试文本"
        assert payload["prompt_lang"] == "en"
        assert payload["speed_factor"] == 1.2
        assert payload["ref_audio_path"] == "shared/reference.wav"
        return httpx.Response(200, content=audio.getvalue(), headers={"content-type": "audio/wav"})

    adapter = GptSovitsAdapter(
        "http://engine.test:9880",
        tmp_path,
        transport=httpx.MockTransport(handler),
    )
    result = await adapter.run(EngineRequest(text="测试文本", reference_audio="shared/reference.wav",
                                             parameters={"prompt_lang": "en", "speed_factor": 1.2}))

    assert result.engine == "gpt-sovits-api-v2"
    assert result.sample_rate == 24000
    assert result.metadata["duration"] == pytest.approx(0.1)


@pytest.mark.anyio
async def test_gpt_sovits_adapter_reports_upstream_error(tmp_path):
    async def handler(request):
        return httpx.Response(400, json={"message": "model not loaded"})

    adapter = GptSovitsAdapter("http://engine.test", tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="model not loaded"):
        await adapter.run(EngineRequest(text="text", reference_audio="reference.wav"))


@pytest.mark.anyio
async def test_gpt_sovits_adapter_requires_inputs(tmp_path):
    adapter = GptSovitsAdapter("http://engine.test", tmp_path)
    with pytest.raises(ValueError, match="reference audio"):
        await adapter.run(EngineRequest(text="text"))


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["empty", "silent", "nan", "flac", "garbage"])
async def test_tts_rejects_broken_or_silent_response(tmp_path, case):
    stream = io.BytesIO()
    data = np.full(0 if case == "empty" else 800, 0.1)
    if case == "nan":
        data[-1] = np.nan
    if case == "silent":
        data[:] = 0
    if case == "flac":
        sf.write(stream, data, 8000, format="FLAC")
    elif case != "garbage":
        sf.write(stream, data, 8000, format="WAV", subtype="FLOAT")

    async def handler(request):
        return httpx.Response(200, content=stream.getvalue() or b"invalid")

    adapter = GptSovitsAdapter("http://engine.test", tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="invalid WAV"):
        await adapter.run(EngineRequest(text="test", reference_audio="shared/reference.wav"))
    assert not list(tmp_path.iterdir())


@pytest.mark.anyio
async def test_gpt_sovits_keeps_upstream_exception_detail(tmp_path):
    async def handler(request):
        return httpx.Response(400, json={"message": "tts failed", "Exception": "reference missing"})

    adapter = GptSovitsAdapter("http://engine.test", tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="reference missing"):
        await adapter.run(EngineRequest(text="test", reference_audio="shared/reference.wav"))
