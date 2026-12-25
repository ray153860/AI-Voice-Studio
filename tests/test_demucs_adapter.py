import numpy as np
import pytest
import soundfile as sf

from voice_studio.adapters.demucs import DemucsAdapter
from voice_studio.engines import EngineRequest


@pytest.mark.anyio
async def test_demucs_contract_with_simulated_process(tmp_path):
    input_audio = tmp_path / "song.wav"
    sf.write(input_audio, np.zeros(4410, dtype="float32"), 44100)
    captured = {}

    async def executor(command, cwd, timeout):
        captured["command"] = list(command)
        output_root = __import__("pathlib").Path(command[command.index("-o") + 1])
        stem_dir = output_root / "htdemucs" / "song"
        stem_dir.mkdir(parents=True)
        sf.write(stem_dir / "vocals.wav", np.zeros(4410, dtype="float32"), 44100)
        sf.write(stem_dir / "no_vocals.wav", np.zeros(4410, dtype="float32"), 44100)
        return 0, "Separated", ""

    adapter = DemucsAdapter("demucs-engine", tmp_path / "outputs", executor=executor)
    result = await adapter.run(EngineRequest(input_audio=str(input_audio)))

    assert captured["command"][0:2] == ["demucs-engine", "--two-stems=vocals"]
    assert not list((tmp_path / "outputs").glob("demucs-*"))
    assert result.sample_rate == 44100
    assert set(result.artifacts) == {"vocals", "accompaniment"}
    assert all(__import__("pathlib").Path(path).is_file() for path in result.artifacts.values())


@pytest.mark.anyio
async def test_demucs_requires_input(tmp_path):
    adapter = DemucsAdapter("demucs", tmp_path)
    with pytest.raises(ValueError, match="input audio"):
        await adapter.run(EngineRequest())


@pytest.mark.anyio
@pytest.mark.parametrize("fault", ["process", "missing", "empty", "nan", "length", "rate", "channels"])
async def test_bad_demucs_pair_leaves_no_outputs(tmp_path, fault):
    song = tmp_path / "song.wav"
    sf.write(song, np.zeros(4410), 44100)
    out = tmp_path / "out"

    async def executor(command, cwd, timeout):
        folder = cwd / "htdemucs" / "song"
        folder.mkdir(parents=True)
        sf.write(folder / "vocals.wav", np.zeros(4410), 44100)
        if fault == "process":
            return 1, "", "upstream failed"
        if fault != "missing":
            frames = {"empty": 0, "length": 4409}.get(fault, 4410)
            samples = np.zeros((frames, 2 if fault == "channels" else 1))
            if fault == "nan":
                samples[-1] = np.nan
            rate = 48000 if fault == "rate" else 44100
            sf.write(folder / "no_vocals.wav", samples, rate, subtype="FLOAT")
        return 0, "", ""

    adapter = DemucsAdapter("demucs", out, executor=executor)
    with pytest.raises(RuntimeError, match="Demucs"):
        await adapter.run(EngineRequest(input_audio=str(song)))
    assert not list(out.iterdir())
    assert song.exists()


@pytest.mark.anyio
async def test_demucs_rejects_path_as_model(tmp_path):
    song = tmp_path / "input.wav"
    sf.write(song, np.zeros(4410), 44100)
    request = EngineRequest(input_audio=str(song), parameters={"model": "../external"})
    with pytest.raises(ValueError, match="model name"):
        await DemucsAdapter("demucs", tmp_path).run(request)
