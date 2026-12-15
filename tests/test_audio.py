import numpy as np
import soundfile as sf

from voice_studio.audio import inspect_audio, mix_audio, process_audio


def test_real_wav_workflow(tmp_path):
    src=tmp_path/"in.wav"; dst=tmp_path/"out.wav"
    sf.write(src, (np.sin(np.arange(24000)*.04)*.2).astype("float32"), 24000)
    assert inspect_audio(src)["duration"] == 1.0
    result=process_audio(src,dst)
    data,sr=sf.read(dst)
    assert sr == 24000 and len(data)==24000 and result["peak"] <= .981


def test_real_mix_aligns_lengths_and_prevents_clipping(tmp_path):
    vocals = tmp_path / "vocals.wav"
    accompaniment = tmp_path / "accompaniment.wav"
    output = tmp_path / "mix.wav"
    sf.write(vocals, np.ones((8000, 2), dtype="float32") * 0.8, 8000)
    sf.write(accompaniment, np.ones((4000, 2), dtype="float32") * 0.8, 8000)

    result = mix_audio(vocals, accompaniment, output)
    mixed, sample_rate = sf.read(output, always_2d=True)

    assert sample_rate == 8000
    assert len(mixed) == 8000
    assert result["duration"] == 1.0
    assert result["peak_before_limiter"] > 1
    assert np.max(np.abs(mixed)) <= 0.981


def test_mono_voice_keeps_pitch_and_stereo_backing(tmp_path):
    voice, backing, out = (tmp_path / f"{key}.wav" for key in ("v", "b", "o"))
    t = np.arange(24000) / 24000
    sf.write(voice, 0.25 * np.sin(2 * np.pi * 440 * t), 24000)
    sf.write(backing, np.tile([0.1, -0.1], (66150, 1)), 44100)
    original = voice.read_bytes()
    result = mix_audio(voice, backing, out)
    data, rate = sf.read(out)
    assert rate == 44100 and data.shape == (66150, 2)
    assert result["vocals_sample_rate"] == 24000
    assert result["channels"] == 2
    assert voice.read_bytes() == original
    assert np.allclose(data[:, 0] - data[:, 1], 0.2, atol=1e-4)
    assert np.allclose(data[rate:], [0.1, -0.1], atol=1e-4)
    center = data[:rate].mean(axis=1)
    assert np.argmax(np.abs(np.fft.rfft(center))) == 440
    expected = 0.25 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    assert np.max(np.abs(center[100:-100] - expected[100:-100])) < 0.002


def test_downsampling_rejects_out_of_band_tone(tmp_path):
    voice, backing, out = (tmp_path / f"{key}.wav" for key in ("v", "b", "o"))
    t = np.arange(48000) / 48000
    sf.write(voice, 0.5 * np.sin(2 * np.pi * 12000 * t), 48000)
    sf.write(backing, np.zeros(8000), 16000)
    mix_audio(voice, backing, out)
    data, rate = sf.read(out)
    assert rate == 16000 and data.shape == (16000,)
    assert np.max(np.abs(data[100:-100])) < 0.002


def test_mix_rejects_ambiguous_surround_layout(tmp_path):
    import pytest

    voice, backing, out = (tmp_path / f"{key}.wav" for key in ("v", "b", "o"))
    sf.write(voice, np.ones((800, 3)), 8000)
    sf.write(backing, np.zeros(800), 8000)
    with pytest.raises(ValueError, match="channel"):
        mix_audio(voice, backing, out)
    assert not out.exists()
