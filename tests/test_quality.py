import numpy as np
import soundfile as sf

from voice_studio.quality import analyze_audio, analyze_pitch, compare_audio


def test_audio_quality_metrics_detect_gap_and_clipping(tmp_path):
    sample_rate = 1000
    audio = np.ones(sample_rate, dtype="float32") * 0.2
    audio[300:400] = 0
    audio[700:710] = 1
    path = tmp_path / "quality.wav"
    sf.write(path, audio, sample_rate, subtype="FLOAT")

    result = analyze_audio(path)

    assert result["duration"] == 1
    assert result["clipped_samples"] == 10
    assert result["interior_silent_gaps"] == 1
    assert result["flags"]["clipping_detected"] is True
    assert result["flags"]["possible_dropouts"] is True


def test_compare_audio_reports_deltas_without_quality_claim(tmp_path):
    before = tmp_path / "before.wav"
    after = tmp_path / "after.wav"
    sf.write(before, np.ones(1000, dtype="float32"), 1000, subtype="FLOAT")
    sf.write(after, np.ones(1000, dtype="float32") * 0.5, 1000, subtype="FLOAT")

    result = compare_audio(before, after)

    assert result["delta_after_minus_before"]["clipping_ratio"] == -1
    assert result["delta_after_minus_before"]["peak"] == -0.5
    assert "not a listening-quality verdict" in result["interpretation"]


def test_pitch_analysis_detects_one_octave_change():
    sample_rate = 8000
    time = np.arange(sample_rate, dtype="float32") / sample_rate
    audio = np.concatenate(
        [
            np.sin(2 * np.pi * 220 * time) * 0.4,
            np.sin(2 * np.pi * 440 * time) * 0.4,
        ]
    ).astype("float32")

    result = analyze_pitch(audio, sample_rate)

    assert result["voiced_ratio"] > 0.9
    assert 210 < result["pitch_low_hz"] < 230
    assert 420 < result["pitch_high_hz"] < 460
    assert 10 < result["range_semitones"] < 14


def test_localizes_only_new_silence_across_sample_rates(tmp_path):
    before, after = tmp_path / "source.wav", tmp_path / "output.wav"
    for path, rate in ((before, 11025), (after, 16000)):
        audio = np.full((rate * 10, 2), [0.2, -0.2])
        audio[:rate] = audio[-rate:] = 0
        audio[2 * rate:3 * rate] = 0
        if path == after:
            audio[8 * rate:8 * rate + rate // 10] = 0
            audio[5 * rate:5 * rate + rate // 25] = 0
        sf.write(path, audio, rate)
    result = compare_audio(before, after)
    assert result["after"]["interior_silent_gaps"] == 2
    assert result["new_silence"]["segments"] == [{"start_ms": 8000, "end_ms": 8100}]
    assert result["new_silence"]["count"] == 1


def test_shorter_source_does_not_create_candidates(tmp_path):
    source, output = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(source, np.full(800, 0.25), 8000)
    signal = np.full(4000, 0.25)
    signal[1600:2400] = 0
    sf.write(output, signal, 8000)
    report = compare_audio(source, output)
    assert report["new_silence"]["count"] == 0
    assert report["duration_delta_ms"] == 400


def test_segment_limit_preserves_total(tmp_path):
    path = tmp_path / "repeated.wav"
    sf.write(path, np.tile(np.repeat([0.2, 0., 0.2], 480), 105), 8000)
    result = analyze_audio(path)
    assert result["interior_silent_gaps"] == 105
    assert len(result["silence_segments"]) == 100
