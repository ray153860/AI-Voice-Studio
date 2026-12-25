"""Independent CPU transcription of this run's temporary, non-personal test output."""
from difflib import SequenceMatcher
import json
from pathlib import Path
import sys
import unicodedata

from opencc import OpenCC
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL = "openai/whisper-base"
REV = "e37978b90ca9030d5170a5c07aadb050351a65bb"


def normalize(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def verify(folder):
    processor = WhisperProcessor.from_pretrained(MODEL, revision=REV)
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL, revision=REV, use_safetensors=True
    ).eval()
    converter = OpenCC("t2s")
    for wav in sorted(folder.glob("*.wav")):
        lang, seed = wav.stem.split("-")
        signal, rate = sf.read(wav, always_2d=True, dtype="float32")
        audio = resample_poly(signal.mean(axis=1), 16000, rate)
        features = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = model.generate(**features, language=lang, task="transcribe", max_new_tokens=48)
        transcript = processor.batch_decode(ids, skip_special_tokens=True)[0]
        expected = wav.with_suffix(".txt").read_text(encoding="utf8")
        ratio = SequenceMatcher(None, normalize(expected), normalize(transcript)).ratio()
        simplified = converter.convert(transcript) if lang == "zh" else transcript
        score = SequenceMatcher(None, normalize(expected), normalize(simplified)).ratio()
        print(json.dumps({
            "language": lang, "seed": seed, "asr_similarity": round(ratio, 3),
            "simplified_similarity": round(score, 3), "public_test_transcript": transcript,
        }, ensure_ascii=False, allow_nan=False))
        if not normalize(transcript):
            raise RuntimeError("Empty transcript")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
