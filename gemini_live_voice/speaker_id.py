"""Who is speaking: local voice fingerprints (sherpa-onnx CAM++ model, CPU, no internet).

Enrollment: put a few WAV clips (16 kHz mono PCM16, a few seconds each) of each person in
<folder>/<Name>/*.wav (read at start), or say "learn my voice" (learn_voice tool, live).
"""
import datetime
import logging
import pathlib
import re
import wave

import numpy as np

log = logging.getLogger("gemini_live_voice")


def pcm_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768


def read_wav(path: pathlib.Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path.name}: needs 16 kHz mono 16-bit")
        return w.readframes(w.getnframes())


def frame_rms(pcm: bytes) -> np.ndarray:
    """RMS of each 20 ms frame (320 samples)."""
    x = np.frombuffer(pcm[: len(pcm) // 640 * 640], dtype="<i2").reshape(-1, 320).astype(np.float32)
    return np.sqrt((x ** 2).mean(axis=1))


# Far-field Voice PE mic: room noise RMS ~50-300, speech peaks 1000-8000
SPEECH_RMS = 300


def from_speech(pcm: bytes) -> bytes:
    """Cut leading silence (the chime gap). Cutting silence inside speech scored worse in tests."""
    loud = np.nonzero(frame_rms(pcm) > SPEECH_RMS)[0]
    return pcm[loud[0] * 640:] if len(loud) else b""


def speech_seconds(pcm: bytes) -> float:
    return float((frame_rms(pcm) > SPEECH_RMS).sum()) * 0.02


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


class Speakers:
    def __init__(self, model: str, folder: pathlib.Path, threshold: float):
        import sherpa_onnx
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=1))
        self.threshold, self.folder = threshold, folder
        self.people: dict[str, np.ndarray] = {}
        for d in sorted(p for p in folder.glob("*") if p.is_dir()):
            embs = []
            for f in sorted(d.glob("*.wav")):
                try:
                    embs.append(self.embed(read_wav(f)))
                except ValueError as e:
                    log.warning("speaker clip skipped: %s", e)
            if embs:
                self.people[d.name] = unit(np.mean(embs, axis=0))
        log.info("voices enrolled: %s", {n: len(list((folder / n).glob("*.wav"))) for n in self.people})

    def embed(self, pcm: bytes) -> np.ndarray:
        s = self.ex.create_stream()
        s.accept_waveform(16000, pcm_to_float(pcm))
        s.input_finished()
        return unit(np.array(self.ex.compute(s)))

    def identify(self, pcm: bytes) -> tuple[str | None, float]:
        """Best match and its cosine score; None when nobody is close enough."""
        if not self.people:
            return None, 0.0
        e = self.embed(pcm)
        name, score = max(((n, float(e @ v)) for n, v in self.people.items()), key=lambda x: x[1])
        return (name if score >= self.threshold else None), score

    def learn(self, name: str, pcm: bytes) -> str:
        """Save this conversation's mic audio as a clip of `name` and add it to their fingerprint."""
        name = " ".join(name.split()).title()
        if not re.fullmatch(r"[^\W\d_][\w '-]{0,30}", name) or ".." in name:  # becomes a folder name
            return "error: give just the person's first name"
        if speech_seconds(pcm) < 5:
            return "not enough speech yet: ask them to talk for about ten more seconds, then try again"
        d = self.folder / name
        d.mkdir(parents=True, exist_ok=True)
        with wave.open(str(d / f"{datetime.datetime.now():%Y%m%d-%H%M%S}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes(pcm)
        embs = [self.embed(read_wav(f)) for f in sorted(d.glob("*.wav"))]
        self.people[name] = unit(np.mean(embs, axis=0))
        return f"learned {name}'s voice ({len(embs)} clips)"
