"""Kokoro trilingual speech endpoint supporting 24 kHz PCM and MP3 output."""

import asyncio
import os
import re
import subprocess
import threading
from functools import lru_cache

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field

SAMPLE_RATE = 24000
# 沒有可唸內容（只有標點、符號或表情）時回傳的靜音長度；無聲也必須是成功回應，而不是錯誤。
SILENCE_SECONDS = 0.05
SILENCE = bytes(int(SAMPLE_RATE * SILENCE_SECONDS) * 2)
SPEAKABLE = re.compile(r"\w")

DEFAULT_VOICES = {
    "z": "zm_yunjian",
    "a": "af_heart",
    "e": "ef_dora",
}

WARMUP_TEXTS = {
    "z": "你好，歡迎使用語音對話。",
    "a": "Hello, welcome to voice chat.",
    "e": "Hola, bienvenido al chat de voz.",
}

_LANGUAGE_MAP = {
    "zh": "z",
    "zh-tw": "z",
    "zh-cn": "z",
    "chinese": "z",
    "z": "z",
    "en": "a",
    "en-us": "a",
    "en-gb": "a",
    "english": "a",
    "a": "a",
    "es": "e",
    "es-es": "e",
    "es-mx": "e",
    "spanish": "e",
    "e": "e",
}

_KOKORO_VOICE_RE = re.compile(r"^[abefhijpz][fm]_[a-z0-9_]+$")


class SpeechRequest(BaseModel):
    input: str = Field(min_length=1)
    response_format: str = "pcm"
    language: str | None = None
    voice: str | None = None


def normalize_language(language: str | None) -> str:
    """Normalize ISO / display language names into Kokoro lang_code ('z', 'a', 'e')."""
    if language is None or not language.strip():
        return "z"
    key = language.strip().lower().replace("_", "-")
    code = _LANGUAGE_MAP.get(key)
    if code is None:
        raise ValueError(f"unsupported language: {language}")
    return code


def resolve_voice(
    requested_voice: str | None,
    lang_code: str,
    default_voices: dict[str, str] | None = None,
    loaded_voices: set[str] | None = None,
) -> str:
    """Resolve requested voice, ignoring non-Kokoro names like OpenAI presets."""
    defaults = default_voices or DEFAULT_VOICES
    if requested_voice:
        candidate = requested_voice.strip()
        if candidate and (
            _KOKORO_VOICE_RE.match(candidate)
            or (loaded_voices is not None and candidate in loaded_voices)
        ):
            return candidate
    return defaults.get(lang_code, DEFAULT_VOICES["z"])


@lru_cache(maxsize=1)
def _get_opencc():
    from opencc import OpenCC

    return OpenCC("t2s")


def prepare_text(text: str, lang_code: str, to_simplified=None) -> str:
    """Convert Traditional Chinese to Simplified for Kokoro g2p; leave en/es untouched."""
    if lang_code != "z":
        return text
    converter = to_simplified or _get_opencc().convert
    return converter(text)


def encode_mp3(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode 16-bit little-endian mono PCM to MP3 strictly in memory (zero temp files)."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-f",
            "mp3",
            "-b:a",
            "64k",
            "pipe:1",
        ],
        input=pcm_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def render_pcm(synthesize, text, cancelled, lang_code="z", voice=DEFAULT_VOICES["z"]):
    """Synthesize text to 16-bit LE PCM; returns silence for non-speakable text or None if cancelled."""
    if not SPEAKABLE.search(text):
        return SILENCE
    chunks = []
    for chunk in synthesize(text, lang_code, voice):
        if cancelled.is_set():
            return None
        chunks.append(np.asarray(chunk, dtype=np.float32))
    if cancelled.is_set():
        return None
    samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if samples.size == 0:
        return SILENCE
    return (np.clip(samples, -1.0, 1.0 - 1.0 / 32768) * 32768).astype("<i2").tobytes()


def create_app(
    synthesize,
    default_voices: dict[str, str] | None = None,
    loaded_voices: set[str] | None = None,
    to_simplified=None,
    mp3_encoder=encode_mp3,
):
    app = FastAPI()
    # 用 asyncio 鎖排隊，等待中的請求不佔用執行緒池，/health 也不會被它們擠掉。
    lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/audio/speech")
    async def speech(request: SpeechRequest, http_request: Request):
        if request.response_format not in ("pcm", "mp3") or not request.input.strip():
            raise HTTPException(status_code=400, detail="invalid speech request")
        try:
            lang_code = normalize_language(request.language)
        except ValueError:
            raise HTTPException(status_code=400, detail="unsupported language") from None

        voice = resolve_voice(request.voice, lang_code, default_voices, loaded_voices)
        text = prepare_text(request.input, lang_code, to_simplified)
        cancelled = threading.Event()

        async def serialized():
            async with lock:
                if cancelled.is_set():
                    return None
                return await run_in_threadpool(
                    render_pcm, synthesize, text, cancelled, lang_code, voice
                )

        work = asyncio.ensure_future(serialized())
        # 取消後沒人會 await 它，先接住結果，避免「從未取得例外」的警告。
        work.add_done_callback(lambda task: task.cancelled() or task.exception())
        while True:
            done, _ = await asyncio.wait({work}, timeout=0.1)
            if done:
                break
            if await http_request.is_disconnected():
                # 打斷時協調器會斷線：排隊中的直接放棄，合成中的在下一段之間停止。
                cancelled.set()
                work.cancel()
                return Response(status_code=499)
        try:
            audio = work.result()
        except Exception:
            raise HTTPException(status_code=500, detail="speech synthesis failed") from None
        if audio is None:
            return Response(status_code=499)
        if request.response_format == "mp3":
            try:
                mp3 = await run_in_threadpool(mp3_encoder, audio)
            except Exception:
                raise HTTPException(status_code=500, detail="speech encoding failed") from None
            return Response(mp3, media_type="audio/mpeg")
        return Response(
            audio,
            media_type="application/octet-stream",
            headers={"X-Sample-Rate": str(SAMPLE_RATE)},
        )

    return app


def make_synthesizer(pipelines: dict[str, object]):
    def synthesize(text: str, lang_code: str = "z", voice: str = DEFAULT_VOICES["z"]):
        pipeline = pipelines[lang_code]
        for _, _, audio in pipeline(text, voice=voice):
            yield audio.numpy()

    return synthesize


def detect_device() -> str:
    requested = os.environ.get("KOKORO_DEVICE", "auto").strip().lower()
    if requested != "auto":
        return requested
    import torch

    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    from kokoro import KModel, KPipeline

    device = detect_device()
    shared_model = KModel().to(device).eval()
    pipelines = {
        code: KPipeline(lang_code=code, model=shared_model, device=device)
        for code in ("z", "a", "e")
    }
    default_voices = {
        "z": os.environ.get("KOKORO_VOICE_ZH")
        or os.environ.get("KOKORO_VOICE")
        or DEFAULT_VOICES["z"],
        "a": os.environ.get("KOKORO_VOICE_EN") or DEFAULT_VOICES["a"],
        "e": os.environ.get("KOKORO_VOICE_ES") or DEFAULT_VOICES["e"],
    }
    loaded_voices = set()
    for code, voice in default_voices.items():
        pipelines[code].load_voice(voice)
        loaded_voices.add(voice)

    synthesize = make_synthesizer(pipelines)
    # 預熱三語：第一次推論會做延遲載入與裝置核心初始化，先在啟動時付掉，/health 才代表真的可用。
    for code, warmup_text in WARMUP_TEXTS.items():
        prepared = prepare_text(warmup_text, code)
        if not list(synthesize(prepared, code, default_voices[code])):
            raise RuntimeError(f"Kokoro warm-up produced no audio for {code}")

    uvicorn.run(
        create_app(synthesize, default_voices=default_voices, loaded_voices=loaded_voices),
        host="0.0.0.0",
        port=8100,
        access_log=False,
    )


if __name__ == "__main__":
    main()
