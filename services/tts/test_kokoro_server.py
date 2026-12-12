import threading
import time
import unittest

import numpy as np
from fastapi.testclient import TestClient
from kokoro_server import (
    DEFAULT_VOICES,
    SILENCE,
    create_app,
    make_synthesizer,
    normalize_language,
    render_pcm,
    resolve_voice,
)


def post_speech(client, text="你好", **extra):
    payload = {"input": text, "response_format": "pcm", **extra}
    return client.post("/v1/audio/speech", json=payload)


def fake_mp3_encoder(pcm: bytes) -> bytes:
    return b"ID3-FAKE-MP3:" + pcm


class SpeechContractTest(unittest.TestCase):
    def test_speech_returns_24khz_signed_little_endian_pcm(self):
        calls = []

        def synthesize(text, lang_code, voice):
            calls.append((text, lang_code, voice))
            return [np.array([0.0, 0.5, -0.5], dtype=np.float32)]

        with TestClient(create_app(synthesize, to_simplified=lambda t: t)) as client:
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "voice": "zm_yunjian",
                    "input": "你好",
                    "response_format": "pcm",
                    "stream": True,
                    "language": "Chinese",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-sample-rate"], "24000")
        self.assertEqual(response.content, b"\x00\x00\x00\x40\x00\xc0")
        self.assertEqual(calls, [("你好", "z", "zm_yunjian")])

    def test_trilingual_routing_and_opencc_only_on_chinese(self):
        calls = []

        def synthesize(text, lang_code, voice):
            calls.append((text, lang_code, voice))
            return [np.array([0.25], dtype=np.float32)]

        with TestClient(create_app(synthesize)) as client:
            zh_res = post_speech(client, "蘇格拉底的產婆術", language="zh-TW")
            en_res = post_speech(client, "Why do you think so?", language="en")
            es_res = post_speech(client, "¿Por qué piensas eso?", language="es")

        self.assertEqual(zh_res.status_code, 200)
        self.assertEqual(en_res.status_code, 200)
        self.assertEqual(es_res.status_code, 200)
        self.assertEqual(
            calls,
            [
                ("苏格拉底的产婆术", "z", DEFAULT_VOICES["z"]),
                ("Why do you think so?", "a", DEFAULT_VOICES["a"]),
                ("¿Por qué piensas eso?", "e", DEFAULT_VOICES["e"]),
            ],
        )

    def test_openai_voice_preset_is_ignored_in_favor_of_language_default(self):
        calls = []

        def synthesize(text, lang_code, voice):
            calls.append((text, lang_code, voice))
            return [np.array([0.1], dtype=np.float32)]

        with TestClient(create_app(synthesize, to_simplified=lambda t: t)) as client:
            r1 = post_speech(client, "Hello world", language="en", voice="alloy")
            r2 = post_speech(client, "Hola mundo", language="es", voice="em_alex")

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(
            calls,
            [
                ("Hello world", "a", "af_heart"),
                ("Hola mundo", "e", "em_alex"),
            ],
        )

    def test_mp3_response_format_returns_audio_mpeg(self):
        calls = []

        def synthesize(text, lang_code, voice):
            calls.append((text, lang_code, voice))
            return [np.array([0.0, 0.5], dtype=np.float32)]

        with TestClient(
            create_app(synthesize, to_simplified=lambda t: t, mp3_encoder=fake_mp3_encoder)
        ) as client:
            response = post_speech(
                client,
                "Hello",
                response_format="mp3",
                language="en",
                voice="alloy",
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("audio/mpeg"))
        self.assertEqual(response.content, b"ID3-FAKE-MP3:\x00\x00\x00\x40")
        self.assertEqual(calls, [("Hello", "a", "af_heart")])

    def test_unspeakable_mp3_returns_encoded_silence_without_calling_model(self):
        def must_not_run(*_args):
            raise AssertionError("model should not be called")

        with TestClient(
            create_app(must_not_run, to_simplified=lambda t: t, mp3_encoder=fake_mp3_encoder)
        ) as client:
            response = post_speech(client, "…？！", response_format="mp3", language="zh-TW")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("audio/mpeg"))
        self.assertEqual(response.content, b"ID3-FAKE-MP3:" + SILENCE)

    def test_failed_synthesis_does_not_expose_internal_errors(self):
        def fail(*_args):
            raise RuntimeError("internal secret")

        with TestClient(create_app(fail, to_simplified=lambda t: t)) as client:
            response = post_speech(client)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("internal secret", response.text)

    def test_rejects_unsupported_format(self):
        with TestClient(create_app(lambda *_: [], to_simplified=lambda t: t)) as client:
            response = client.post(
                "/v1/audio/speech", json={"input": "你好", "response_format": "wav"}
            )
        self.assertEqual(response.status_code, 400)

    def test_rejects_unsupported_language(self):
        with TestClient(create_app(lambda *_: [], to_simplified=lambda t: t)) as client:
            response = post_speech(client, "Bonjour", language="fr")
        self.assertEqual(response.status_code, 400)

    def test_rejects_whitespace_only_input(self):
        with TestClient(create_app(lambda *_: [], to_simplified=lambda t: t)) as client:
            response = post_speech(client, "  \n")
        self.assertEqual(response.status_code, 400)

    def test_normalize_language_and_voice_helpers(self):
        self.assertEqual(normalize_language(None), "z")
        self.assertEqual(normalize_language("zh-TW"), "z")
        self.assertEqual(normalize_language("EN"), "a")
        self.assertEqual(normalize_language("es-ES"), "e")
        with self.assertRaises(ValueError):
            normalize_language("ja")
        self.assertEqual(resolve_voice("alloy", "a"), "af_heart")
        self.assertEqual(resolve_voice("bf_emma", "a"), "bf_emma")


class UnspeakableTextTest(unittest.TestCase):
    def test_punctuation_symbols_and_emoji_return_silence_without_calling_the_model(self):
        def must_not_run(*_args):
            raise AssertionError("model should not be called")

        with TestClient(create_app(must_not_run, to_simplified=lambda t: t)) as client:
            for text in ["…", "。", "——", "- ", "• ", "😀", "？！"]:
                with self.subTest(text=text):
                    response = post_speech(client, text)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.headers["x-sample-rate"], "24000")
                    self.assertEqual(response.content, SILENCE)

    def test_speakable_text_that_yields_no_audio_returns_silence(self):
        with TestClient(create_app(lambda *_: [], to_simplified=lambda t: t)) as client:
            response = post_speech(client, "你好")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, SILENCE)

    def test_silence_is_valid_pcm_of_whole_samples(self):
        self.assertGreater(len(SILENCE), 0)
        self.assertEqual(len(SILENCE) % 2, 0)
        self.assertEqual(set(SILENCE), {0})


class ConcurrencyTest(unittest.TestCase):
    def test_requests_are_synthesized_one_at_a_time(self):
        state = {"active": 0, "peak": 0}
        guard = threading.Lock()

        def synthesize(*_args):
            with guard:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.05)
            with guard:
                state["active"] -= 1
            return [np.array([0.1], dtype=np.float32)]

        codes = []
        with TestClient(create_app(synthesize, to_simplified=lambda t: t)) as client:

            def call():
                codes.append(post_speech(client).status_code)

            threads = [threading.Thread(target=call) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(codes, [200] * 4)
        self.assertEqual(state["peak"], 1)

    def test_health_stays_responsive_while_requests_are_queued(self):
        release = threading.Event()

        def synthesize(*_args):
            release.wait(5)
            return [np.array([0.1], dtype=np.float32)]

        with TestClient(create_app(synthesize, to_simplified=lambda t: t)) as client:
            threads = [threading.Thread(target=post_speech, args=(client,)) for _ in range(6)]
            for thread in threads:
                thread.start()
            time.sleep(0.2)
            started = time.monotonic()
            health = client.get("/health")
            elapsed = time.monotonic() - started
            release.set()
            for thread in threads:
                thread.join()
        self.assertEqual(health.status_code, 200)
        self.assertLess(elapsed, 1.0)


class CancellationTest(unittest.TestCase):
    def test_render_stops_between_chunks_once_cancelled(self):
        cancelled = threading.Event()
        produced = []

        def synthesize(*_args):
            for index in range(5):
                produced.append(index)
                if index == 1:
                    cancelled.set()
                yield np.array([0.1], dtype=np.float32)

        self.assertIsNone(render_pcm(synthesize, "你好", cancelled))
        self.assertEqual(produced, [0, 1])

    def test_render_cancelled_before_start_returns_none_for_single_chunk(self):
        cancelled = threading.Event()
        cancelled.set()
        self.assertIsNone(
            render_pcm(lambda *_: [np.array([0.1], dtype=np.float32)], "你好", cancelled)
        )


class SynthesizerTest(unittest.TestCase):
    class Chunk:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def numpy(self):
            return self.values

    def test_make_synthesizer_routes_by_lang_code_and_yields_numpy_chunks(self):
        calls = []

        def make_pipe(tag):
            def pipeline(text, voice):
                calls.append((tag, text, voice))
                yield "g", "p", self.Chunk([0.25])
                yield "g", "p", self.Chunk([-0.25])

            return pipeline

        pipelines = {"z": make_pipe("z"), "a": make_pipe("a"), "e": make_pipe("e")}
        chunks = list(make_synthesizer(pipelines)("Hello", "a", "af_heart"))
        self.assertEqual(calls, [("a", "Hello", "af_heart")])
        self.assertEqual([chunk.tolist() for chunk in chunks], [[0.25], [-0.25]])


if __name__ == "__main__":
    unittest.main()
