"""Unit tests for the generic Voice Live add-on (no real Gemini or HA calls)."""
import asyncio
import json
import pathlib
import struct
import tempfile
import time
import types
import unittest

import app


class FakeWS:
    def __init__(self, headers=None, path="/"):
        self.sent = []
        self.request = types.SimpleNamespace(headers=headers or {}, path=path)

    async def send(self, data):
        self.sent.append(data)

    def texts(self):
        return [json.loads(m) for m in self.sent if isinstance(m, str)]

    def raw_texts(self):
        return [m for m in self.sent if isinstance(m, str)]

    def binaries(self):
        return [m for m in self.sent if isinstance(m, bytes)]


class StubBrain:
    def __init__(self, events=(), single_turn=False, fail_start=False):
        self.q = asyncio.Queue()
        self.heard = []
        self.said = []
        self.turn_tools = []
        self.pending = 0
        self.single_turn = single_turn
        self.fail_start = fail_start
        self.sent_audio = []
        self.sent_text = []
        self.closed = False
        self.mic_audio = lambda: b""
        for ev in events:
            self.q.put_nowait(ev)

    async def start(self):
        if self.fail_start:
            raise RuntimeError("boom")

    async def send_audio(self, pcm):
        self.sent_audio.append(pcm)

    async def send_text(self, text):
        self.sent_text.append(text)

    async def events(self):
        while True:
            ev = await self.q.get()
            yield ev
            if ev[0] == "closed":
                return

    async def close(self):
        if not self.closed:
            self.closed = True
            await self.q.put(("closed",))


def make_pcm(amplitude=0, n_bytes=512):
    n = n_bytes // 2
    return struct.pack("<" + "h" * n, *([amplitude] * n))


class VoiceLiveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._orig_opts = dict(app.OPTS)
        self._orig_usage = app.usage
        self._orig_memory = app.memory
        self._orig_whisper = app.whisper
        self._tmp = tempfile.TemporaryDirectory()
        d = pathlib.Path(self._tmp.name)
        app.OPTS.clear()
        app.OPTS.update({
            "gemini_api_key": "test-key",
            "model": "gemini-live-1",
            "voice": "Aoede",
            "assistant_name": "Helper",
            "languages": "en, es",
            "custom_vocabulary": "Kitchen, Hallway",
            "custom_prompt": "Be concise.",
            "timezone": "UTC",
            "shopping_list_entity": "todo.shopping_list",
            "web_search": False,
            "proactive_audio": True,
            "smart_followup": True,
            "offline_fallback": True,
            "barge_in": False,
            "barge_in_min_rms": 0,
            "barge_in_cut_rms": 0,
            "follow_up_ms": 4500,
        })
        app.usage = app.Usage(d / "usage.json", 60)
        app.memory = app.Memory(d / "memory.json")
        app.whisper = None

    def tearDown(self):
        app.OPTS.clear()
        app.OPTS.update(self._orig_opts)
        app.usage = self._orig_usage
        app.memory = self._orig_memory
        app.whisper = self._orig_whisper
        self._tmp.cleanup()

    def test_gemini_config_options(self):
        cfg = app.gemini_config(snapshot="Kitchen light: on", now="Saturday 12:00", facts=["Likes tea"])
        self.assertIn("Helper", cfg["system_instruction"])
        self.assertIn("en, es", cfg["system_instruction"])
        self.assertIn("Be concise.", cfg["system_instruction"])
        self.assertIn("Likes tea", cfg["system_instruction"])
        self.assertIn("Kitchen light: on", cfg["system_instruction"])
        self.assertEqual(cfg["input_audio_transcription"], {"custom_vocabulary": ["Kitchen", "Hallway"]})
        self.assertEqual(cfg["proactivity"], {"proactive_audio": True})
        self.assertEqual(cfg["speech_config"]["voice_config"]["prebuilt_voice_config"]["voice_name"], "Aoede")
        self.assertFalse(any("google_search" in t for t in cfg["tools"]))

        app.OPTS["web_search"] = True
        app.OPTS["custom_vocabulary"] = ""
        app.OPTS["shopping_list_entity"] = ""
        cfg2 = app.gemini_config()
        self.assertTrue(any("google_search" in t for t in cfg2["tools"]))
        self.assertEqual(cfg2["input_audio_transcription"], {})
        tool_names = {d["name"] for d in cfg2["tools"][0]["function_declarations"]}
        self.assertNotIn("shopping_list", tool_names)

    def test_format_states(self):
        states = [
            {"entity_id": "light.kitchen", "state": "on", "attributes": {"friendly_name": "Kitchen light"}},
            {"entity_id": "script.hidden", "state": "off", "attributes": {"friendly_name": "Hidden"}},
            {"entity_id": "sensor.dead", "state": "unavailable", "attributes": {"friendly_name": "Dead"}},
            {"entity_id": "select.mode", "state": "Eco", "attributes": {"friendly_name": "Mode", "options": ["Eco", "Turbo"]}},
            {"entity_id": "weather.home", "state": "cloudy", "attributes": {"friendly_name": "Home", "temperature": 12, "temperature_unit": "°C"}},
            {"entity_id": "todo.shopping_list", "state": "1", "attributes": {"friendly_name": "Shopping list"}},
        ]
        exposed = [s["entity_id"] for s in states]
        out = app.format_states(exposed, states, shopping_items=["Milk"], weather_forecast="Today: rain 8..14")
        self.assertIn("Kitchen light: on", out)
        self.assertIn("Mode: Eco (options: Eco, Turbo)", out)
        self.assertIn("Home: cloudy, 12 °C | Today: rain 8..14", out)
        self.assertIn("Shopping list (1): Milk", out)
        self.assertNotIn("Hidden", out)
        self.assertNotIn("Dead", out)

    def test_memory_recent_and_usage(self):
        self.assertEqual(app.memory.remember("Prefers Celsius"), "remembered")
        self.assertEqual(app.memory.facts(), ["Prefers Celsius"])
        self.assertEqual(app.memory.forget("celsius"), "forgot 1")
        self.assertEqual(app.memory.facts(), [])

        rh = app.RecentHistory(max_items=2, ttl_s=60)
        rh.add("Hi", "Hello", speaker="Alex", clock="10:00", now=100.0)
        rh.add("Status?", "All good", clock="10:01", now=110.0)
        txt = rh.format(now=120.0)
        self.assertIn("[10:00] Alex: Hi | Helper: Hello", txt)
        self.assertIn("[10:01] User: Status? | Helper: All good", txt)
        self.assertEqual(rh.format(now=200.0), "")

        self.assertFalse(app.usage.over())
        app.usage.add(3600)
        self.assertTrue(app.usage.over())

    async def test_basic_turn_compact_json_and_raw_pcm(self):
        ws = FakeWS()
        brain = StubBrain()
        convo = app.Conversation(ws, brain)
        await convo.start()
        pcm = make_pcm(1200, 512)
        await convo.on_mic(pcm)
        self.assertEqual(brain.sent_audio, [pcm])
        for raw in ws.raw_texts():
            self.assertNotIn(" ", raw)
        msgs = ws.texts()
        self.assertEqual(msgs[0], {"type": "ack"})
        self.assertEqual(msgs[1], {"type": "phase", "value": "listening"})
        await brain.q.put(("audio", b"\x01\x02" * 200))
        await brain.q.put(("done",))
        await asyncio.sleep(0.05)
        self.assertIn({"type": "phase", "value": "replying"}, ws.texts())
        self.assertIn({"type": "phase", "value": "idle"}, ws.texts())
        await convo.close()

    async def test_smart_followup_one_shot(self):
        ws = FakeWS()
        brain = StubBrain()
        convo = app.Conversation(ws, brain)
        await convo.start()
        await convo.on_mic(make_pcm(1000, 512))
        brain.turn_tools.append("home_assistant")
        brain.said.append("Kitchen light on.")
        await brain.q.put(("audio", b"\x00\x00" * 100))
        await brain.q.put(("done",))
        await asyncio.sleep(0.05)
        self.assertIn({"type": "phase", "value": "idle", "followup": False}, ws.texts())
        await convo.close()

    async def test_proactive_silent_exit(self):
        ws = FakeWS()
        brain = StubBrain()
        convo = app.Conversation(ws, brain)
        await convo.start()
        brain.said.append("Hi.")
        convo.said_at_turn = 1
        await brain.q.put(("done",))
        await asyncio.sleep(0.05)
        self.assertEqual(ws.texts()[-1], {"type": "phase", "value": "idle"})
        self.assertTrue(convo.closed)

    async def test_barge_in_paced_and_interrupted(self):
        app.OPTS["barge_in"] = True
        ws = FakeWS()
        brain = StubBrain()
        convo = app.Conversation(ws, brain)
        await convo.start()
        await convo.on_mic(make_pcm(1000, 512))
        # Queue 0.5 s of 24 kHz PCM
        await brain.q.put(("audio", b"\x01\x00" * 12000))
        await asyncio.sleep(0.05)
        self.assertTrue(convo.replying)
        # Raw mic forwards during replying
        reply_pcm = make_pcm(50, 512)
        await convo.on_mic(reply_pcm)
        self.assertEqual(brain.sent_audio[-1], reply_pcm)
        # Gemini interrupt cuts reply and switches to listening
        await brain.q.put(("interrupted",))
        await asyncio.sleep(0.05)
        self.assertFalse(convo.replying)
        self.assertTrue(convo.turn_open)
        self.assertEqual(ws.texts()[-1], {"type": "phase", "value": "listening"})
        await convo.close()

    async def test_paired_turn_complete_after_interrupted(self):
        app.OPTS["barge_in"] = True
        gb = app.GeminiBrain()
        # Simulate sc.interrupted followed by paired sc.turn_complete
        msg1 = types.SimpleNamespace(
            tool_call=None,
            tool_call_cancellation=None,
            server_content=types.SimpleNamespace(
                model_turn=None,
                input_transcription=None,
                output_transcription=None,
                interrupted=True,
                turn_complete=False,
            ),
        )
        msg2 = types.SimpleNamespace(
            tool_call=None,
            tool_call_cancellation=None,
            server_content=types.SimpleNamespace(
                model_turn=None,
                input_transcription=None,
                output_transcription=None,
                interrupted=False,
                turn_complete=True,
            ),
        )
        done_sent = False

        class FakeSession:
            def __init__(self):
                self.calls = 0

            async def receive(self):
                self.calls += 1
                if self.calls == 1:
                    yield msg1
                    yield msg2
                else:
                    raise RuntimeError("eof")

        gb.session = FakeSession()
        task = asyncio.create_task(gb._recv())
        await asyncio.sleep(0.05)
        evs = []
        while not gb.q.empty():
            evs.append(gb.q.get_nowait())
        self.assertEqual([e[0] for e in evs], ["interrupted", "closed"])
        done_sent = any(e[0] == "done" for e in evs)
        self.assertFalse(done_sent)
        await task

    async def test_barge_in_min_rms_gate_and_preroll(self):
        app.OPTS["barge_in"] = True
        app.OPTS["barge_in_min_rms"] = 500
        ws = FakeWS()
        brain = StubBrain()
        convo = app.Conversation(ws, brain)
        await convo.start()
        convo.replying = True
        convo._reply_started_at = time.monotonic()
        # Quiet frame below gate is buffered, not sent
        await convo.on_mic(make_pcm(50, 512))
        self.assertEqual(len(brain.sent_audio), 0)
        # 8 loud frames = 128 ms (>= 120 ms hold) opens gate and flushes pre-roll
        for _ in range(8):
            await convo.on_mic(make_pcm(1500, 512))
        self.assertEqual(len(brain.sent_audio), 1)
        self.assertTrue(len(brain.sent_audio[0]) >= 512 * 9)
        await convo.close()

    def test_pcm_rms_512_bytes(self):
        self.assertAlmostEqual(app._pcm_rms(make_pcm(1000, 512)), 1000.0, places=1)
        self.assertEqual(app._pcm_rms(b""), 0.0)

    def test_authorized(self):
        app.OPTS["device_token"] = "secret123"
        self.assertFalse(app.authorized(FakeWS()))
        self.assertTrue(app.authorized(FakeWS(headers={"Authorization": "Bearer secret123"})))
        self.assertTrue(app.authorized(FakeWS(path="/?token=secret123")))
        app.OPTS["device_token"] = ""
        self.assertTrue(app.authorized(FakeWS()))

    async def test_offline_fallback_on_start_failure(self):
        ws = FakeWS()
        app.whisper = object()  # enable fallback check
        brain = StubBrain(fail_start=True)
        convo = app.Conversation(ws, brain)
        convo.start_bg()
        await asyncio.sleep(0.05)
        self.assertIsInstance(convo.brain, app.OfflineBrain)
        await convo.close()


if __name__ == "__main__":
    unittest.main()
