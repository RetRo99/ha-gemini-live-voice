"""Gemini Live Voice: Home Assistant Voice PE (voicepe-realtime protocol) <-> Gemini Live.

Mic audio in is raw PCM16 mono 16 kHz. Speaker audio out is raw PCM16 mono 24 kHz.
Both match Gemini Live directly with no resampling.
"""
import asyncio
import datetime
import io
import json
import logging
import os
import pathlib
import re
import time
import wave
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import aiohttp
from websockets.asyncio.server import serve

import speaker_id

log = logging.getLogger("gemini_live_voice")


def _load_opts() -> dict:
    p = pathlib.Path(os.environ.get("OPTIONS", "/data/options.json"))
    if p.exists():
        return json.loads(p.read_text())
    return {}


OPTS = _load_opts()
DATA = pathlib.Path(os.environ.get("DATA_DIR", "/data"))
REC_DIR = pathlib.Path(os.environ.get("REC_DIR", "/share/gemini_live_voice/recordings"))
VOICES_DIR = pathlib.Path(os.environ.get("VOICES_DIR", "/share/gemini_live_voice/voices"))
VOICE_MODEL = os.environ.get("VOICE_MODEL", "/app/voice_model.onnx")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
RESCUE_QUIET_S = 3.2  # Gemini transcribes within ~1-2 s (longer with Search); still nothing after this -> local Whisper
HA_API = os.environ.get("HA_API", "http://supervisor/core/api")
MAX_CONVO_S = 300       # hard cap per conversation
REPLY_TIMEOUT_S = 15    # no reply this long after the user's last words -> give up
PRE_BUF_MAX = 160000    # 5 s of 16 kHz mono PCM16 buffered while Gemini connects
PLAY_CHUNK_BYTES = 4800 # 100 ms of 24 kHz mono PCM16
PLAY_LEAD_S = 0.35      # keep ~350 ms buffered on Voice PE so barge-in cuts instantly
BARGE_PREROLL_BYTES = 8000  # 250 ms of 16 kHz mono PCM16 pre-roll when barge_in_min_rms > 0
BARGE_HOLD_MS = 120.0   # sustained loud audio needed to open the RMS barge-in gate
BARGE_WARMUP_S = 0.35   # wait after replying starts before local RMS cut-off

ONE_SHOT_TOOLS = {
    "home_assistant", "set_mode", "shopping_list", "remember", "forget",
}

# Optional set of tool names declared with behavior="NON_BLOCKING"
NON_BLOCKING_TOOLS: set[str] = set()


def _follow_up_ms() -> int:
    return int(OPTS.get("follow_up_ms", 4500))


def allowed_languages() -> tuple[str, ...]:
    raw = str(OPTS.get("languages") or "en")
    langs = tuple(dict.fromkeys(code.strip().lower() for code in raw.split(",") if code.strip()))
    return langs or ("en",)


def custom_vocab() -> list[str]:
    raw = str(OPTS.get("custom_vocabulary") or "")
    return [w.strip() for w in raw.split(",") if w.strip()]


def shopping_entity() -> str:
    return str(OPTS.get("shopping_list_entity") if "shopping_list_entity" in OPTS else "todo.shopping_list").strip()


def _tz() -> ZoneInfo | None:
    tz_name = str(OPTS.get("timezone") or "UTC").strip()
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return None


def build_prompt() -> str:
    name = str(OPTS.get("assistant_name") or "Nabu").strip()
    tz_name = str(OPTS.get("timezone") or "UTC").strip()
    model = str(OPTS.get("model") or "gemini-live-1").strip()
    langs = allowed_languages()
    if len(langs) == 1:
        lang_rule = f"Answer in {langs[0]} unless the user explicitly asks for another language."
    else:
        joined = ", ".join(langs)
        lang_rule = (
            f"The household speaks only these languages: {joined}. "
            f"Answer in whichever of them the person speaks, never in any other language: "
            f"if you seem to hear a different language, it was probably misheard, so answer in {langs[0]}."
        )
    parts = [
        f"You are {name}, a home voice assistant ({tz_name} time), running on Gemini Live Voice with Gemini Live ({model}).",
        f"{lang_rule} Keep normal answers short and spoken (one to three sentences, no lists, no markdown), "
        f"unless explicitly asked for a longer story or detailed explanation.",
        "",
        "Home control: use the home_assistant tool with ONE short English command per call, for example "
        "\"turn on the kitchen light\" or \"what is the living room temperature\". Put every detail the person "
        "asked for into the command: the room, the number, the device. After the tool answers, confirm in a few "
        "words with only what was done. Never mention the command, the tool or Home Assistant. If it fails or "
        "leaves out a detail, say so plainly; do not pretend it worked.",
        "Never claim you checked something when the tool failed or did not answer it. "
        "Only state what the house list below or a tool result actually says.",
        "Modes and selectors in the house list (select/input_select entities with options) are changed with "
        "set_mode, not the home_assistant tool.",
        "Before opening or unlocking anything, or changing heating, ask \"are you sure?\" and act only after a clear yes.",
    ]
    if shopping_entity():
        parts += [
            "",
            "Shopping list: use shopping_list (never the home_assistant tool) with action \"list\", \"add\" or "
            "\"remove\" and item when adding or removing.",
        ]
    parts += [
        "",
        "Games: when asked to play, run the game yourself and keep score (guess the number, trivia, twenty questions, "
        "or riddles). Never give away the answer unless they give up. \"Stop game\" ends it.",
        "",
        "Who is speaking: a note like [speaker: Alex] may arrive while someone talks. It is a voice-match guess: "
        "use the name naturally, never read the note out or answer it. [speaker: unknown] means the voice is not "
        "recognised: do not guess a name. A voice match never replaces the \"are you sure?\" questions above.",
        "Learning a voice: when someone asks you to learn or remember their voice, ask their first name if you do "
        "not know it, ask them to talk about anything for about fifteen seconds with nobody else speaking, then call "
        "learn_voice with the name.",
        "",
        "Ending: when someone says stop, enough, that's all, thanks, bye, okay sure, or the talk is clearly not "
        "meant for you (people talking to each other, TV), call end_conversation and say nothing. Never ask "
        "\"anything else?\", never say \"I am listening\", \"I am here to help\", or \"let me know if you need help\".",
        "",
        "Memory: you can see the last few conversations from the past fifteen minutes below for follow-up context. "
        "When asked to remember something permanently for later (a preference, a name, a fact), call remember with "
        "one short sentence; when asked to forget, call forget. Only then say it is remembered.",
    ]
    extra = str(OPTS.get("custom_prompt") or "").strip()
    if extra:
        parts += ["", extra]
    return "\n".join(parts)


def build_tools() -> list[dict]:
    decls = [
        {
            "name": "home_assistant",
            "description": "Control or ask about the house through Home Assistant. One short English command.",
            "parameters": {"type": "OBJECT", "properties": {"command": {"type": "STRING"}}, "required": ["command"]},
        },
        {
            "name": "set_mode",
            "description": "Set a mode/selector from the house list (select or input_select).",
            "parameters": {
                "type": "OBJECT",
                "properties": {"name": {"type": "STRING"}, "option": {"type": "STRING"}},
                "required": ["name", "option"],
            },
        },
    ]
    if shopping_entity():
        decls.append({
            "name": "shopping_list",
            "description": "Read, add to, or remove items from the household shopping list.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "action": {"type": "STRING", "enum": ["list", "add", "remove"]},
                    "item": {"type": "STRING"},
                },
                "required": ["action"],
            },
        })
    decls += [
        {
            "name": "end_conversation",
            "description": "Stop listening and end this conversation now. Say nothing with it.",
            "parameters": {"type": "OBJECT", "properties": {}},
        },
        {
            "name": "learn_voice",
            "description": "Learn the voice of the person talking in this conversation, under their first name.",
            "parameters": {"type": "OBJECT", "properties": {"name": {"type": "STRING"}}, "required": ["name"]},
        },
        {
            "name": "remember",
            "description": "Save one short fact or preference for all future conversations.",
            "parameters": {"type": "OBJECT", "properties": {"fact": {"type": "STRING"}}, "required": ["fact"]},
        },
        {
            "name": "forget",
            "description": "Delete remembered facts that contain this text.",
            "parameters": {"type": "OBJECT", "properties": {"text": {"type": "STRING"}}, "required": ["text"]},
        },
    ]
    return [{"function_declarations": decls}]


def gemini_config(snapshot: str = "", now: str = "", facts: list[str] = (), recent_chat: str = ""):
    extra = ""
    if now:
        extra += f"\n\nNow (local time at home): {now}"
    if facts:
        extra += "\n\nRemembered from earlier conversations:\n" + "\n".join(f"- {f}" for f in facts)
    if recent_chat:
        extra += (
            "\n\nRecent conversations (last 15 minutes, for follow-up context only; "
            "use the live house list below for current states):\n" + recent_chat
        )
    if snapshot:
        extra += (
            "\n\nHouse right now (answer questions about these directly, without the tool; "
            "use the tool for anything else and for every change):\n" + snapshot
        )
    vocab = custom_vocab()
    in_tx = {"custom_vocabulary": vocab} if vocab else {}
    cfg = {
        "response_modalities": ["AUDIO"],
        "system_instruction": build_prompt() + extra,
        # Free tier allows 0 Search grounding requests on Gemini 3+: session fails with "quota exceeded"
        "tools": build_tools() + ([{"google_search": {}}] if OPTS.get("web_search") else []),
        "input_audio_transcription": in_tx,
        "output_audio_transcription": {},
        "realtime_input_config": {
            "automatic_activity_detection": {
                "silence_duration_ms": int(OPTS.get("silence_ms", 500)),
                "start_of_speech_sensitivity": "START_SENSITIVITY_HIGH",
                "end_of_speech_sensitivity": "END_SENSITIVITY_HIGH",
            }
        },
        "thinking_config": {"thinking_level": OPTS.get("thinking") or "MINIMAL"},
    }
    if OPTS.get("proactive_audio", True):
        cfg["proactivity"] = {"proactive_audio": True}
    speech = {}
    if OPTS.get("language"):
        speech["language_code"] = OPTS["language"]
    if OPTS.get("voice"):
        speech["voice_config"] = {"prebuilt_voice_config": {"voice_name": OPTS["voice"]}}
    if speech:
        cfg["speech_config"] = speech
    return cfg


def supervisor_token() -> str:
    # s6-overlay does not pass the container env to CMD; it keeps a copy here
    f = pathlib.Path("/run/s6/container_environment/SUPERVISOR_TOKEN")
    return os.environ.get("SUPERVISOR_TOKEN") or (f.read_text().strip() if f.exists() else "")


def _fmt_local_iso(ts: str, with_remaining: bool = False) -> str:
    try:
        dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        tz = _tz()
        if tz:
            dt = dt.astimezone(tz)
        out = dt.strftime("%H:%M")
        if with_remaining:
            now = datetime.datetime.now(tz) if tz else datetime.datetime.now(dt.tzinfo)
            secs = int((dt - now).total_seconds())
            if secs > 0:
                mins, rem_s = divmod(secs, 60)
                out += f" ({mins}m{rem_s:02d}s left)" if mins else f" ({rem_s}s left)"
        return out
    except Exception:
        return ts


def format_states(exposed: list[str], states: list[dict],
                  shopping_items: list[str] | None = None, weather_forecast: str = "") -> str:
    """One line per exposed entity. Scripts, idle timers, and unavailable ones are skipped."""
    by_id = {x["entity_id"]: x for x in states}
    shop_id = shopping_entity()
    lines = []
    for e in sorted(exposed):
        x = by_id.get(e)
        if not x or e.startswith("script.") or x["state"] in ("unavailable", "unknown"):
            continue
        a = x.get("attributes", {})
        name = a.get("friendly_name", e)
        if e.startswith("timer."):
            if x["state"] == "idle":
                continue
            line = f"{name}: {x['state']}"
            if a.get("finishes_at"):
                line += f", finishes {_fmt_local_iso(a['finishes_at'], with_remaining=True)}"
            lines.append(line)
            continue
        if shop_id and e == shop_id and shopping_items is not None:
            if shopping_items:
                lines.append(f"Shopping list ({len(shopping_items)}): {', '.join(shopping_items)}")
            else:
                lines.append("Shopping list: empty")
            continue
        if e.startswith("weather."):
            parts = [f"{name}: {x['state']}"]
            if a.get("temperature") is not None:
                parts.append(f"{a['temperature']} {a.get('temperature_unit', '°C')}")
            if a.get("humidity") is not None:
                parts.append(f"{a['humidity']}% humidity")
            if a.get("wind_speed") is not None:
                parts.append(f"wind {a['wind_speed']} {a.get('wind_speed_unit', 'km/h')}")
            line = ", ".join(parts)
            if weather_forecast:
                line += f" | {weather_forecast}"
            lines.append(line)
            continue
        line = f"{name}: {x['state']}"
        if a.get("unit_of_measurement"):
            line += f' {a["unit_of_measurement"]}'
        if e.startswith("climate."):
            line += f', now {a.get("current_temperature")}, set to {a.get("temperature")}'
        if e.split(".")[0] in ("input_select", "select") and a.get("options"):
            line += f' (options: {", ".join(a["options"])})'
        lines.append(line)
    return "\n".join(lines[:200])


class SnapshotCache:
    """In-memory HA state cache kept fresh by the persistent HA WebSocket listener."""

    def __init__(self):
        self.exposed: set[str] = set()
        self.states: dict[str, dict] = {}
        self.shopping_items: list[str] | None = None
        self.weather_forecast: str = ""
        self.ready: bool = False


cache = SnapshotCache()


async def _fetch_exposed_and_states() -> tuple[set[str], list[dict]]:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as s:
        async with s.ws_connect(HA_API.replace("http", "ws", 1).removesuffix("/api") + "/websocket") as ws:
            await ws.receive_json()
            await ws.send_json({"type": "auth", "access_token": supervisor_token()})
            await ws.receive_json()
            await ws.send_json({"id": 1, "type": "homeassistant/expose_entity/list"})
            ex = (await ws.receive_json())["result"]["exposed_entities"]
        async with s.get(f"{HA_API}/states", headers={"Authorization": f"Bearer {supervisor_token()}"}) as r:
            states = await r.json()
    keep = {e for e, v in ex.items() if v.get("conversation")}
    return keep, states


async def exposed_states() -> list[dict]:
    """States of the entities exposed to Assist (0 ms from cache when ready)."""
    if cache.ready and cache.exposed:
        return [cache.states[e] for e in cache.exposed if e in cache.states]
    keep, states = await _fetch_exposed_and_states()
    return [x for x in states if x["entity_id"] in keep]


async def house_snapshot() -> str:
    """Empty on any failure: the tool still works."""
    try:
        if cache.ready and cache.exposed:
            return format_states(list(cache.exposed), list(cache.states.values()),
                                 cache.shopping_items, cache.weather_forecast)
        states = await exposed_states()
        return format_states([x["entity_id"] for x in states], states)
    except Exception as e:
        log.warning("house snapshot failed: %r", e)
        return ""


def local_time() -> str:
    """Local clock via zoneinfo (0 ms, no HA HTTP round-trip)."""
    try:
        tz = _tz()
        if tz:
            now = datetime.datetime.now(tz)
            return f"{now.strftime('%A %d %B %Y, %H:%M')}, {tz.key}"
    except Exception as e:
        log.warning("local time failed: %r", e)
    return datetime.datetime.now().strftime("%A %d %B %Y, %H:%M")


async def _fetch_shopping_items(s: aiohttp.ClientSession | None = None) -> list[dict]:
    eid = shopping_entity()
    if not eid:
        return []

    async def _do(sess: aiohttp.ClientSession) -> list[dict]:
        r = await sess.post(
            f"{HA_API}/services/todo/get_items?return_response",
            headers={"Authorization": f"Bearer {supervisor_token()}"},
            json={"entity_id": eid, "status": "needs_action"},
            timeout=aiohttp.ClientTimeout(total=10),
        )
        if r.status != 200:
            raise RuntimeError(f"shopping list HTTP {r.status}: {(await r.text())[:120]}")
        data = await r.json()
        return (((data.get("service_response") or {}).get(eid) or {}).get("items") or [])

    if s is not None:
        return await _do(s)
    async with aiohttp.ClientSession() as sess:
        return await _do(sess)


async def refresh_shopping(s: aiohttp.ClientSession | None = None):
    if not shopping_entity():
        cache.shopping_items = None
        return
    try:
        items = await _fetch_shopping_items(s)
        cache.shopping_items = [i["summary"] for i in items if i.get("summary")]
    except Exception as e:
        log.warning("shopping cache refresh failed: %r", e)


def _weather_entity_id() -> str:
    configured = str(OPTS.get("weather_entity") or "").strip()
    if configured:
        return configured
    for eid in sorted(cache.exposed):
        if eid.startswith("weather."):
            return eid
    return ""


async def refresh_weather(s: aiohttp.ClientSession):
    eid = _weather_entity_id()
    if not eid:
        cache.weather_forecast = ""
        return
    try:
        r = await s.post(
            f"{HA_API}/services/weather/get_forecasts?return_response",
            headers={"Authorization": f"Bearer {supervisor_token()}"},
            json={"entity_id": eid, "type": "daily"},
            timeout=aiohttp.ClientTimeout(total=10),
        )
        if r.status != 200:
            return
        data = await r.json()
        fc = (((data.get("service_response") or {}).get(eid) or {}).get("forecast") or [])
        parts = []
        for label, d in zip(("Today", "Tomorrow"), fc[:2]):
            cond = d.get("condition", "")
            hi, lo = d.get("temperature"), d.get("templow")
            p = f"{label}: {cond}"
            if lo is not None and hi is not None:
                p += f" {lo}..{hi}"
            elif hi is not None:
                p += f" {hi}"
            precip = d.get("precipitation")
            if precip:
                p += f", {precip} mm rain"
            parts.append(p)
        cache.weather_forecast = "; ".join(parts)
    except Exception as e:
        log.warning("weather cache refresh failed: %r", e)


class Memory:
    """Facts saved in /data (survives restarts and updates)."""
    MAX = 50

    def __init__(self, path: pathlib.Path):
        self.path = path

    def facts(self) -> list[str]:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            return []

    def remember(self, fact: str) -> str:
        fact = fact.strip()
        if not fact:
            return "nothing to remember"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps((self.facts() + [fact])[-self.MAX:], ensure_ascii=False))
        return "remembered"

    def forget(self, text: str) -> str:
        facts = self.facts()
        keep = [f for f in facts if text.strip().lower() not in f.lower()] if text.strip() else facts
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(keep, ensure_ascii=False))
        return f"forgot {len(facts) - len(keep)}"


class RecentHistory:
    """Short-term rolling transcript of recent wake conversations for cross-wake follow-up context."""
    MAX_ITEMS = 5
    TTL_S = 900

    def __init__(self, max_items: int = MAX_ITEMS, ttl_s: float = TTL_S):
        self.max_items = max_items
        self.ttl_s = ttl_s
        self.items: list[tuple[float, str, str, str, str]] = []

    def _prune(self, now: float):
        cutoff = now - self.ttl_s
        self.items = [it for it in self.items if it[0] >= cutoff][-self.max_items:]

    def add(self, heard: str, said: str, speaker: str = "", clock: str = "", now: float | None = None):
        h = " ".join((heard or "").split())[:240]
        s = " ".join((said or "").split())[:240]
        if not h and not s:
            return
        t = time.monotonic() if now is None else now
        if not clock:
            tz = _tz()
            dt = datetime.datetime.now(tz) if tz else datetime.datetime.now()
            clock = dt.strftime("%H:%M")
        self.items.append((t, clock, (speaker or "").strip(), h, s))
        self._prune(t)

    def format(self, now: float | None = None) -> str:
        t = time.monotonic() if now is None else now
        self._prune(t)
        name = str(OPTS.get("assistant_name") or "Nabu").strip()
        lines = []
        for _, clock, speaker, h, s in self.items:
            who = speaker or "User"
            parts = []
            if h:
                parts.append(f"{who}: {h}")
            if s:
                parts.append(f"{name}: {s}")
            lines.append(f"- [{clock}] " + " | ".join(parts))
        return "\n".join(lines)


async def shopping_list(action: str, item: str = "") -> str:
    """Direct CRUD on the configured todo.* shopping list entity."""
    eid = shopping_entity()
    if not eid:
        return "failed: shopping list is disabled"
    action = (action or "").strip().lower()
    item = (item or "").strip()
    if action == "list":
        items = await _fetch_shopping_items()
        names = [i["summary"] for i in items if i.get("summary")]
        cache.shopping_items = names
        return f"Shopping list ({len(names)}): {', '.join(names)}" if names else "Shopping list is empty."
    if action == "add":
        if not item:
            return "failed: missing item name"
        async with aiohttp.ClientSession() as s:
            r = await s.post(
                f"{HA_API}/services/todo/add_item",
                headers={"Authorization": f"Bearer {supervisor_token()}"},
                json={"entity_id": eid, "item": item},
                timeout=aiohttp.ClientTimeout(total=10),
            )
            if r.status != 200:
                return f"failed: {(await r.text())[:200]}"
            await refresh_shopping(s)
        return f"added {item}"
    if action == "remove":
        if not item:
            return "failed: missing item name"
        items = await _fetch_shopping_items()
        low = item.lower()
        exact = [i for i in items if i.get("summary", "").strip().lower() == low]
        matches = exact or [i for i in items if low in i.get("summary", "").lower()]
        if not matches:
            return f"'{item}' not found on shopping list"
        if len(matches) > 1:
            return f"multiple matches: {', '.join(m['summary'] for m in matches)}"
        target = matches[0]
        async with aiohttp.ClientSession() as s:
            r = await s.post(
                f"{HA_API}/services/todo/remove_item",
                headers={"Authorization": f"Bearer {supervisor_token()}"},
                json={"entity_id": eid, "item": target.get("uid") or target["summary"]},
                timeout=aiohttp.ClientTimeout(total=10),
            )
            if r.status != 200:
                return f"failed: {(await r.text())[:200]}"
            await refresh_shopping(s)
        return f"removed {target['summary']}"
    return f"failed: unknown shopping_list action '{action}'"


async def ha_listener():
    """Persistent HA WebSocket keeping the exposed entity snapshot cache fresh."""
    url = HA_API.replace("http", "ws", 1).removesuffix("/api") + "/websocket"
    while True:
        refresh_task = None
        try:
            async with aiohttp.ClientSession() as s, s.ws_connect(url, heartbeat=30) as ws:
                await ws.receive_json()
                await ws.send_json({"type": "auth", "access_token": supervisor_token()})
                await ws.receive_json()
                await ws.send_json({"id": 1, "type": "subscribe_events", "event_type": "state_changed"})
                next_id = 10
                pending: dict[int, asyncio.Future] = {}

                async def ws_call(payload: dict):
                    nonlocal next_id
                    mid = next_id
                    next_id += 1
                    fut = asyncio.get_running_loop().create_future()
                    pending[mid] = fut
                    await ws.send_json({"id": mid, **payload})
                    return await asyncio.wait_for(fut, 10)

                async def refresher():
                    last_weather = 0.0
                    while True:
                        try:
                            ex_res = await ws_call({"type": "homeassistant/expose_entity/list"})
                            ex = (ex_res or {}).get("exposed_entities") or {}
                            keep = {e for e, v in ex.items() if v.get("conversation")}
                            async with s.get(
                                f"{HA_API}/states",
                                headers={"Authorization": f"Bearer {supervisor_token()}"},
                                timeout=aiohttp.ClientTimeout(total=10),
                            ) as r:
                                states = await r.json()
                            cache.exposed = keep
                            cache.states = {x["entity_id"]: x for x in states}
                            await refresh_shopping(s)
                            now = time.monotonic()
                            if now - last_weather > 1800 or not cache.weather_forecast:
                                await refresh_weather(s)
                                last_weather = now
                            if not cache.ready:
                                log.info("snapshot cache ready (%d exposed, %d states)", len(cache.exposed), len(cache.states))
                            cache.ready = True
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:
                            log.warning("snapshot refresh failed: %r", e)
                        await asyncio.sleep(60)

                refresh_task = asyncio.create_task(refresher())
                log.info("HA listener connected")
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        continue
                    data = m.json()
                    mid = data.get("id")
                    if mid in pending and data.get("type") == "result":
                        fut = pending.pop(mid)
                        if not fut.done():
                            fut.set_result(data.get("result") if data.get("success") else None)
                        continue
                    ev = data.get("event") or {}
                    if ev.get("event_type") == "state_changed":
                        ed = ev.get("data") or {}
                        eid = ed.get("entity_id")
                        ns = ed.get("new_state")
                        if eid:
                            if ns is None:
                                cache.states.pop(eid, None)
                            else:
                                cache.states[eid] = ns
                            if shopping_entity() and eid == shopping_entity():
                                asyncio.create_task(refresh_shopping(s))
        except Exception as e:
            log.warning("HA listener: %r, retrying", e)
        finally:
            if refresh_task:
                refresh_task.cancel()
        await asyncio.sleep(10)


async def set_mode(name: str, option: str) -> str:
    """Only exposed input_select/select entities, only one of their own options."""
    name, option = name.strip().lower(), option.strip().lower()
    hits = [
        x for x in await exposed_states()
        if x["entity_id"].split(".")[0] in ("input_select", "select")
        and name and name in str(x["attributes"].get("friendly_name", x["entity_id"])).lower()
    ]
    if len(hits) != 1:
        return f"no single exposed mode matches '{name}'"
    x = hits[0]
    opt = next((o for o in x["attributes"].get("options", []) if o.lower() == option), None)
    if not opt:
        return f"'{option}' is not an option; options: {', '.join(x['attributes'].get('options', []))}"
    domain = x["entity_id"].split(".")[0]
    async with aiohttp.ClientSession() as s:
        r = await s.post(
            f"{HA_API}/services/{domain}/select_option",
            headers={"Authorization": f"Bearer {supervisor_token()}"},
            json={"entity_id": x["entity_id"], "option": opt},
            timeout=aiohttp.ClientTimeout(total=10),
        )
        return f"set to {opt}" if r.status == 200 else f"failed: {(await r.text())[:200]}"


async def run_tool(name: str, args: dict) -> str:
    if name == "set_mode":
        return await set_mode(args.get("name", ""), args.get("option", ""))
    if name == "shopping_list":
        return await shopping_list(args.get("action", ""), args.get("item", ""))
    if name == "home_assistant":
        command = args.get("command", "")
        # Echo what was sent so the model does not overclaim actions it omitted
        return f"command sent: {command!r}; Home Assistant answered: {await ha_command(command)}"
    if name == "remember":
        return memory.remember(args.get("fact", ""))
    if name == "forget":
        return memory.forget(args.get("text", ""))
    return "unknown tool"


async def ha_command(command: str) -> str:
    """Runs a command through HA's local conversation agent: only exposed entities, HA's own intents."""
    async with aiohttp.ClientSession() as s:
        r = await s.post(
            f"{HA_API}/conversation/process",
            headers={"Authorization": f"Bearer {supervisor_token()}"},
            json={"text": command, "language": "en", "agent_id": "conversation.home_assistant"},
            timeout=aiohttp.ClientTimeout(total=10),
        )
        r.raise_for_status()
        return (await r.json())["response"]["speech"]["plain"]["speech"]


def decode_audio_to_pcm24k(data: bytes) -> bytes:
    """Decode MP3/WAV/OGG bytes to 24 kHz mono signed 16-bit PCM using PyAV."""
    import av
    container = av.open(io.BytesIO(data))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
    chunks = []
    for frame in container.decode(audio=0):
        for out in resampler.resample(frame):
            chunks.append(out.to_ndarray().tobytes())
    for out in resampler.resample(None):
        chunks.append(out.to_ndarray().tobytes())
    pcm = b"".join(chunks)
    return pcm[: len(pcm) // 2 * 2]


async def ha_local_tts(text: str) -> bytes:
    """Synthesize speech locally via the configured HA TTS platform and return 24 kHz mono PCM16."""
    base = HA_API.removesuffix("/api")
    tts_platform = str(OPTS.get("tts_entity") or "tts.piper").strip()
    h = {"Authorization": f"Bearer {supervisor_token()}"}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as s:
        async with s.post(
            f"{HA_API}/tts_get_url",
            headers=h,
            json={"platform": tts_platform, "message": text},
        ) as r:
            r.raise_for_status()
            path = (await r.json())["path"]
        async with s.get(f"{base}{path}", headers=h) as r:
            r.raise_for_status()
            raw = await r.read()
    return await asyncio.to_thread(decode_audio_to_pcm24k, raw)


class OfflineBrain:
    """Offline fallback: local Whisper -> HA local agent -> local TTS."""
    single_turn = True
    QUIET_S = 1.2
    MAX_S = 10.0

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()
        self.heard: list[str] = []
        self.said: list[str] = []
        self.turn_tools: list[str] = []
        self.buf = bytearray()
        self.first_speech: float | None = None
        self.last_loud: float | None = None
        self.processing = False
        self.closed = False
        self.mic_audio = lambda: b""

    async def start(self):
        pass

    async def send_audio(self, pcm: bytes):
        if self.processing or self.closed:
            return
        self.buf += pcm
        now = time.monotonic()
        if _pcm_rms(pcm) > speaker_id.SPEECH_RMS:
            if self.first_speech is None:
                self.first_speech = now
            self.last_loud = now
        if self.first_speech is None:
            return
        done_quiet = self.last_loud is not None and (now - self.last_loud) >= self.QUIET_S
        done_max = (now - self.first_speech) >= self.MAX_S
        if (done_quiet or done_max) and speaker_id.speech_seconds(bytes(self.buf)) >= 0.3:
            self.processing = True
            asyncio.create_task(self._process(bytes(self.buf)))

    async def send_text(self, text: str):
        pass

    async def _process(self, pcm: bytes):
        try:
            await self.q.put(("thinking",))
            text = await asyncio.to_thread(transcribe, pcm)
            log.info("offline whisper heard: %r", text)
            if not text:
                await self.q.put(("done",))
                await self.q.put(("closed",))
                return
            self.heard.append(text)
            reply = await ha_command(text)
            self.said.append(reply)
            audio = await ha_local_tts(reply)
            for i in range(0, len(audio), PLAY_CHUNK_BYTES):
                if self.closed:
                    return
                await self.q.put(("audio", audio[i:i + PLAY_CHUNK_BYTES]))
            await self.q.put(("done",))
            await self.q.put(("closed",))
        except Exception as e:
            log.warning("offline brain failed: %r", e)
            await self.q.put(("closed",))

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


class Usage:
    """Daily cap on Gemini session time, kept across restarts."""

    def __init__(self, path: pathlib.Path, cap_min: int):
        self.path, self.cap_s = path, cap_min * 60

    def _load(self):
        today = datetime.date.today().isoformat()
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            d = {}
        return d if d.get("date") == today else {"date": today, "seconds": 0}

    def over(self) -> bool:
        return self._load()["seconds"] >= self.cap_s

    def add(self, seconds: float):
        d = self._load()
        d["seconds"] += seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(d))


def _pcm_rms(pcm: bytes) -> float:
    """RMS of mono PCM16 LE of any length (Voice PE sends 512-byte / 16 ms frames)."""
    n = len(pcm) // 2 * 2
    if n == 0:
        return 0.0
    import numpy as np
    x = np.frombuffer(pcm[:n], dtype="<i2").astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))


class GeminiBrain:
    """One Gemini Live session per conversation."""

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()
        self.heard: list[str] = []
        self.said: list[str] = []
        self.turn_tools: list[str] = []
        self.pending = 0
        self.in_model_turn = False
        self.skip_next_turn_complete = 0
        self._after_interrupted = False
        self.mic_audio = lambda: b""

    async def start(self):
        from google import genai
        self.types = genai.types
        client = genai.Client(api_key=OPTS["gemini_api_key"], http_options={"api_version": "v1beta"})
        self._cm = client.aio.live.connect(
            model=OPTS.get("model") or "gemini-live-1",
            config=gemini_config(await house_snapshot(), local_time(), memory.facts(), recent.format()),
        )
        self.session = await self._cm.__aenter__()
        self._task = asyncio.create_task(self._recv())

    async def send_audio(self, pcm: bytes):
        await self.session.send_realtime_input(audio=self.types.Blob(data=pcm, mime_type="audio/pcm;rate=16000"))

    async def send_text(self, text: str):
        await self.session.send_realtime_input(text=text)

    async def events(self):
        while True:
            ev = await self.q.get()
            yield ev
            if ev[0] == "closed":
                return

    async def _recv(self):
        try:
            while True:  # receive() ends after each turn_complete
                async for r in self.session.receive():
                    if getattr(r, "tool_call_cancellation", None):
                        log.info("gemini cancelled tool calls: %s",
                                 getattr(r.tool_call_cancellation, "ids", r.tool_call_cancellation))
                    if r.tool_call:
                        self.pending += 1
                        for fc in r.tool_call.function_calls:
                            self.turn_tools.append(fc.name)
                        await self.q.put(("thinking",))
                        asyncio.create_task(self._tools(r.tool_call.function_calls))
                    sc = r.server_content
                    if not sc:
                        continue
                    if sc.model_turn:
                        for p in sc.model_turn.parts or []:
                            if p.inline_data and p.inline_data.data:
                                self.in_model_turn = True
                                self._after_interrupted = False
                                await self.q.put(("audio", p.inline_data.data))
                    if sc.input_transcription and sc.input_transcription.text:
                        self.heard.append(sc.input_transcription.text)
                        await self.q.put(("user_speech",))
                    if sc.output_transcription and sc.output_transcription.text:
                        self.in_model_turn = True
                        self._after_interrupted = False
                        self.said.append(sc.output_transcription.text)
                    if getattr(sc, "interrupted", False):
                        self.in_model_turn = False
                        self.skip_next_turn_complete = 0
                        # Absorb the paired turn_complete on the next message when not sent together
                        self._after_interrupted = not bool(sc.turn_complete)
                        await self.q.put(("interrupted",))
                        continue
                    if sc.turn_complete:
                        self.in_model_turn = False
                        if self._after_interrupted:
                            self._after_interrupted = False
                        elif self.skip_next_turn_complete > 0:
                            self.skip_next_turn_complete -= 1
                        elif not self.pending:
                            await self.q.put(("done",))
        except Exception as e:
            log.info("gemini session ended: %r", e)
        finally:
            await self.q.put(("closed",))

    async def _tools(self, calls):
        try:
            await self._run_tools(calls)
        except Exception as e:
            log.info("tool response not sent: %r", e)
        finally:
            self.pending -= 1

    async def _run_tools(self, calls):
        out = []
        for fc in calls:
            if fc.name == "end_conversation":
                log.info("tool end_conversation")
                await self.q.put(("closed",))
                return
            try:
                if fc.name == "learn_voice":
                    result = (
                        await asyncio.to_thread(speakers.learn, (fc.args or {}).get("name", ""), self.mic_audio())
                        if speakers else "voice recognition is off"
                    )
                else:
                    result = await run_tool(fc.name, fc.args or {})
            except Exception as e:
                result = f"error: {e}"
            log.info("tool %s(%s) -> %s", fc.name, fc.args, result)
            fr_kw = {"id": fc.id, "name": fc.name, "response": {"result": result}}
            if fc.name in NON_BLOCKING_TOOLS:
                fr_kw["scheduling"] = "WHEN_IDLE"
            out.append(self.types.FunctionResponse(**fr_kw))
        if self.in_model_turn and any(fc.name in NON_BLOCKING_TOOLS for fc in calls):
            self.skip_next_turn_complete += 1
        await self.session.send_tool_response(function_responses=out)

    async def close(self):
        try:
            await self._cm.__aexit__(None, None, None)
        except Exception:
            pass


def transcribe(pcm: bytes) -> str:
    """Local Whisper small fallback for turns Gemini missed (background noise, far speech)."""
    audio = speaker_id.pcm_to_float(pcm)
    langs = allowed_languages()
    if len(langs) == 1:
        lang = langs[0]
    else:
        _, _, probs = whisper.detect_language(audio)
        prob_map = dict(probs)
        lang = max(langs, key=lambda code: prob_map.get(code, 0.0))
    # Avoid vad_filter and global no_speech_prob cuts, which can drop quiet far speech
    segs, _ = whisper.transcribe(audio, language=lang, beam_size=1)
    kept = []
    for sg in segs:
        if getattr(sg, "no_speech_prob", 0.0) > 0.85 and getattr(sg, "avg_logprob", 0.0) < -1.0:
            continue
        if getattr(sg, "compression_ratio", 0.0) > 2.4:
            continue
        txt = sg.text.strip()
        if txt:
            kept.append(txt)
    return " ".join(kept).strip()


def send(ws, type_, **kw):
    # Firmware substring-matches compact JSON: no spaces
    return ws.send(json.dumps({"type": type_, **kw}, separators=(",", ":")))


class Conversation:
    """From wake word until the device gives up listening. Maps brain events to device phases."""

    def __init__(self, ws, brain):
        self.ws, self.brain = ws, brain
        self.started = time.monotonic()
        self.turn_open = self.replying = self.acked = False
        self.turn_started = self.last_speech = 0.0
        self.heard_n = self.heard_at_turn = self.said_at_turn = 0
        self.mic = bytearray()
        self.turn_mic = bytearray()
        self.pre_buf: list[bytes] = []
        self.pre_buf_bytes = 0
        self.ready = asyncio.Event()
        self.ready_at = 0.0
        self.speaker_checked, self.speaker_said = False, None
        self.last_loud, self.rescued, self.rescuing = 0.0, False, False
        self._play_gen = 0
        self._play_q: asyncio.Queue = asyncio.Queue()
        self._play_task: asyncio.Task | None = None
        self._reply_started_at = 0.0
        self._echo_rms: list[float] = []
        self._barge_open = False
        self._barge_hot_ms = 0.0
        self._barge_preroll = bytearray()
        self._cut_hot_ms = 0.0
        self._drop_audio_until = 0.0
        self.closed = False
        self._start_task = None
        brain.mic_audio = lambda: bytes(self.mic)

    async def start(self):
        await self.brain.start()
        await self._flush_pre_buf()
        self.ready_at = time.monotonic()
        self.ready.set()
        self._pump = asyncio.create_task(self._from_brain())
        self._dog = asyncio.create_task(self._watchdog())

    def start_bg(self):
        self._start_task = asyncio.create_task(self._start_with_fallback())

    async def _flush_pre_buf(self):
        while self.pre_buf and not self.closed:
            chunk = self.pre_buf.pop(0)
            self.pre_buf_bytes -= len(chunk)
            await self.brain.send_audio(chunk)

    async def _start_with_fallback(self):
        try:
            await self.brain.start()
        except Exception:
            if self.closed:
                return
            if OPTS.get("offline_fallback", True) and whisper is not None:
                log.exception("primary brain failed; switching to OfflineBrain")
                try:
                    self.brain = OfflineBrain()
                    self.brain.mic_audio = lambda: bytes(self.mic)
                    await self.brain.start()
                except Exception:
                    log.exception("offline fallback failed")
                    await send(self.ws, "error", audible=True)
                    await self.close()
                    return
            else:
                log.exception("brain failed to start")
                await send(self.ws, "error", audible=True)
                await self.close()
                return
        if self.closed:
            await self.brain.close()
            return
        try:
            await self._flush_pre_buf()
        except Exception as e:
            log.warning("pre_buf flush failed: %r", e)
            await self.close()
            return
        self.ready_at = time.monotonic()
        self.ready.set()
        self._pump = asyncio.create_task(self._from_brain())
        self._dog = asyncio.create_task(self._watchdog())

    def _barge_enabled(self) -> bool:
        return bool(OPTS.get("barge_in", False)) and not getattr(self.brain, "single_turn", False)

    def _cancel_playback(self):
        self._play_gen += 1
        while not self._play_q.empty():
            try:
                self._play_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        if self._play_task and self._play_task is not asyncio.current_task() and not self._play_task.done():
            self._play_task.cancel()
        self._play_task = None

    def _log_reply_echo(self, interrupted: bool):
        if not self._echo_rms:
            return
        vals = sorted(self._echo_rms)
        n = len(vals)
        p50 = vals[n // 2]
        p90 = vals[min(n - 1, int(n * 0.9))]
        mx = vals[-1]
        dur = time.monotonic() - self._reply_started_at
        log.info("reply %s (%.1fs, echo_rms n=%d p50=%.0f p90=%.0f max=%.0f)",
                 "interrupted" if interrupted else "done", dur, n, p50, p90, mx)

    async def _trigger_barge_in(self, reason: str):
        if not self.replying or self.closed:
            return
        self._cancel_playback()
        self._log_reply_echo(interrupted=True)
        log.info("barge-in (%s): cutting reply and switching to listening", reason)
        self.replying = False
        self.turn_open = True
        self.turn_started = time.monotonic()
        self.heard_at_turn = len(getattr(self.brain, "heard", []))
        self.said_at_turn = len(getattr(self.brain, "said", []))
        self.turn_mic = bytearray()
        self.speaker_checked = False
        self.rescued = False
        self.last_loud = 0.0
        self._barge_open = False
        self._barge_hot_ms = 0.0
        self._barge_preroll.clear()
        self._cut_hot_ms = 0.0
        await send(self.ws, "phase", value="listening")

    async def _finish_turn(self, done_meta):
        was_replying, had_prior_reply, turn_said, turn_tools = done_meta
        if self.closed:
            return
        if was_replying:
            self._log_reply_echo(interrupted=False)
        self.replying = self.turn_open = False
        if not was_replying and had_prior_reply:
            # Gemini proactively ignored follow-up chatter; plain idle avoids the fw 1.4.2 followup:false bug
            await send(self.ws, "phase", value="idle")
            asyncio.create_task(self.close())
            return True
        one_shot = (
            getattr(self.brain, "single_turn", False)
            or (
                OPTS.get("smart_followup", True)
                and bool(turn_tools)
                and all(t in ONE_SHOT_TOOLS for t in turn_tools)
                and "?" not in turn_said
            )
        )
        if one_shot and was_replying:
            await send(self.ws, "phase", value="idle", followup=False)
            asyncio.create_task(self.close())
            return True
        await send(self.ws, "phase", value="idle")
        return False

    async def _player(self, gen: int):
        t0 = None
        sent_bytes = 0
        try:
            while not self.closed and self._play_gen == gen:
                item = await self._play_q.get()
                if item[0] != gen or self._play_gen != gen or self.closed:
                    continue
                payload = item[1]
                if payload is None:
                    done_meta = item[2]
                    if t0 is not None:
                        rem = (sent_bytes / 48000.0) - (time.monotonic() - t0)
                        wait_s = max(0.0, rem - 0.15)
                        if wait_s > 0:
                            await asyncio.sleep(wait_s)
                    if self._play_gen == gen and not self.closed:
                        await self._finish_turn(done_meta)
                    return
                for i in range(0, len(payload), PLAY_CHUNK_BYTES):
                    if self._play_gen != gen or self.closed:
                        return
                    chunk = payload[i:i + PLAY_CHUNK_BYTES]
                    if t0 is None:
                        t0 = time.monotonic()
                    target = t0 + (sent_bytes / 48000.0) - PLAY_LEAD_S
                    delay = target - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    if self._play_gen != gen or self.closed:
                        return
                    await self.ws.send(chunk)
                    sent_bytes += len(chunk)
        except asyncio.CancelledError:
            pass

    async def on_mic(self, pcm: bytes):
        if self.closed:
            return
        if self.replying:
            if not self._barge_enabled():
                return
            rms = _pcm_rms(pcm)
            self._echo_rms.append(rms)
            self.mic += pcm
            min_rms = int(OPTS.get("barge_in_min_rms", 0))
            if min_rms > 0 and not self._barge_open:
                if rms >= min_rms:
                    self._barge_hot_ms += len(pcm) / 32.0
                    if self._barge_hot_ms >= BARGE_HOLD_MS:
                        self._barge_open = True
                        if self.ready.is_set():
                            await self.brain.send_audio(bytes(self._barge_preroll) + pcm)
                        self._barge_preroll.clear()
                    else:
                        self._barge_preroll += pcm
                        if len(self._barge_preroll) > BARGE_PREROLL_BYTES:
                            del self._barge_preroll[:-BARGE_PREROLL_BYTES]
                else:
                    self._barge_hot_ms = 0.0
                    self._barge_preroll += pcm
                    if len(self._barge_preroll) > BARGE_PREROLL_BYTES:
                        del self._barge_preroll[:-BARGE_PREROLL_BYTES]
            else:
                if self.ready.is_set():
                    await self.brain.send_audio(pcm)
            cut_rms = int(OPTS.get("barge_in_cut_rms", 0))
            if cut_rms > 0 and (time.monotonic() - self._reply_started_at) >= BARGE_WARMUP_S:
                if rms >= cut_rms:
                    self._cut_hot_ms += len(pcm) / 32.0
                    if self._cut_hot_ms >= BARGE_HOLD_MS:
                        if getattr(self.brain, "in_model_turn", False):
                            self._drop_audio_until = time.monotonic() + 1.2
                        await self._trigger_barge_in(f"local_rms={rms:.0f}")
                else:
                    self._cut_hot_ms = 0.0
            return
        if not self.turn_open:
            self.turn_open, self.turn_started = True, time.monotonic()
            self.heard_at_turn = len(getattr(self.brain, "heard", []))
            self.said_at_turn = len(getattr(self.brain, "said", []))
            self.turn_mic, self.speaker_checked, self.rescued = bytearray(), False, False
            self.last_loud = 0.0
            if not self.acked:
                self.acked = True
                await send(self.ws, "ack")
            await send(self.ws, "phase", value="listening")
        self.mic += pcm
        self.turn_mic += pcm
        if _pcm_rms(pcm) > speaker_id.SPEECH_RMS:
            self.last_loud = time.monotonic()
        if self.ready.is_set():
            await self.brain.send_audio(pcm)
        else:
            self.pre_buf.append(pcm)
            self.pre_buf_bytes += len(pcm)
            while self.pre_buf_bytes > PRE_BUF_MAX and self.pre_buf:
                self.pre_buf_bytes -= len(self.pre_buf.pop(0))
        if speakers and speakers.people and not self.speaker_checked and len(self.turn_mic) % 16000 < len(pcm):
            speech = speaker_id.from_speech(bytes(self.turn_mic))
            if len(speech) >= SPEAKER_SPEECH_S * 32000:
                self.speaker_checked = True
                asyncio.create_task(self._name_speaker(speech))

    async def _name_speaker(self, speech: bytes):
        try:
            name, score = await asyncio.to_thread(speakers.identify, speech)
            log.info("speaker: %s (%.2f)", name, score)
            name = name or "unknown"
            if name != self.speaker_said and not self.replying and not self.closed and self.ready.is_set():
                self.speaker_said = name
                await self.brain.send_text(f"[speaker: {name}]")
        except Exception as e:
            log.info("speaker note not sent: %r", e)

    async def _from_brain(self):
        async for ev in self.brain.events():
            if ev[0] == "thinking":
                if not self.replying and not self.closed:
                    await send(self.ws, "phase", value="thinking")
            elif ev[0] == "user_speech":
                if self.replying and self._barge_enabled():
                    await self._trigger_barge_in("user_speech")
            elif ev[0] == "interrupted":
                self._drop_audio_until = 0.0
                if self.replying:
                    await self._trigger_barge_in("gemini_interrupted")
            elif ev[0] == "audio":
                if self._drop_audio_until > 0:
                    if time.monotonic() < self._drop_audio_until:
                        continue
                    self._drop_audio_until = 0.0
                if not self.replying:
                    self.replying = True
                    self._reply_started_at = time.monotonic()
                    self._echo_rms = []
                    self._barge_open = False
                    self._barge_hot_ms = 0.0
                    self._barge_preroll.clear()
                    self._cut_hot_ms = 0.0
                    await send(self.ws, "phase", value="replying")
                    if self._barge_enabled():
                        self._cancel_playback()
                        self._play_task = asyncio.create_task(self._player(self._play_gen))
                if self._barge_enabled():
                    await self._play_q.put((self._play_gen, ev[1]))
                else:
                    await self.ws.send(ev[1])
            elif ev[0] == "done":
                if self._drop_audio_until > 0 and not self.replying:
                    self._drop_audio_until = 0.0
                    continue
                was_replying = self.replying
                had_prior_reply = self.said_at_turn > 0
                said_list = getattr(self.brain, "said", [])
                turn_said = "".join(said_list[self.said_at_turn:]).strip()
                self.said_at_turn = len(said_list)
                tt = getattr(self.brain, "turn_tools", None)
                turn_tools = list(tt) if tt else []
                if tt is not None:
                    tt.clear()
                done_meta = (was_replying, had_prior_reply, turn_said, turn_tools)
                if was_replying and self._barge_enabled() and self._play_task and not self._play_task.done():
                    await self._play_q.put((self._play_gen, None, done_meta))
                else:
                    if await self._finish_turn(done_meta):
                        return
        if not self.closed:
            await self.end()
            asyncio.create_task(self.close())

    async def _rescue(self, pcm: bytes):
        """Gemini heard nothing but the mic had speech: transcribe locally and send Gemini the text."""
        try:
            if not self.replying and not self.closed:
                await send(self.ws, "phase", value="thinking")
            text = await asyncio.to_thread(transcribe, pcm)
            log.info("gemini heard nothing; whisper heard: %r", text)
            heard = getattr(self.brain, "heard", [])
            if (text and not self.replying and not self.closed
                    and len(heard) == self.heard_at_turn and getattr(self.brain, "pending", 0) == 0):
                heard.append(text)
                await self.brain.send_text(
                    f"(You could not hear this; local speech recognition heard it, "
                    f"it may have small mistakes:) {text}"
                )
        except Exception as e:
            log.info("whisper rescue failed: %r", e)
        finally:
            self.rescuing = False
            self.last_speech = time.monotonic()

    async def _watchdog(self):
        while not self.closed:
            await asyncio.sleep(1)
            now = time.monotonic()
            n = len(getattr(self.brain, "heard", []))
            if n != self.heard_n:
                self.heard_n, self.last_speech = n, now
            waiting = self.turn_open and not self.replying
            quiet = now - max(self.turn_started, self.last_speech)
            quiet_mic = now - max(self.turn_started, self.last_speech, self.last_loud)
            # Only on the wake-word turn so background talk in follow-ups is not rescued into prompts
            if (whisper and waiting and not self.rescued and self.heard_at_turn == 0 and n == self.heard_at_turn
                    and getattr(self.brain, "pending", 0) == 0
                    and self.last_loud > 0
                    and not getattr(self.brain, "single_turn", False)
                    and now - max(self.last_loud, self.ready_at) > RESCUE_QUIET_S
                    and speaker_id.speech_seconds(bytes(self.turn_mic)) >= 1):
                self.rescued = self.rescuing = True
                asyncio.create_task(self._rescue(bytes(self.turn_mic)))
            silent = (waiting and not self.rescuing and n == self.heard_at_turn
                      and quiet_mic > _follow_up_ms() / 1000)
            stuck = (waiting and not self.rescuing and getattr(self.brain, "pending", 0) == 0
                     and quiet > REPLY_TIMEOUT_S)
            if silent or stuck or now - self.started > MAX_CONVO_S:
                log.info("watchdog ends conversation (silent=%s stuck=%s)", silent, stuck)
                await self.end()
                await self.close()

    async def end(self):
        # Firmware 1.4.2 bug: "followup":false sent while mic is open kills the NEXT conversation's follow-up
        if self.turn_open:
            await send(self.ws, "phase", value="idle")
        else:
            await send(self.ws, "phase", value="idle", followup=False)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        self._cancel_playback()
        for t in (getattr(self, "_start_task", None), getattr(self, "_pump", None), getattr(self, "_dog", None)):
            if t and t is not asyncio.current_task():
                t.cancel()
        await self.brain.close()
        if not getattr(self.brain, "single_turn", False):
            usage.add(time.monotonic() - self.started)
        heard_str = "".join(getattr(self.brain, "heard", []))
        said_str = "".join(getattr(self.brain, "said", []))
        log.info("heard: %s | said: %s", heard_str, said_str)
        if heard_str.strip() or said_str.strip():
            speaker = self.speaker_said if self.speaker_said not in (None, "unknown") else ""
            recent.add(heard_str, said_str, speaker=speaker)
        if OPTS.get("save_audio") and self.mic:
            save_recording(bytes(self.mic), " ".join(getattr(self.brain, "heard", [])))


def save_recording(pcm: bytes, text: str):
    """Save 16 kHz mic audio and transcript; prune oldest pairs beyond max_recordings."""
    REC_DIR.mkdir(parents=True, exist_ok=True)
    stem = REC_DIR / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with wave.open(f"{stem}.wav", "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(pcm)
    pathlib.Path(f"{stem}.txt").write_text(text.strip() + "\n")
    max_recs = int(OPTS.get("max_recordings", 500))
    if max_recs > 0:
        wavs = sorted(REC_DIR.glob("*.wav"))
        for old in wavs[:-max_recs]:
            old.unlink(missing_ok=True)
            old.with_suffix(".txt").unlink(missing_ok=True)


def authorized(ws) -> bool:
    token = OPTS.get("device_token")
    if not token:
        return True
    req = ws.request
    if req.headers.get("Authorization") == f"Bearer {token}":
        return True
    return parse_qs(urlparse(req.path).query).get("token", [""])[0] == token


def make_handler(brain_factory):
    async def handle(ws):
        if not authorized(ws):
            await ws.close(4001, "unauthorized")
            return
        log.info("device connected from %s", ws.remote_address)
        await send(ws, "hello", follow_up_ms=_follow_up_ms(), wake_open_delay_ms=500, follow_up_open_delay_ms=350)
        convo = None
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    if convo and not convo.closed:
                        await convo.on_mic(msg)
                    continue
                t = json.loads(msg).get("type")
                if t == "wake":
                    if convo:
                        await convo.close()
                    if usage.over():
                        if OPTS.get("offline_fallback", True) and whisper is not None:
                            log.warning("daily cap reached; using OfflineBrain")
                            convo = Conversation(ws, OfflineBrain())
                            convo.start_bg()
                            continue
                        log.warning("daily cap reached")
                        await send(ws, "error", audible=True)
                        convo = None
                        continue
                    convo = Conversation(ws, brain_factory())
                    convo.start_bg()
                elif t in ("interrupt", "flush") and convo:
                    log.info("device %s: conversation closed", t)
                    await convo.close()
                    convo = None
        finally:
            if convo:
                await convo.close()
            log.info("device disconnected")
    return handle


SPEAKER_SPEECH_S = 2
speakers = None
whisper = None
usage = Usage(DATA / "usage.json", int(OPTS.get("daily_minutes_cap", 60)))
memory = Memory(DATA / "memory.json")
recent = RecentHistory()


def _load_whisper_sync():
    from faster_whisper import WhisperModel
    download_dir = DATA / "whisper"
    download_dir.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        download_root=str(download_dir),
    )


async def _load_whisper_bg():
    global whisper
    try:
        log.info("loading whisper model '%s' in background...", WHISPER_MODEL)
        whisper = await asyncio.to_thread(_load_whisper_sync)
        log.info("whisper rescue ready")
    except Exception:
        log.exception("whisper rescue failed to load; running without it")


async def main(brain_factory=GeminiBrain):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    global speakers
    if OPTS.get("whisper_rescue", True):
        asyncio.create_task(_load_whisper_bg())
    if OPTS.get("speaker_id", True):
        try:
            speakers = speaker_id.Speakers(VOICE_MODEL, VOICES_DIR, float(OPTS.get("speaker_threshold", 0.35)))
        except Exception:
            log.exception("voice recognition failed to load; running without it")
    if supervisor_token():
        asyncio.create_task(ha_listener())
    async with serve(make_handler(brain_factory), "0.0.0.0", int(OPTS.get("port", 8765)), max_size=None) as server:
        log.info("listening on %s", OPTS.get("port", 8765))
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
