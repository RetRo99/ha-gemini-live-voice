# Gemini Live Voice

A small Home Assistant add-on that connects a Home Assistant Voice PE (running [`voicepe-realtime-firmware`](https://github.com/TristanBrotherton/voicepe-realtime-firmware)) to Gemini Live for native speech-to-speech chat, while keeping Home Assistant in charge of smart-home control.

## What it does

- Streams 16 kHz mono PCM16 mic audio straight to Gemini Live and plays back 24 kHz mono PCM16 replies with no resampling.
- Keeps a cached snapshot of your Assist-exposed Home Assistant entities in memory (`state_changed` WebSocket listener) so state questions skip an extra tool round-trip.
- Starts the Gemini handshake concurrently on wake while buffering up to 5 s of early mic audio so opening words aren't clipped.
- Exposes only Assist-exposed entities through `home_assistant` (local `conversation.home_assistant`), `set_mode` (`select` / `input_select`), and optional `shopping_list` (`todo.*`).
- Supports `remember` / `forget` persistent memory (stored in `/data/memory.json`), short-term cross-wake context (last 5 turns / 15 min), voice games, and `end_conversation`.
- Runs local speaker ID (`sherpa-onnx` + 28 MB CAM++ VoxCeleb model, CPU, offline) and injects `[speaker: Name]` silently mid-turn.
- Runs optional local `faster-whisper` (`small`, int8) fallback when a wake turn has speech that Gemini drops (for example over loud background noise). The model downloads into `/data/whisper` on first boot in the background so installation stays fast on `amd64` and `aarch64`.
- Falls back to an offline pipeline (Whisper -> `conversation.home_assistant` -> local TTS such as `tts.piper`) when Gemini can't be reached or the daily minutes cap is hit.
- Supports paced playback and open-mic talk-over barge-in (`barge_in: true`) when paired with Voice PE XMOS `v1.4.1` and `barge_in: true` firmware.

## Install in Home Assistant

1. Open **Settings -> Add-ons -> Add-on Store -> Repositories**.
2. Add `https://github.com/RetRo99/ha-gemini-live-voice`.
3. Install **Gemini Live Voice**.
4. Paste your Gemini API key into `gemini_api_key` and start the add-on.

Note on Gemini API keys: on Gemini 3+ models, the free tier has `0` Google Search grounding quota and Google may use audio for training. Keep `web_search: false` on a free-tier key, or switch to a paid key to enable Search and disable training.

## Flash the Voice PE firmware

This add-on speaks the [`voicepe-realtime-firmware`](https://github.com/TristanBrotherton/voicepe-realtime-firmware) (`v1.4.2`) WebSocket protocol (plain `ws://`, compact JSON, no OpenAI dependency). Point `va_url` at your Home Assistant host on port `8765`:

```yaml
substitutions:
  name: home-assistant-voice-pe
  friendly_name: Home Assistant Voice PE
  api_key: !secret api_key
  ota_password: !secret ota_password
  wifi_ssid: "unused"
  wifi_password: "unused"
  va_url: "ws://<HA-IP>:8765/"
  default_wake_word: "Okay Nabu"

packages:
  realtime: !include home-assistant-voice.realtime.yaml

# Keep the Wi-Fi credentials already provisioned over Bluetooth
wifi:
  ssid: !remove
  password: !remove

# Optional: stock Okay Nabu model tuned for the Voice PE speaker
micro_wake_word:
  models:
    - model: https://github.com/kahrendt/microWakeWord/releases/download/okay_nabu_20241226.3/okay_nabu.json
      id: !extend wake_nabu
```

For hands-free talk-over (`barge_in: true` in both firmware and add-on options), upgrade the Voice PE's XMOS XU316 DSP to `v1.4.1` (`esphome/voice-kit-xmos-firmware`) with DAC reference gain tracking (`0x50`) and residual echo suppression (`0x56`) during playback. On stock `voicepe-realtime` (`v1.4.2`), keep `barge_in: false`.

## Architecture

```
Voice PE (ESP32-S3 + XMOS)
  -- 16 kHz PCM16 + wake/interrupt -->
Local HA Add-on (Python, host_network: true)
  <-- 24 kHz PCM16 + hello/ack/phase --
        |                        |
        v                        v
  Gemini Live WebSocket    Home Assistant API
  (gemini-live-1)          (SUPERVISOR_TOKEN)
```

## Companion Stremio TV integration

For Android TV / Google TV playback (*"Continue watching"*, *"Play Silicon Valley"*, *"Previous episode"*), pair this add-on with the standalone HACS integration [`ha-stremio`](https://github.com/RetRo99/ha-stremio) (also works with stock Home Assistant Assist without this add-on).

## License

MIT.
