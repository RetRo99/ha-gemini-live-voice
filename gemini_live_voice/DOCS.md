# Gemini Live Voice Documentation

Connects a Home Assistant Voice PE running `voicepe-realtime-firmware` to Gemini Live.

## Options

| Option | Default | Description |
|---|---|---|
| `gemini_api_key` | `""` | Gemini API key from Google AI Studio. |
| `model` | `gemini-live-1` | Gemini Live model ID. |
| `voice` | `Aoede` | Prebuilt Gemini voice name (leave blank for model default). |
| `assistant_name` | `Nabu` | Name used in the system prompt. |
| `languages` | `en` | Comma-separated ISO language codes the assistant may answer in (for example `en` or `en, es, de`). Also guides local Whisper fallback. |
| `language` | `""` | Optional Gemini `speech_config.language_code` override. |
| `custom_vocabulary` | `""` | Comma-separated words (names, rooms, devices) passed to Gemini input transcription. |
| `custom_prompt` | `""` | Extra instructions appended to the base system prompt. |
| `timezone` | `UTC` | IANA timezone used for local time in the system prompt (for example `America/New_York`, `Europe/Berlin`). |
| `weather_entity` | `""` | Specific `weather.*` entity for the 2-day forecast. Blank picks the first exposed `weather.*` entity. |
| `shopping_list_entity` | `todo.shopping_list` | `todo.*` entity for the `shopping_list` tool. Leave blank to disable the tool. |
| `tts_entity` | `tts.piper` | Home Assistant TTS platform used by the offline fallback brain. |
| `port` | `8765` | WebSocket port the Voice PE connects to (`host_network: true`). |
| `device_token` | `""` | Optional bearer token checked via `Authorization: Bearer <token>` or `?token=<token>`. |
| `daily_minutes_cap` | `60` | Daily Gemini session cap in minutes (persisted in `/data/usage.json`). |
| `save_audio` | `false` | Save 16 kHz mic WAVs and transcripts under `/share/gemini_live_voice/recordings/`. |
| `max_recordings` | `500` | Maximum saved recording pairs (`0` disables pruning). |
| `web_search` | `false` | Enable Gemini Google Search grounding. Requires a paid key on Gemini 3+ models. |
| `silence_ms` | `500` | Gemini end-of-speech silence window in ms. |
| `thinking` | `MINIMAL` | Gemini thinking level (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`). |
| `speaker_id` | `true` | Enable offline `sherpa-onnx` CAM++ speaker recognition. |
| `speaker_threshold` | `0.35` | Cosine similarity threshold (`0.1` to `0.9`). |
| `whisper_rescue` | `true` | Download and run local `faster-whisper small` when a wake turn has speech that Gemini drops. |
| `smart_followup` | `true` | Close the mic without waiting for follow-up after one-shot tool replies with no question. |
| `offline_fallback` | `true` | Fall back to local Whisper + `conversation.home_assistant` + `tts_entity` if Gemini fails or the cap is hit. |
| `follow_up_ms` | `4500` | Open follow-up listening window after a reply (ms). |
| `proactive_audio` | `true` | Let Gemini stay silent on background chatter and non-directed speech. |
| `barge_in` | `false` | Pace playback and stream raw mic audio during replies so users can talk over the assistant. Requires XMOS `v1.4.1` and `barge_in: true` firmware for echo rejection. |
| `barge_in_min_rms` | `0` | Optional RMS energy gate before forwarding mic audio during replies (`0` streams all raw PCM). |
| `barge_in_cut_rms` | `0` | Optional local RMS cut-off during replies (`0` lets Gemini alone decide interrupts). |

## Speaker ID enrollment

- Say **"learn my voice"** during a conversation, give your first name, and speak for about 15 seconds with nobody else talking.
- Or place 16 kHz mono 16-bit PCM WAV clips in `/share/gemini_live_voice/voices/<Name>/*.wav` and restart the add-on.

## Troubleshooting

- **No answer on wake:** check the add-on logs for `device connected from ...` and confirm `va_url` uses port `8765` (or your configured `port`).
- **Session fails immediately with quota exceeded:** set `web_search: false` when using a free-tier Gemini API key.
- **First boot with Whisper rescue:** the `small` model (~480 MB) downloads into `/data/whisper` in the background. The WebSocket server starts right away; Whisper rescue activates once the download finishes.
- **Self-interrupts during barge-in:** leave `barge_in: false` on stock XMOS `v1.3.1`, or upgrade to XMOS `v1.4.1` with `0x50` reference gain tracking and `0x56` residual echo suppression during playback.
