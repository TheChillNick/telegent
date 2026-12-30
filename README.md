# Telegent

AI voice agent real-time: pengguna menelepon akun Telegram (panggilan privat 1-on-1),
dijawab otomatis oleh AI dengan suara bahasa Indonesia, mendukung **tool calling**.

Dibangun di atas `pyrogram` (signaling MTProto) + `ntgcalls` (media WebRTC) +
**Google Gemini Live API** (`google-genai`).

<!-- project-media:start -->
<p align="center">
  <a href="assets/media/poster.png"><img src="assets/media/preview.webp" width="640" alt="Gagang telepon merah muda melayang di antara dua gelembung percakapan berisi gelombang suara."></a>
  <br>
  <a href="assets/media/loop.mp4">Tonton animasi 6 detik</a> &nbsp;·&nbsp; <a href="assets/media">Semua berkas media</a>
  <br>
  <a href="assets/media/fluid.svg">Latar animasi (SVG)</a> &nbsp;·&nbsp; <a href="assets/media/fluid-still.svg">Latar statis</a>
</p>
<!-- project-media:end -->

---

## Arsitektur

| Lapisan | Modul | Peran |
|---|---|---|
| Konfigurasi | `telegent.config` | `Settings` tervalidasi dari env/.env |
| Audio | `telegent.audio.{resampler,framing,cadence}` | Resampling, framing 10 ms, pacing cadence-stabil |
| Telegram | `telegent.telegram.{signaling,media,call_session}` | Signaling panggilan, media ntgcalls, state machine per panggilan |
| AI | `telegent.ai.{live_session,prompt,events}` | Sesi Gemini Live + event netral |
| Tool | `telegent.ai.tools.{spec,registry,builtin}` | Deklarasi + eksekusi tool |
| Orkestrasi | `telegent.app` | Klien Telegram, dispatch panggilan, batas konkurensi |

Prinsip:
- **Banyak panggilan bersamaan** — semua state bersifat per-`CallSession` (tidak ada global mutable).
- **Seam untuk testability** — `protocols.AudioSink` dan `protocols.LiveVoiceSession`
  memungkinkan komponen inti diuji dengan fake tanpa jaringan/native.
- **Audio mulus** — frame dikirim pada cadence tetap 10 ms; saat tidak ada audio AI,
  dikirim frame senyap (mencegah jitter-buffer underrun).

Detail lebih lanjut: [`docs/architecture.md`](docs/architecture.md).

---

## Setup Lokal (uv)

Proyek memakai [uv](https://docs.astral.sh/uv/) untuk mengelola dependensi & lingkungan
(konfigurasi ada di `pyproject.toml`, versi terkunci di `uv.lock`).

```bash
uv sync                    # buat .venv sesuai uv.lock (dev group terpasang)
uv sync --extra poc        # opsional: + sounddevice (mic/speaker untuk PoC lokal)
cp .env.example .env       # isi TELEGRAM_API_ID/HASH & GEMINI_API_KEY
```

Jalankan:

```bash
uv run telegent            # atau: uv run python -m telegent
```

Saat pertama kali, Pyrogram meminta nomor telepon & kode OTP secara interaktif di terminal.
Telepon akun Telegram tersebut untuk menguji percakapan.

---

## Setup Docker

Login Telegram **sekali** (interaktif) agar file sesi tersimpan di volume `./data`:

```bash
mkdir -p data
docker compose run --rm telegent        # ikuti prompt login sekali
```

Setelah sesi ada, jalankan sebagai service:

```bash
docker compose up -d
docker compose logs -f
```

Catatan:
- File `*.session` disimpan di volume `./data` (bertahan antar restart).
- Panggilan P2P butuh UDP keluar; mode bridge umumnya cukup. Bila media tidak
  tersambung, aktifkan `network_mode: host` di `docker-compose.yml`.

---

## Konfigurasi (`.env`)

| Variabel | Default | Keterangan |
|---|---|---|
| `TELEGRAM_API_ID` / `TELEGRAM_API_HASH` | — | Wajib (dari my.telegram.org) |
| `GEMINI_API_KEY` | — | Wajib (Google AI Studio) |
| `TELEGRAM_SESSION_NAME` | `userbot_session` | Nama file sesi (tanpa `.session`) |
| `TELEGRAM_SESSION_DIR` | `.` | Direktori sesi (`/data` di Docker) |
| `GEMINI_MODEL` | `gemini-3.1-flash-live-preview` | Model Live API |
| `VOICE_ENGINE` | `gemini` | Incoming calls use `gemini`, `openai`, or `alternate` |
| `OPENAI_REALTIME_MODEL` | `gpt-realtime-2.1-mini` | Must match the meter. Supports `gpt-realtime-2.1`. |
| `OPENAI_VOICE` | `cedar` | Realtime voice. Must match the meter. |
| `ALLOWED_USER_IDS` | *(kosong = semua)* | Whitelist ID Telegram, pisah koma |
| `MAX_CONCURRENT_CALLS` | `4` | Batas panggilan bersamaan |
| `MAX_CALL_DURATION` | `600` | Durasi maksimum 1 panggilan (detik); `0` = tanpa batas |
| `MAX_CALLS_PER_WINDOW` | `5` | Rate-limit: maksimum panggilan per pengguna dalam satu jendela; `0` = tanpa batas |
| `CALL_WINDOW_SECONDS` | `60` | Panjang jendela rate-limit (detik) |
| `LOG_LEVEL` | `INFO` | Level logging |
| `SYSTEM_INSTRUCTION` / `GREETING_PROMPT` | *(default di kode)* | Persona & sapaan |

CLI opsional: `--allow-user <id>` (boleh berulang), `--log-level`.

### Kai's OpenAI Realtime trial

Write `gemini`, `openai`, or `alternate` to `/data/voice-engine` to override the
environment on the next incoming call. For local runs this file lives in
`TELEGRAM_SESSION_DIR`. Remove the override to use the environment again.
Alternate starts with Gemini and saves the next engine in `voice-engine.next`
in the same directory. The choice advances for each admitted incoming call,
including an OpenAI attempt that falls back.

OpenAI Realtime announces itself in the greeting, uses 24 kHz mono PCM16,
and runs the same tool registry. It gets a 30-second client secret through
`KAI_API_BASE` using the existing `KAI_API_TOKEN`. The host meter supplies the
persona, memory and voice settings. Both services need the same
`KAI_API_TOKEN`.
The call uses Gemini if Realtime setup fails or the mint request reaches five
seconds. An active Realtime call ends at the earlier of the configured call
limit and 59 minutes, or when the meter requests it to end.

---

## Tool Calling

Tool didaftarkan di `telegent.app.TelegentApp` (lihat `ai/tools/builtin.py`).
Tool bawaan: `get_current_datetime` dan `end_call` (mengakhiri panggilan).

Menambah tool baru:

```python
from telegent.ai.tools.spec import ToolSpec, ToolContext

async def handler(ctx: ToolContext, args: dict) -> dict:
    return {"output": {...}}          # atau {"error": "..."} bila gagal

spec = ToolSpec(
    name="nama_tool",
    description="Dijelaskan ke model untuk memutuskan kapan memanggilnya.",
    parameters_json_schema={"type": "object", "properties": {...}},
    handler=handler,
    timeout=5.0,
    behavior="BLOCKING",              # atau "NON_BLOCKING"
)
```

Panduan lengkap: [`docs/tools.md`](docs/tools.md).

---

## Testing

```bash
uv run pytest -q                 # unit + integration (dengan fake, tanpa jaringan)
uv run pyright src/telegent      # type checking
```

---

## Struktur Proyek

```
src/telegent/               # paket utama
tests/                      # unit + integration test (fake)
scripts/                    # utilitas manual (call_debugger, gemini_live_check)
docs/                       # dokumentasi
.github/workflows/ci.yml    # CI (uv + pytest + pyright)
Dockerfile, docker-compose.yml
pyproject.toml, uv.lock
```

---

## Troubleshooting

- **Crash `SIGABRT` / "Abort trap: 6" saat program dimatikan (macOS).**
  Berasal dari destruktor statis `ntgcalls` (WebRTC C++) yang berjalan saat
  interpreter Python keluar (`__cxa_finalize`). Telegent sudah keluar lewat
  `os._exit()` untuk melewatinya — lihat `telegent/__main__.py::_exit_cleanly`.
  Ini normal dan tidak memengaruhi fungsionalitas.

---

## Lisensi

Kode proyek ini dilisensikan di bawah **MIT** — lihat [`LICENSE`](LICENSE).

Komponen pihak ketiga: `ntgcalls` (LGPL/GPL) · `pyrogram` (LGPLv3) · `google-genai` (Apache-2.0).
