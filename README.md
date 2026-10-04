# 🎙️ ARIA: Voice AI Assistant

**Talk to an AI and hear it talk back.** ARIA is a speech-to-speech assistant with persistent memory, six auto-selected tools, and support for 99 languages.

[![CI](https://github.com/ayush-s-tomar/aria-voice-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ayush-s-tomar/aria-voice-assistant/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://aria-bot.streamlit.app/)
[![LLM](https://img.shields.io/badge/LLM-Groq%20GPT--OSS%20120B-orange)](https://groq.com/)
[![Memory](https://img.shields.io/badge/Memory-Upstash%20Redis-00E9A3)](https://upstash.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

### 🌐 [Try the live demo → aria-bot.streamlit.app](https://aria-bot.streamlit.app/)

```mermaid
flowchart LR
    A[🎤 Your voice] --> B[Groq Whisper<br/>STT]
    B --> C[GPT-OSS 120B<br/>on Groq + tools]
    C --> D[gTTS / ElevenLabs<br/>TTS]
    D --> E[🔊 Spoken reply]
    C <--> F[(Upstash Redis<br/>memory)]
```

> **Which build is the demo?** The live demo runs the Streamlit build in `streamlit-app/`, which is fully self-contained and needs no separate backend. The FastAPI backend (`backend/`) and WebSocket frontend (`frontend/`) are included for self-hosting but are not publicly hosted.

---

## Contents

[Demo](#demo) · [Features](#features) · [Two Builds](#two-builds) · [Project Structure](#project-structure) · [Tech Stack](#tech-stack) · [Local Setup](#local-setup) · [Deploy Your Own](#deploy-your-own) · [How Memory Works](#how-memory-works) · [Built-in Tools](#built-in-tools) · [Persona Customization](#persona-customization) · [Premium Voice](#premium-voice-elevenlabs) · [Security Notes](#security-notes) · [CI/CD](#cicd) · [Roadmap](#roadmap) · [License](#license)

---

## Demo

![ARIA recording a spoken question and replying aloud with tool use](assets/ARIA.gif)

[▶️ Watch the full walkthrough video](https://github.com/user-attachments/assets/9b895558-3266-4002-9a06-5e0ee013c635)

---

## Features

- 🎤 **Voice input**: record straight from your browser microphone
- 🌍 **99 languages**: speak Hindi, Spanish, French, English and more; the language is auto-detected and passed through to TTS
- 🧠 **Persistent memory**: session history lives in Upstash Redis and survives restarts and redeploys
- 🔊 **Voice output**: replies are spoken via gTTS (free) or ElevenLabs multilingual v2 (premium)
- 🛠️ **6 built-in tools**: web search, calculator, live weather, Wikipedia, date/time and unit conversion, chosen automatically per message
- 🎭 **Persona customization**: tell ARIA how to speak (concise, formal, tutor, Hindi, and so on)
- 💬 **Text fallback**: type instead if a mic isn't available
- ⚡ **TTS caching**: repeated phrases skip regeneration, cutting latency and API calls

---

## Two Builds

The Streamlit and FastAPI builds are two deliberate deployment targets, not a migration from one to the other.

| | **Streamlit** (`streamlit-app/`) | **FastAPI + WebSocket** (`backend/`, `frontend/`) |
|---|---|---|
| Best for | Zero-setup public demo | Self-hosting and embedding |
| Hosting | Streamlit Community Cloud | Render (config included) or any Python host |
| Auth | None (per-tab session ID) | GitHub OAuth + JWT sessions |
| Streaming | Full reply | Token streaming over WebSocket |
| Extras | | Dark/light theme toggle |
| Status | **Live** | Self-host only |

---

## Project Structure

```
aria-voice-assistant/
├── streamlit-app/                # Live target: Streamlit Community Cloud
│   ├── streamlit_app.py          # Single-file voice UI: mic, chat, sidebar, persona
│   └── services/
│       ├── transcriber.py        # Groq Whisper large-v3 STT
│       ├── llm.py                # GPT-OSS 120B: tool use + persona
│       ├── tts.py                # gTTS / ElevenLabs: language passthrough, caching
│       └── memory.py             # Upstash Redis: rolling history + persona store
├── backend/                      # FastAPI backend (self-host only)
│   ├── main.py                   # HTTP + WebSocket endpoints, auth middleware
│   └── services/                 # Same services as above, plus auth.py (OAuth + JWT)
├── frontend/
│   └── index.html                # Single-file WebSocket voice UI (pairs with backend/)
├── assets/                       # Demo GIF, screenshots, README media
├── docs/                         # GitHub Pages copy of the frontend + demo assets
├── .github/workflows/ci.yml      # Lint + import check on every push/PR
├── render.yaml                   # Render config for the backend
├── LICENSE                       # MIT
└── README.md
```

---

## Tech Stack

| Layer | Tech |
|---|---|
| STT | Groq Whisper large-v3 (cloud, free tier, 99 languages) |
| LLM | Groq · GPT-OSS 120B with tool use |
| TTS | gTTS (free) / ElevenLabs multilingual v2 (premium) |
| Memory | Upstash Redis |
| Tools | Tavily · calculator · wttr.in · Wikipedia REST · datetime · unit converter |
| API (self-host) | FastAPI · Uvicorn · WebSockets · GitHub OAuth · JWT |
| Frontend | Streamlit (live) / vanilla HTML, CSS and JS (self-host) |
| CI/CD | GitHub Actions (ruff lint + import check) · Streamlit Community Cloud |

---

## Local Setup

Runs the Streamlit build, which matches the live demo.

### Prerequisites

- Python 3.11
- A Groq API key from [console.groq.com](https://console.groq.com)
- An Upstash Redis database from [upstash.com](https://upstash.com) (free tier works)
- *(Optional)* a [Tavily](https://tavily.com) key for web search and an [ElevenLabs](https://elevenlabs.io) key for premium voice

### 1. Clone and install

```bash
git clone https://github.com/ayush-s-tomar/aria-voice-assistant.git
cd aria-voice-assistant/streamlit-app
```

**Windows**
```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure secrets

Create `.streamlit/secrets.toml` inside `streamlit-app/`:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
UPSTASH_REDIS_REST_URL = "https://your-db.upstash.io"
UPSTASH_REDIS_REST_TOKEN = "your_upstash_token_here"
TAVILY_API_KEY = "your_tavily_key_here"
```

Optional settings:

| Key | Default | Purpose |
|---|---|---|
| `ELEVENLABS_API_KEY` | *(blank)* | Leave blank to use free gTTS |
| `ELEVENLABS_VOICE_ID` | Rachel | Voice used when ElevenLabs is enabled |
| `ARIA_NAME` | `ARIA` | Rename the assistant |
| `ARIA_PERSONA_EXTRA` | *(blank)* | Extra instructions appended to the system prompt |
| `SESSION_TTL_HOURS` | `24` | How long sessions persist in Redis |

> `web_search` needs `TAVILY_API_KEY`; every other tool works without extra keys.

### 3. Run

```bash
streamlit run streamlit_app.py
```

Opens at `http://localhost:8501`.

---

## Deploy Your Own

### 1. Upstash Redis (memory)

Create a database at [upstash.com](https://upstash.com), pick a region, and copy the **REST URL** and **REST Token** from the dashboard.

### 2. Streamlit Community Cloud (recommended)

1. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** and connect your fork.
2. Set the main file path to `streamlit-app/streamlit_app.py`.
3. Paste the keys from [Local Setup](#2-configure-secrets) under **Settings → Secrets** (TOML format).
4. Deploy. Your app goes live at its `*.streamlit.app` URL.

### 3. FastAPI backend (optional, self-host only)

1. On [render.com](https://render.com), choose **New → Web Service** and connect your fork. `render.yaml` is auto-detected.
2. Add the environment variables listed in `backend/.env.example`.
3. Point `frontend/index.html` at your service by updating `const API` and `const WS_API` with your Render URL. For GitHub Pages hosting, make the same change in `docs/`.

---

## How Memory Works

Each browser tab generates a unique `session_id`. History is stored in Upstash Redis as a **rolling 20-message window**, so it persists across restarts and redeploys. Sessions expire after 24 hours by default (set `SESSION_TTL_HOURS` to change this).

---

## Built-in Tools

ARIA picks the right tool from your message. No commands needed.

| Tool | Try saying | Requires |
|---|---|---|
| `web_search` | "Latest AI news", "Who won IPL 2025?" | `TAVILY_API_KEY` |
| `calculator` | "15% of 8500", "sqrt(144) + 20" | Nothing |
| `get_weather` | "Weather in Mumbai", "Is it raining in Delhi?" | Nothing (uses wttr.in) |
| `wikipedia` | "Who is APJ Abdul Kalam?", "Tell me about black holes" | Nothing |
| `get_datetime` | "What time is it?", "What day is today?" | Nothing |
| `unit_converter` | "100 km to miles", "37°C in Fahrenheit" | Nothing |

---

## Persona Customization

Pick a preset (Concise, Casual, Formal, Tutor, Witty, Hindi) or write your own instruction in the sidebar. The persona is stored alongside session history in Redis and applies to every reply until you reset it.

---

## Premium Voice (ElevenLabs)

1. Get an API key at [elevenlabs.io](https://elevenlabs.io).
2. Add it to your secrets:
   ```toml
   ELEVENLABS_API_KEY = "your_key_here"
   ELEVENLABS_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel (default)
   ```
3. Select **ElevenLabs** under *Voice engine* in the sidebar. No code changes needed.

---

## Security Notes

- **The public demo has no login.** Session isolation comes from a per-tab `session_id`, not authentication, so treat it as a shared demo rather than a private assistant.
- **Self-host for privacy.** The FastAPI backend adds GitHub OAuth and JWT sessions, which is the right path if ARIA needs to be genuinely private.
- **Secrets stay out of the repo.** API keys are read only from `secrets.toml` or environment variables, never hardcoded, and are excluded by `.gitignore`.
- **Nothing persists forever.** Redis session data expires automatically via `SESSION_TTL_HOURS`.

---

## CI/CD

Every push and PR to `main` runs [`ci.yml`](.github/workflows/ci.yml), which installs dependencies, lints with `ruff`, and verifies the app imports cleanly. Streamlit Community Cloud redeploys automatically on every push to `main`.

---

## Roadmap

- [x] Speech-to-speech pipeline (Whisper → GPT-OSS 120B → TTS)
- [x] Persistent cross-session memory via Upstash Redis
- [x] 6 auto-selected tools
- [x] Persona customization with presets and free-text instructions
- [x] Premium TTS upgrade path (ElevenLabs)
- [x] Self-hostable FastAPI + WebSocket variant with GitHub OAuth
- [ ] Wake-word activation for hands-free use in the Streamlit build
- [ ] Streaming TTS playback (speak while generating, not after)
- [ ] Public multi-user auth on the Streamlit demo

---

## License

MIT. See [LICENSE](LICENSE) for details.

---

## Author

**Ayush Singh Tomar**, AI Developer
[LinkedIn](https://linkedin.com/in/ayush-s-tomar) · [GitHub](https://github.com/ayush-s-tomar) · [Portfolio](https://ayush-s-tomar.vercel.app)
