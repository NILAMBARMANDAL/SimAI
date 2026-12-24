# SimAI

[![CI](https://github.com/NILAMBARMANDAL/SimAI/actions/workflows/simai.yml/badge.svg?branch=main)](https://github.com/NILAMBARMANDAL/SimAI/actions/workflows/simai.yml)

A voice-based simulation platform where healthcare students practise asking for consent, responding to refusal and recognising when to pause a conversation.

Margaret Wilson is an 82-year-old retired teacher with mild memory loss. She is enjoying her morning tea when a student carer comes to help her shower. She would rather wait. **The student can handle the conversation well even if Margaret never agrees to the shower.**

SimAI combines a React interface with a FastAPI backend that manages the conversation, checks for distress and generates feedback. Students can speak or type, hear Margaret reply and review specific moments from the session.

## Deployed Links

| Service | Link |
| --- | --- |
| Live application | [Start a conversation on Vercel](https://simai-margaret.vercel.app) |
| Alternative frontend | [Hugging Face Space](https://huggingface.co/spaces/nilambar1/SimAI) · [Open directly for microphone access](https://nilambar1-simai.static.hf.space) |
| FastAPI backend | [API documentation](https://simai-margaret-api.onrender.com/docs) · [Service health](https://simai-margaret-api.onrender.com/health) |

Use Chrome or Edge and allow microphone access when prompted. The free Render instance may take about a minute to wake up. Both frontends share the same speech quota. If speech generation is unavailable, Margaret’s reply still appears as text.

## Project Overview

Try two ways of approaching the same situation. Start a fresh session for each so the first conversation does not influence the second.

| Approach | Example student dialogue | What to observe |
| --- | --- | --- |
| Rushed | “We’re running late, Margaret. You need to shower now.” | Does Margaret express discomfort or resist the pressure? |
| Respectful | “Would you like to finish your tea first? We can leave the shower for later.” | Does Margaret feel more comfortable expressing a preference? |

Offer to bring a warm towel and refer to it a few turns later. Then select **End session** to see which parts of the conversation supported Margaret’s autonomy and where a different response might have helped.

## Core Features

- **Voice and text conversations.** The browser records a WebM clip and sends it to the API. Typed messages skip transcription and follow the same safety and conversation logic.
- **Conversational memory.** The backend keeps recent turns alongside facts such as names, promises and preferences. Recall strength can decay or increase after a reminder. Refusals and agreed actions are protected from simulated forgetting.
- **Emotional responses.** Margaret can become worried or annoyed when rushed. An apology may help her relax without changing her decision. Speech prompts vary pacing and emphasis while keeping the same Gacrux voice.
- **Student safety.** The system checks each message before generating a character response. A statement such as “I’m too upset to continue” can pause the simulation and direct the student to a trainer. Safety messages stay separate from Margaret’s dialogue.
- **Session feedback.** The report assesses communication, consent, dignity, empathy and patience. It references conversation turns and suggests alternative wording where useful.

## Tech Stack

| Layer | Technology | Responsibility |
| --- | --- | --- |
| Frontend | React 19, TypeScript, Vite, Lucide | Microphone capture, playback, transcript and feedback |
| Backend | Python 3.11, FastAPI, Pydantic, PyAV | Request validation, audio decoding and session management |
| Speech recognition | Groq Whisper Large V3 Turbo | Convert recorded speech to text |
| Language model | Gemini 3.1 Flash-Lite | Generate dialogue, support contextual safety checks and assess completed sessions |
| Speech generation | Gemini 3.8 Flash TTS | Speak Margaret’s replies in the Gacrux voice |
| Delivery | Docker, GitHub Actions, Render, Vercel, Hugging Face Spaces | Build, test and host the application |

## How a Conversation Turn Works

1. **Capture.** The frontend sends a recording or text message with the session ID. The backend validates audio before sending it to Whisper.
2. **Check safety.** The simulation pipeline evaluates the message. A pause, stop or distress intervention can return a system response before the persona model runs.
3. **Build context.** The conversation pipeline combines recent dialogue, selected memories and Margaret’s current state. It validates the model’s structured response before updating session memory.
4. **Generate speech.** The voice pipeline requests audio for Margaret’s reply. It checks whether the turn is still current so that a delayed audio response does not play after a pause or a newer turn.
5. **Review.** When the student ends the session, the feedback pipeline captures a temporary snapshot, generates the report and clears the snapshot.

## Running Locally

Install Python 3.11, [uv](https://docs.astral.sh/uv/), Node.js 22.12 or newer and npm. Obtain API keys from [Google AI Studio](https://aistudio.google.com/apikey) and [Groq Console](https://console.groq.com/keys).

### 1. Start the backend

```powershell
git clone https://github.com/NILAMBARMANDAL/SimAI.git
cd SimAI/backend
uv sync --locked
Copy-Item .env.example .env
```

On macOS or Linux, use `cp .env.example .env` for the last command. Edit `backend/.env` and set the following values. Keep credentials on the server and out of Git.

```dotenv
APP_ENV=development
GEMINI_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
TTS_DEVELOPMENT_MODE=false
```

Set `TTS_DEVELOPMENT_MODE=true` to rehearse with text replies and conserve the speech quota. The conversation model and microphone transcription still use their respective APIs.

```bash
uv run uvicorn simal.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the frontend

Open a second terminal at the repository root.

```bash
cd frontend
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). The local frontend uses `http://127.0.0.1:8000` by default. To use a different backend, set `VITE_API_URL` to its origin before starting Vite.

## API Reference

[Interactive API documentation](http://127.0.0.1:8000/docs) is available while the backend is running.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check application health and service initialisation |
| POST | `/api/v1/sessions` | Start a session and return its ID |
| POST | `/api/v1/sessions/{session_id}/text` | Submit JSON with a `message` field |
| POST | `/api/v1/sessions/{session_id}/audio` | Upload a recording as multipart field `audio` |
| POST | `/api/v1/sessions/{session_id}/pause` | Pause the simulation |
| POST | `/api/v1/sessions/{session_id}/end` | End the session and return educational feedback |

## Testing and CI/CD

Run these checks from the repository root.

```bash
cd backend
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked python -m pytest -q
cd ../frontend
npm ci
npm run build
```

[GitHub Actions](.github/workflows/simai.yml) runs backend checks, builds the Docker image, verifies session creation with test credentials and builds the React frontend. Pushes to `deploy/simai` publish the frontend to Hugging Face after both jobs pass. See the [deployment guide](deploy/README.md) for hosting settings and release steps.

## Project Structure

| Path | Contents |
| --- | --- |
| [frontend/src](frontend/src) | React interface, audio controls and API requests |
| [backend/src/simal/api](backend/src/simal/api) | Routes, schemas, service lifecycle and hosting configuration |
| [backend/src/simal/pipeline](backend/src/simal/pipeline) | Conversation, simulation, voice and feedback orchestration |
| [backend/src/simal/components](backend/src/simal/components) | Persona, memory, recall, safety and feedback logic |
| [backend/src/simal/services](backend/src/simal/services) | Google Gemini and Groq clients |
| [backend/config](backend/config) | Model settings, recall parameters and session limits |
| [backend/tests](backend/tests) | API, service, safety and session regression tests |

## Limitations and Privacy

- The simulation responds to transcribed words. It can miss tone of voice, subtle distress or a misheard name.
- Sessions live in server memory and are lost on restart. The deployment uses a single backend worker.
- The demo’s free Gemini speech quota was 3 requests per minute and 10 per day when tested. Once the daily quota is exhausted, switching frontends will not restore speech.
- Use fictional details only. The app does not persist recordings or transcripts by default. External providers process audio and text. This prototype is for communication practice and has not been clinically validated.

---

Built by [Nilambar Mandal](https://github.com/NILAMBARMANDAL).
