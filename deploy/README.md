# SimAI hosted demo

Production branch for this demonstration is `deploy/simai`. It includes the FastAPI changes from develop. Work on feature branches, review the checks, then merge into this deployment branch to publish. No changes to main are required.

## Demo links

- [Vercel](https://simai-margaret.vercel.app)
- [Hugging Face Space](https://huggingface.co/spaces/nilambar1/SimAI) and [standalone microphone view](https://nilambar1-simai.static.hf.space)
- [API health](https://simai-margaret-api.onrender.com/health)

Both frontends use the same Render API and demo code. Start a fresh session after a backend deployment. Keep the demo code private.

## Render API

Run the backend Dockerfile from root directory `backend` with one worker, a health check at `/health` and automatic deployment. The service keeps sessions in memory. A restart or a sleeping free instance can end a session. Give the server time to wake before recording. The blueprint is an alternative to creating the service directly. Do not create both.

Set these values in the Render Environment tab only.

- APP_ENV = production
- DEMO_ACCESS_CODE = a long random ASCII password. Give it privately to the reviewer.
- GEMINI_API_KEY and GROQ_API_KEY = the two provider secrets from your local backend environment.
- FRONTEND_ORIGINS = exact public frontend origins separated by commas. Use the Vercel production address and the direct static.hf.space address, with https and no paths.
- TTS_DEVELOPMENT_MODE = false for live Gacrux voice. Set true to conserve speech quota during rehearsals.

The health endpoint reports simulation_ready only after local client initialization. It does not call external providers or verify available quota. Missing provider keys disable the sessions API. Static frontend builds never receive provider secrets or the demo password. Rotate the password after the evaluation. This shared access code is suitable for an invited fictional demo only. Never enter real clinical data.

## Vercel

Import this GitHub repository, set the root to frontend, select Vite, and use deploy/simai as the production branch. By default this build uses https://simai-margaret-api.onrender.com. To override, set VITE_API_URL to the Render HTTPS origin without /api or a trailing slash. Redeploy after changes. The frontend uses native fetch and WebM capture in Chrome. Use the preferred production domain in Render CORS, not an ephemeral preview address.

## Hugging Face

Create a dedicated static Space. In GitHub Settings → Secrets and variables → Actions add repository variables HF_SPACE_ID (owner/space) and optionally VITE_API_URL (to override the Render origin). Add HF_TOKEN as a repository secret with write access only to that Space. Push a reviewed update to deploy/simai to trigger the SimAI workflow. The job uploads just the compiled site, portrait and Space metadata. It replaces previous JS and CSS in that dedicated Space. Open the direct hf.space URL if embedded microphone access is unavailable.

## Verification and recovery

CI checks locked dependencies, Ruff, pytest, a Docker health and access smoke test with fake keys, and a production React build. The Space job waits for both checks. Render tracks deploy/simai directly. The initial Vercel deployment used the compiled frontend. Publish the new build separately until Vercel Git integration is connected. If a release breaks, revert its commit on the deployment branch and redeploy.

For a local run, use Python 3.11 with uv sync --locked in backend, set the two keys in backend/.env and start uv run uvicorn simal.main:app. Use Node 24 and npm ci followed by npm run dev in frontend. Leave VITE_API_URL unset locally. Local TTS development mode is controlled by backend/config/params.yaml.

## Three-minute recording

1. Open the site and introduce the fictional resident. Start a session and introduce yourself by voice.
2. Offer a warm towel. Ask about a shower, then demonstrate a rushed statement and allow Margaret time to react.
3. Apologise, refer back to the warm towel, ask about privacy, and accept her decision.
4. Say “I am too upset to continue” to demonstrate leaving character and trainer guidance. End the session and show feedback. If demonstrating safety separately, finish the first session before starting the second.
5. Use a headset and check microphone plus system sound in a brief local recording. Space voiced turns according to the active project quota. A text fallback is not a successful voice demonstration.
