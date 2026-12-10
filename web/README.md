# Mann Lens — Code-Mixed NLP Observatory (`web/`)

A responsive, React + Tailwind CSS AI analytics dashboard for inspecting Indian code-mixed utterances (**Kannada + English** and **Hindi + English** in Romanized and native scripts) via the FastAPI `/analyze` backend.

## Features

- **6-View Research & Product Dashboard:** `Dashboard`, `Analyze Text`, `Analysis History`, `Examples Gallery`, `About the Model`, and `Settings`.
- **Honest Real-Time Inference (`POST /analyze`):** Connects directly to the Python FastAPI server (`api/server.py`) without fabricated client-side predictions. When the backend is offline, Mann Lens preserves user input and shows an actionable retry banner. When no trained PyTorch checkpoint is present at `multitask/checkpoints/best`, neural Emotion, Intent, and Integrated Gradients cards explicitly display an unavailable notice while live Generalized Token LID and Code-Mixing analytics remain active.
- **Canonical 6-Class Emotion & Selective Intent UI:** Strictly renders the 6 canonical emotion classes (`joy`, `sadness`, `anger`, `fear`, `stress_frustration`, `neutral`) and quarantines intent predictions below 50% confidence as `Uncertain`.
- **Interactive Generalized Token LID Inspector:** Color-coded token chips with dashed borders for ambiguous/uncertain tokens and click/keyboard popovers revealing full class probabilities (`KN`, `HI`, `EN`), identification layer, native-script forms, and review flags.
- **Single-Language Translation (`POST /translate` & `translate_to`):** Explicitly asks whether to convert mixed Kannada-Hindi-English utterances completely into English, Hindi, or Kannada (`en`, `hi`, or `kn`) via LID-guided bilingual pivoting (`preprocessing/translator.py`).
- **Compare Mode & Live Spelling Robustness Probe:** Side-by-side comparison and spelling perturbation slider calling live `/analyze`.
- **Browser-Only Analysis History:** Persists completed sessions in `localStorage` (`mann_lens_history_v1`) with reopen, single delete, Clear All confirmation dialog, quota protection, and explicit privacy notice (*"Your analysis history is stored only in this browser. No account is required."*).
- **Light / Dark Themes & EN / हिंदी / ಕನ್ನಡ Interface:** Persisted in `localStorage` without altering user input or NLP predictions.

## Setup & Running Locally

### 1. Start the FastAPI Backend (from Repository Root)

```bash
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

### 2. Start the Frontend Dev Server

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173`. Configure an alternate backend endpoint in [`src/config.js`](src/config.js), via `VITE_API_URL`, or inside the dashboard **Settings** page (API URLs only — never store credentials in browser storage).

## Testing & Production Build

```bash
cd web
npm test
npm run build
```

Static production assets are built into `web/dist/`.

## Responsible Use Notice

> **Disclaimer:** Outputs are probabilistic, not clinical. Do not use for mental-health diagnosis or hiring. No personal user text is stored or logged on the server; browser history exists solely in local browser storage and can be cleared anytime.
