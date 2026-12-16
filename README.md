# Proof-or-Silence

A local FastAPI application that accepts MP3/WAV recordings, transcribes them with Deepgram, and extracts evidence-linked meeting notes with Google Gemini.

## 1. Requirements
- Python 3.10+
- A Deepgram API key: https://console.deepgram.com/
- A Gemini API key: https://aistudio.google.com/app/apikey

## 2. Setup

### macOS / Linux
```bash
cd proof_or_silence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Windows PowerShell
```powershell
cd proof_or_silence
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and paste your keys:
```env
DEEPGRAM_API_KEY=your_deepgram_key
GEMINI_API_KEY=your_gemini_key
GEMINI_MODEL=gemini-2.5-flash
DEEPGRAM_MODEL=nova-3
```

## 3. Run
```bash
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## Notes and limitations
- API keys stay on the server. Never paste them into `static/index.html` or commit `.env`.
- Upload limit is 100 MB; this starter stores the recording only in memory and does not persist uploaded audio.
- Deepgram speaker diarization labels speakers, but a single speaker can be split or mislabeled.
- Evidence validation checks that each generated quote occurs verbatim inside a recognized utterance. Playback jumps to the start of that utterance, not the exact word-level offset.
- Hindi/Hinglish recognition quality depends on the audio and Deepgram's multilingual support. Review the transcript before relying on notes.
- Reversal detection is model-assisted and should be reviewed. This is a starter implementation, not a compliance or legal record system.
- Before public deployment, add authentication, rate limiting, HTTPS, abuse protection, and a privacy/retention policy. Avoid deploying with `--reload`.
