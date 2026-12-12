"""Settings, all overridable from the environment or a .env file in the project root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load_env_file(path) -> None:
    """Read KEY=VALUE lines into the environment without overriding what is already set. Uses python-dotenv when
    it is installed and a small parser otherwise, so settings never vanish silently in a half-installed venv."""
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
        return
    except Exception:
        pass
    try:
        for ln in Path(path).read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except OSError:
        pass


load_env_file(ROOT / ".env")


def _flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


MODEL = os.getenv("SCANSAATHI_MODEL", "gemini-3.8-live")
ROOM_ID = os.getenv("SCANSAATHI_ROOM", "ct_room_1")
ROOM_NAME = "CT Room 1"
SCANNER_ID = "ASTER-CT64-01"
SCANNER_NAME = "Aster CT-64"

DATA_DIR = Path(os.getenv("SCANSAATHI_DATA", ROOT / "data"))
CORPUS_DIR = ROOT / "corpus"
ROOM_CARD = ROOT / "room_cards" / f"{ROOM_ID}.md"
DB_PATH = Path(os.getenv("SCANSAATHI_DB", DATA_DIR / "scansaathi.db"))
CLIENT_DIR = ROOT / "client"
EVAL_DIR = ROOT / "eval"

# Action safety
CONFIRM_GATE = os.getenv("CONFIRM_GATE", "transcript").lower()  # transcript | tap | off
CONFIRM_WAIT_S = float(os.getenv("CONFIRM_WAIT_S", "1.5"))       # wait for the input transcript to land
DRAFT_TTL_S = float(os.getenv("DRAFT_TTL_S", "180"))

# Mock systems of record
ACK_DELAY_S = float(os.getenv("ACK_DELAY_S", "6"))               # vendor desk / radiologist acknowledgement
ANNOUNCE_ACK = _flag("ANNOUNCE_ACK", "1")                        # agent speaks the acknowledgement

# Tool behaviour on the Live API
TOOL_BEHAVIOR = os.getenv("TOOL_BEHAVIOR", "blocking").lower()   # blocking | unset
SLOW_SEARCH_MS = int(os.getenv("SLOW_SEARCH_MS", "0"))           # >0 simulates a slow connector; search becomes NON_BLOCKING

# Live session options (off by default so the first run has the fewest moving parts)
TRANSCRIBE_VOCAB = _flag("TRANSCRIBE_VOCAB")
SESSION_RESUMPTION = _flag("SESSION_RESUMPTION")
# How a text turn (typed text, a system event, a Confirm tap) is sent while push-to-talk has server VAD off.
#   plain:   realtime text input on its own.
#   silence: inside activityStart / activityEnd together with 200 ms of silent audio. The Live API rejects a
#            marked turn that carries no audio (error 1007), so text alone must never be wrapped.
# python -m server.probe_text tries both against the real model and says which one gets a reply.
TEXT_TURN = os.getenv("TEXT_TURN", "plain").strip().lower()
VOICE = os.getenv("SCANSAATHI_VOICE", "")
VAD_SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", "500"))

# Guards for a public demo link: every live session spends credits.
ACCESS_CODE = os.getenv("ACCESS_CODE", "").strip()                # if set, the page URL must carry ?k=<code>
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "4"))                # concurrent live sessions
MAX_SESSION_S = float(os.getenv("MAX_SESSION_S", "900"))          # one session is cut off after this long

# Cost model: US$ per 1M tokens (Gemini API list price, Dec 2026) and exchange rate
PRICE = {
    "audio_in": float(os.getenv("PRICE_AUDIO_IN", "3.0")),
    "audio_out": float(os.getenv("PRICE_AUDIO_OUT", "12.0")),
    "text_in": float(os.getenv("PRICE_TEXT_IN", "0.75")),
    "text_out": float(os.getenv("PRICE_TEXT_OUT", "4.5")),
}
FX_INR = float(os.getenv("FX_INR_PER_USD", "92.4"))  # rupees per US dollar, for the cost display

VOCAB = [
    "Saathi", "ScanSaathi", "triphasic", "CECT", "CT KUB", "HRCT", "CTPA", "portal venous", "arterial phase",
    "creatinine", "eGFR", "iohexol", "contrast", "cannula", "extravasation", "STAT", "worklist",
    "E-3207", "E-1104", "E-2051", "E-4410", "E-0933", "Aster", "gantry", "chiller", "confirm",
]


def backend() -> str:
    ent = os.getenv("GOOGLE_GENAI_USE_ENTERPRISE", os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "")).strip().lower()
    if ent in ("1", "true"):
        return f"Agent Platform ({os.getenv('GOOGLE_CLOUD_PROJECT', '?')}, {os.getenv('GOOGLE_CLOUD_LOCATION', '?')})"
    return "AI Studio API key"
