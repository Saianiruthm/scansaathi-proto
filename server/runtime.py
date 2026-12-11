"""Per-connection runtime state: UI event queue, what the tech said, open drafts, usage."""
import asyncio
import re
import time

from . import config

# Spoken confirmations in English, Tamil, Hindi and Kannada, in Latin script and native script.
_YES = re.compile(
    r"\b(confirm(ed)?|yes|yeah|yep|ok(ay)?|go ahead|send it|do it|correct|aama+|ama|seri|sari|anuppu|podu|"
    r"haan|han|theek|thik|bhej(o| do)?|kar do|sahi|houdu|avunu)\b"
    r"|ஆமா|ஆமாம்|சரி|அனுப்பு|கன்ஃபார்ம்|कन्फर्म|हाँ|हां|ठीक|भेज|सही|ಹೌದು|ಸರಿ|ಕನ್ಫರ್ಮ್", re.I)
_NO = re.compile(
    r"\b(no|nope|don'?t|do not|cancel|stop|wait|illa|illai|venda(m)?|nahi|nahin|mat|ruk(o)?|beda)\b"
    r"|வேண்டாம்|இல்ல|नहीं|मत|रुक|ಬೇಡ", re.I)


def spoken_decision(text: str) -> str:
    """'yes', 'no' or 'none', by whichever came last in the text."""
    yes = [m.end() for m in _YES.finditer(text or "")]
    no = [m.end() for m in _NO.finditer(text or "")]
    if not yes and not no:
        return "none"
    return "yes" if (yes[-1] if yes else -1) > (no[-1] if no else -1) else "no"


class SessionRT:
    def __init__(self, sid: str, loop: asyncio.AbstractEventLoop | None = None, mode: str = "ptt"):
        self.sid, self.loop, self.mode = sid, loop, mode
        self.ui: asyncio.Queue = asyncio.Queue()
        self.user_text: list[tuple[float, str]] = []
        self.drafts: dict[str, dict] = {}
        self.tap_confirmed: set[str] = set()
        self.facts: dict = {}
        self.live_queue = None
        self.inject = None          # set by the bridge: inject(text) sends a text turn into the live session
        self.ptt_active = False
        self.usage = {"audio_in": 0, "audio_out": 0, "text_in": 0, "text_out": 0, "reports": 0}
        self.created = time.time()
        self.tool_calls: list[dict] = []

    # UI events can be pushed from tool threads as well as from the event loop.
    def push(self, msg: dict):
        if self.loop is None or self.loop.is_closed():
            self.ui.put_nowait(msg)
        else:
            self.loop.call_soon_threadsafe(self.ui.put_nowait, msg)

    def add_user_text(self, text: str):
        if text:
            self.user_text.append((time.time(), text))

    def mark_turn_end(self):
        """Called on turn_complete or interrupted: any read-back in progress has now been heard."""
        now = time.time()
        for d in self.drafts.values():
            if d["status"] == "drafted" and not d.get("readback_done"):
                d["readback_done"] = now

    def confirmation(self, draft: dict) -> str:
        """Did the tech confirm this draft? Checked outside the model, against what was actually heard."""
        if config.CONFIRM_GATE == "off" or draft["id"] in self.tap_confirmed:
            return "yes"
        if config.CONFIRM_GATE == "tap":
            return "none"
        # Push-to-talk: the mic is closed while the agent speaks, so anything heard after the draft is the tech.
        # Open mic: only count speech after the read-back ended, so the agent's own voice cannot confirm.
        since = draft["created"] if self.mode == "ptt" else draft.get("readback_done")
        if since is None:
            return "none"
        said = " ".join(t for ts, t in self.user_text if ts >= since)
        return spoken_decision(said)

    def cost(self) -> dict:
        u, p = self.usage, config.PRICE
        usd = (u["audio_in"] * p["audio_in"] + u["audio_out"] * p["audio_out"] + u["text_in"] * p["text_in"] + u["text_out"] * p["text_out"]) / 1e6
        return {"usd": round(usd, 6), "inr": round(usd * config.FX_INR, 2)}


SESSIONS: dict[str, SessionRT] = {}


def get(sid: str) -> SessionRT:
    if sid not in SESSIONS:
        SESSIONS[sid] = SessionRT(sid)
    return SESSIONS[sid]
