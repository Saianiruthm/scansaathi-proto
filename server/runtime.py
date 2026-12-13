"""Per-connection runtime state: UI event queue, what the tech said, open drafts, usage."""
import asyncio
import time

from . import config
from .heard import spoken_decision


class SessionRT:
    def __init__(self, sid: str, loop: asyncio.AbstractEventLoop | None = None, mode: str = "ptt"):
        self.sid, self.loop, self.mode = sid, loop, mode
        self.ui: asyncio.Queue = asyncio.Queue()
        self.user_text: list[tuple[float, str]] = []     # (when the tech started saying it, what was heard)
        self._partial: list[str] = []                    # fragments of the utterance still being transcribed
        self._partial_ts: float | None = None
        self._ptt_started: float | None = None
        self._flushed: str = ""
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

    def mark_ptt_start(self):
        """The tech pressed push-to-talk. Whatever is still open from the last utterance is complete."""
        self._flush_partial()
        self._ptt_started = time.time()

    def add_user_text(self, text: str, final: bool = True, typed: bool = False):
        """Record what the tech said. An utterance is stamped with the moment the tech started it, not the moment
        its transcript landed: the transcript of the sentence that asked for a draft can arrive after the draft
        exists, and it must not count as a confirmation of that draft."""
        if not text:
            return
        now = time.time()
        if typed:
            self.user_text.append((now, text))
            return
        if final and not self._partial and self._flushed and _same(text, self._flushed):
            self._flushed = ""              # the whole-utterance transcript of something already recorded
            return
        if self._partial_ts is None:
            self._partial_ts, self._ptt_started = (self._ptt_started or now), None
        if final:
            self.user_text.append((self._partial_ts, text))
            self._partial, self._partial_ts, self._flushed = [], None, ""
        else:
            self._partial.append(text)

    def _flush_partial(self):
        if self._partial:
            text = "".join(self._partial)
            self.user_text.append((self._partial_ts, text))
            self._flushed = text
        self._partial, self._partial_ts = [], None

    def heard_since(self, since: float) -> str:
        parts = [t for ts, t in self.user_text if ts >= since]
        if self._partial and self._partial_ts is not None and self._partial_ts >= since:
            parts.append("".join(self._partial))
        return " ".join(parts).strip()

    def mark_turn_end(self):
        """Called on turn_complete or interrupted: any read-back in progress has now been heard."""
        now = time.time()
        self._flush_partial()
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
        return spoken_decision(self.heard_for(draft))

    def heard_for(self, draft: dict) -> str:
        """What the tech said that can count for this draft."""
        since = draft["created"] if self.mode == "ptt" else draft.get("readback_done")
        return "" if since is None else self.heard_since(since)

    def cost(self) -> dict:
        u, p = self.usage, config.PRICE
        usd = (u["audio_in"] * p["audio_in"] + u["audio_out"] * p["audio_out"] + u["text_in"] * p["text_in"] + u["text_out"] * p["text_out"]) / 1e6
        return {"usd": round(usd, 6), "inr": round(usd * config.FX_INR, 2)}


def _same(a: str, b: str) -> bool:
    a, b = ("".join(c for c in x.lower() if c.isalnum()) for x in (a, b))
    return bool(a) and (a == b or a.startswith(b) or b.startswith(a))


SESSIONS: dict[str, SessionRT] = {}


def get(sid: str) -> SessionRT:
    if sid not in SESSIONS:
        SESSIONS[sid] = SessionRT(sid)
    return SESSIONS[sid]
