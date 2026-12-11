"""Local retrieval over the SOP corpus: section-level chunks, BM25 with heading boost and a small synonym map.

In production this is a Gemini Enterprise data store behind the same search_knowledge tool contract.
Local BM25 keeps the prototype dependency-free and answers in a few milliseconds.
"""
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache

from . import config

_HEAD = re.compile(r"^##\s+(.*?)\s*\[page\s+(\d+)\]\s*$")
_SEC = re.compile(r"^(\d+(?:\.\d+)*|[A-Z]+-\d+)\s+(.*)$")
_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOP = set("the a an of to in on for and or is are be was with by at as from this that it its if what how when which "
            "do does did can should i we you they he she there their our your about tell me say says said".split())
_SYN = {
    "kidney": ["renal", "egfr", "creatinine"], "renal": ["egfr", "creatinine", "kidney"], "egfr": ["renal", "creatinine"],
    "creatinine": ["egfr", "renal"], "dye": ["contrast"], "pacemaker": ["icd", "implant"], "implant": ["pacemaker"],
    "arcing": ["arc"], "arc": ["arcing"], "stone": ["kub", "ureteric"], "stroke": ["stat", "dwi"], "allergy": ["reaction"],
    "allergic": ["reaction"], "leak": ["extravasation"], "swelling": ["extravasation"], "liver": ["hcc", "triphasic"],
    "urgent": ["stat"], "emergency": ["stat"], "returned": ["incomplete", "rejected"], "rejected": ["returned", "incomplete"],
    "cooling": ["chiller"], "chiller": ["cooling"], "pregnant": ["pregnancy"], "child": ["paediatric"], "kid": ["paediatric"],
    "pediatric": ["paediatric"], "heavy": ["above", "100"], "obese": ["above", "100"], "expired": ["expiry"],
    "sequences": ["sequence"], "phases": ["phase"], "diabetic": ["metformin", "diabetes"], "sugar": ["diabetes", "metformin"],
}


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w


def tokenize(text: str, expand: bool = False) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        parts = [w] + (w.split("-") if "-" in w else [])
        for p in parts:
            if p and p not in _STOP:
                out.append(_stem(p))
                if expand:
                    out.extend(_SYN.get(p, []))
    return out


@dataclass
class Chunk:
    doc_id: str
    title: str
    version: str
    source: str
    section: str
    heading: str
    page: int
    text: str
    informal: bool
    weight: float = 1.0
    kind: str = "SOP or manual"

    def cite(self) -> str:
        sec = f"section {self.section}" if re.match(r"^\d", self.section) else self.section
        return f"{self.title} {self.version}, {sec}, page {self.page}".replace("  ", " ")


def load_corpus(dirpath=None) -> list[Chunk]:
    chunks = []
    for md in sorted((dirpath or config.CORPUS_DIR).glob("*.md")):
        lines = md.read_text(encoding="utf-8").splitlines()
        meta, i = {}, 0
        if lines and lines[0].strip() == "---":
            i = 1
            while i < len(lines) and lines[i].strip() != "---":
                if ":" in lines[i]:
                    k, v = lines[i].split(":", 1)
                    meta[k.strip()] = v.strip()
                i += 1
            i += 1
        cur = None
        for ln in lines[i:]:
            m = _HEAD.match(ln)
            if m:
                head, page = m.group(1), int(m.group(2))
                sm = _SEC.match(head)
                section, heading = (sm.group(1), sm.group(2)) if sm else ("", head)
                src = meta.get("source", "").lower()
                # Authority: an SOP outranks a past ticket, which outranks a chat tip, when scores are close.
                weight, kind = (0.75, "informal tip, lower than an SOP") if "chat" in src else \
                    (0.8, "past ticket, lower than an SOP") if "ticket" in src else (1.0, "SOP or manual")
                cur = Chunk(meta.get("doc_id", md.stem), meta.get("title", md.stem), meta.get("version", ""),
                            meta.get("source", ""), section or heading.split(":")[0], heading, page, "",
                            "chat" in src, weight, kind)
                chunks.append(cur)
            elif cur is not None and ln.strip():
                cur.text = (cur.text + " " + ln.strip()).strip()
    return chunks


class Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.docs = [tokenize(c.heading) * 3 + tokenize(c.title) + tokenize(c.text) for c in chunks]
        self.n = len(chunks)
        self.avg = sum(len(d) for d in self.docs) / max(self.n, 1)
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = []
        for d in self.docs:
            c = {}
            for t in d:
                c[t] = c.get(t, 0) + 1
            self.tf.append(c)

    def search(self, query: str, k: int = 3) -> dict:
        q_core = set(tokenize(query))
        q_all = set(tokenize(query, expand=True))
        scored = []
        for i, c in enumerate(self.chunks):
            tf, dl, s = self.tf[i], len(self.docs[i]), 0.0
            for t in q_all:
                f = tf.get(t, 0)
                if f:
                    w = 1.0 if t in q_core else 0.5
                    s += w * self.idf.get(t, 0) * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * dl / self.avg))
            matched = sum(1 for t in q_all if t in tf)
            s *= c.weight
            if s > 0:
                scored.append((s, matched, i))
        scored.sort(reverse=True)
        top = [(s, m, i) for s, m, i in scored[:k]]
        # Grounding gate: a hit needs two matching terms, or one strong match on a rare term (such as a code).
        if not top or (top[0][1] < 2 and top[0][0] < 4.0):
            return {"found": False, "message": "No supporting SOP found. Say so and offer to escalate. Do not answer from general knowledge."}
        best = top[0][0]
        results = []
        for s, m, i in top:
            if s < 0.45 * best:
                continue
            c = self.chunks[i]
            results.append({"doc": f"{c.title} {c.version}".strip(), "section": c.section, "heading": c.heading, "page": c.page,
                            "text": c.text, "cite_as": c.cite(), "source_system": c.source,
                            "authority": c.kind,
                            "score": round(s, 2)})
        return {"found": True, "results": results, "cite_as": results[0]["cite_as"]}


@lru_cache(maxsize=1)
def index() -> Index:
    return Index(load_corpus())


@lru_cache(maxsize=1)
def error_codes() -> dict:
    data = json.loads((config.DATA_DIR / "error_codes.json").read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def normalise_code(code: str) -> str:
    """'e 3207', 'E3207', '3207', 'E-32-07' -> 'E-3207'."""
    digits = re.sub(r"\D", "", code or "")
    return f"E-{digits.zfill(4)}" if digits else (code or "").strip().upper()


def lookup_error(code: str) -> dict:
    norm = normalise_code(code)
    table = error_codes()
    if norm in table:
        e = table[norm]
        return {"found": True, "code": norm, **e, "cite_as": f"{e['source']['doc']}, section {e['source']['section']}, page {e['source']['page']}"}
    return {"found": False, "code": norm, "message": "Code not in the manual. Ask the tech to read the code again digit by digit.",
            "known_codes": sorted(table)}
