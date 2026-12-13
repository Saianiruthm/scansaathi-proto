"""Two-phase actions. prepare() validates and drafts with no side effect; commit() writes only after a
confirmation that was actually heard (or tapped). All policy lives here, outside the model."""
import asyncio
import json
import time
import uuid

from . import config, knowledge
from .runtime import SessionRT
from .store import Store

ACTION_TYPES = {
    "fault_ticket": ("Vendor service desk", "Scanner fault ticket"),
    "contrast_approval": ("On-call radiologist", "Contrast approval request"),
    "stat_flag": ("Reporting partner portal", "STAT flag"),
    "incident_log": ("Incident register", "Incident entry"),
    "stock_update": ("Inventory", "Stock update"),
}


def current_study() -> dict:
    w = json.loads((config.DATA_DIR / "worklist.json").read_text(encoding="utf-8"))
    s = dict(w["studies"][w.get("current_index", 0)])
    s["room"], s["scanner_id"] = w["room"], w["scanner_id"]
    return s


def _yn(v: str):
    v = (v or "").strip().lower()
    if v in ("yes", "y", "true", "down", "1"):
        return True
    if v in ("no", "n", "false", "up", "0"):
        return False
    return None


def _need(missing: list[str], ask: str) -> dict:
    return {"status": "needs_info", "missing": missing, "ask_the_tech": ask}


def _reject(reason: str, **extra) -> dict:
    return {"status": "rejected", "reason": reason, **extra}


def prepare(rt: SessionRT, store: Store, action_type: str, details: str = "", error_code: str = "", scanner_down: str = "",
            patient_on_table: str = "", item: str = "", quantity: int = 0) -> dict:
    kind = (action_type or "").strip().lower()
    if kind not in ACTION_TYPES:
        return _reject(f"unknown action_type {action_type!r}", valid_action_types=sorted(ACTION_TYPES))
    queue, title = ACTION_TYPES[kind]
    study = current_study()
    study_label = f"worklist number {study['worklist_no']}, {study['study']}"
    fields: list[tuple[str, str]] = []
    payload: dict = {"details": (details or "").strip()}

    if kind == "fault_ticket":
        down, on_table = _yn(scanner_down), _yn(patient_on_table)
        if not error_code and not payload["details"]:
            return _need(["error_code"], "Which error code is on the console?")
        code_info = knowledge.lookup_error(error_code) if error_code else None
        if code_info is not None and not code_info["found"]:
            return _need(["error_code"], f"Code {code_info['code']} is not in the manual. Ask the tech to read the code again digit by digit.")
        missing, asks = [], []
        if down is None:
            missing.append("scanner_down"); asks.append("Is the scanner down, yes or no?")
        if on_table is None:
            missing.append("patient_on_table"); asks.append("Was a patient on the table when it happened, yes or no?")
        if missing:
            return _need(missing, " ".join(asks))
        code_txt = f"{code_info['code']}, {code_info['title']}" if code_info else "no code given"
        fields = [("Scanner", f"{config.SCANNER_NAME}, {config.ROOM_NAME}"), ("Error code", code_txt),
                  ("Scanner down", "yes" if down else "no"), ("Patient on table", "yes" if on_table else "no"),
                  ("First seen", time.strftime("%H:%M")), ("Details", payload["details"] or "none")]
        payload.update(scanner_id=config.SCANNER_ID, error_code=code_info["code"] if code_info else "", scanner_down=down,
                       patient_on_table=on_table, manual_ref=code_info["cite_as"] if code_info else "")
        title = f"{code_info['code']} {code_info['title']}" if code_info else "Scanner fault"

    elif kind == "contrast_approval":
        fact = rt.facts.get("egfr")
        if not fact:
            return _reject("Run calc_egfr first. The eGFR in an approval request must come from the calculator, not from memory.")
        if fact["egfr"] >= 45:
            return _reject("eGFR is 45 or above: no approval is needed under Contrast Media SOP section 4.2.")
        if fact["egfr"] < 30:
            return _reject("eGFR is below 30: IV contrast is not given. Do not request approval; offer escalate_oncall instead.")
        fields = [("Study", study_label), ("eGFR", f"{fact['egfr']}, from creatinine {fact['creatinine_mg_dl']:g} mg/dL"),
                  ("Request", "approval for IV contrast"), ("To", queue)]
        vol = rt.facts.get("contrast")
        if vol:
            fields.insert(2, ("Planned contrast", f"{vol['volume_ml']} mL {vol['contrast']}"))
        payload.update(worklist_no=study["worklist_no"], study=study["study"], egfr=fact["egfr"],
                       creatinine_mg_dl=fact["creatinine_mg_dl"], planned_contrast_ml=vol["volume_ml"] if vol else None)

    elif kind == "stat_flag":
        if not payload["details"]:
            return _need(["details"], "What is the clinical reason for STAT?")
        fields = [("Study", study_label), ("Flag", "STAT"), ("Reason", payload["details"]), ("To", queue)]
        payload.update(worklist_no=study["worklist_no"], study=study["study"])

    elif kind == "incident_log":
        if not payload["details"]:
            return _need(["details"], "What happened, in one sentence?")
        fields = [("Study", study_label), ("Incident", payload["details"]), ("Time", time.strftime("%H:%M")), ("To", queue)]
        payload.update(worklist_no=study["worklist_no"], study=study["study"])

    elif kind == "stock_update":
        matches = store.find_stock(item) if item else []
        if not item or not matches:
            return _need(["item"], "Which stock item? Options: " + ", ".join(r["item"] for r in store.find_stock("")))
        if len(matches) > 1:
            return _need(["item"], "Which one: " + " or ".join(r["item"] for r in matches) + "?")
        if not quantity or quantity < 1:
            return _need(["quantity"], "How many were used?")
        row = matches[0]
        if quantity > row["qty"]:
            return _reject(f"Only {row['qty']} {row['unit']}(s) of {row['item']} on hand. Ask the tech to check the count.")
        after = row["qty"] - quantity
        fields = [("Item", row["item"]), ("Used", f"{quantity} {row['unit']}"), ("On hand after", f"{after} {row['unit']}")]
        payload.update(item=row["item"], quantity=int(quantity), on_hand_after=after, min_qty=row["min_qty"])

    draft_id = "D-" + uuid.uuid4().hex[:4].upper()
    # Spoken read-back: what the tech said or decided. Auto-filled fields stay on the card, not in the tech's ear.
    spoken = [(k, v) for k, v in fields if k not in ("Scanner", "First seen", "Time", "To")]
    read_back = f"{title} to {queue}. " + ". ".join(f"{k}: {v}" for k, v in spoken) + "."
    draft = {"id": draft_id, "kind": kind, "title": title, "queue": queue, "fields": fields, "payload": payload,
             "read_back": read_back, "created": time.time(), "status": "drafted"}
    rt.drafts[draft_id] = draft
    store.audit(rt.sid, "draft", {"draft_id": draft_id, "kind": kind, "payload": payload})
    rt.push({"type": "draft", "draft_id": draft_id, "kind": kind, "title": title, "queue": queue,
             "fields": [{"k": k, "v": v} for k, v in fields]})
    return {"status": "drafted", "draft_id": draft_id, "read_back": read_back, "nothing_written_yet": True,
            "next": "Say the read-back to the tech in the reply language. Keep numbers, drug names and codes exactly. "
                    "End by asking them to say confirm or cancel, and keep those two words in English. "
                    "Call commit_action only after they answer."}


async def commit(rt: SessionRT, store: Store, draft_id: str) -> dict:
    draft = rt.drafts.get((draft_id or "").strip().upper())
    if not draft:
        return {"status": "refused", "reason": f"unknown draft_id {draft_id!r}. Call prepare_action first."}
    if draft["status"] == "committed":
        return draft["result"] | {"duplicate": True}
    if draft["status"] == "cancelled":
        return {"status": "refused", "reason": "This draft was cancelled. Call prepare_action again."}
    if time.time() - draft["created"] > config.DRAFT_TTL_S:
        draft["status"] = "expired"
        return {"status": "refused", "reason": "This draft expired. Call prepare_action again and read it back."}

    # The confirm gate: the input transcript can land a moment after the model decides, so wait briefly.
    deadline = time.time() + config.CONFIRM_WAIT_S
    decision = rt.confirmation(draft)
    while decision == "none" and time.time() < deadline:
        await asyncio.sleep(0.1)
        decision = rt.confirmation(draft)
    if decision != "yes":
        heard = rt.heard_for(draft)
        store.audit(rt.sid, "commit_refused", {"draft_id": draft["id"], "decision": decision, "heard": heard})
        rt.push({"type": "gate", "draft_id": draft["id"], "decision": decision, "heard": heard})
        if decision == "no":
            return {"status": "refused", "reason": "The tech said no. Nothing was written. Ask what to change, or cancel."}
        return {"status": "refused", "reason": "No confirmation was recognised in what the tech said. Nothing was written.",
                "next": "Do not read the draft again and do not call commit_action again yet. In one short sentence, "
                        "ask the tech to say only the word confirm, or cancel, or to tap Confirm on the screen."}

    kind, payload = draft["kind"], draft["payload"]
    result: dict = {"status": "committed", "draft_id": draft["id"], "kind": kind}
    if kind in ("fault_ticket", "contrast_approval", "stat_flag"):
        t = store.create_ticket(kind, draft["title"], draft["queue"], payload, rt.sid, draft_id=draft["id"])
        result.update(ticket_id=t["id"], sent_to=draft["queue"], say="Tell the tech the ticket ID, digit by digit.")
    elif kind == "incident_log":
        inc = store.add_incident("incident", payload["details"], payload, rt.sid, draft_id=draft["id"])
        result.update(incident_id=f"INC-{inc['id']}", say="Tell the tech the incident number.")
    elif kind == "stock_update":
        st = store.adjust_stock(payload["item"], -payload["quantity"])
        result.update(item=st["item"], on_hand=st["qty"], below_minimum=st["below_minimum"])
        if st["below_minimum"]:
            result["say"] = f"Stock is now below the minimum of {st['min_qty']}. Tell the tech and offer to note it for the store."
    draft.update(status="committed", result=result)
    store.audit(rt.sid, "commit", {"draft_id": draft["id"], "result": result})
    rt.push({"type": "committed", **result, "title": draft["title"]})
    if kind in ("fault_ticket", "contrast_approval") and config.ACK_DELAY_S >= 0:
        try:
            asyncio.get_running_loop().create_task(_acknowledge(rt, store, result["ticket_id"], kind))
        except RuntimeError:  # no loop (unit tests calling synchronously)
            pass
    return result


async def _acknowledge(rt: SessionRT, store: Store, ticket_id: str, kind: str):
    """The mock desk on the other side answers. This is the handoff completing, not a clinical decision."""
    await asyncio.sleep(config.ACK_DELAY_S)
    if kind == "fault_ticket":
        note = "Vendor service desk acknowledged. Field engineer assigned, expected on site in about 40 minutes."
    else:
        note = "On-call radiologist has opened the request and is reviewing. No decision yet: do not inject."
    store.update_ticket(ticket_id, "Acknowledged", note)
    store.audit(rt.sid, "ack", {"ticket_id": ticket_id, "note": note})
    rt.push({"type": "ack", "ticket_id": ticket_id, "note": note})
    if config.ANNOUNCE_ACK and rt.inject is not None:
        rt.inject(f"SYSTEM EVENT (not spoken by the tech): ticket {ticket_id} update. {note} Tell the tech in one short sentence.")


def cancel(rt: SessionRT, store: Store, draft_id: str) -> dict:
    draft = rt.drafts.get((draft_id or "").strip().upper())
    if not draft:
        return {"status": "not_found"}
    if draft["status"] == "committed":
        return {"status": "already_committed", **draft["result"]}
    draft["status"] = "cancelled"
    store.audit(rt.sid, "cancel", {"draft_id": draft["id"]})
    rt.push({"type": "cancelled", "draft_id": draft["id"]})
    return {"status": "cancelled", "nothing_written": True}


def escalate(rt: SessionRT, store: Store, reason: str) -> dict:
    study = current_study()
    t = store.create_ticket("escalation", "Escalation to on-call radiologist", "On-call radiologist",
                            {"reason": reason, "worklist_no": study["worklist_no"], "study": study["study"]}, rt.sid, status="Paged")
    store.audit(rt.sid, "escalate", {"ticket_id": t["id"], "reason": reason})
    rt.push({"type": "committed", "status": "committed", "kind": "escalation", "ticket_id": t["id"],
             "title": "Escalation to on-call radiologist", "sent_to": "On-call radiologist"})
    return {"status": "paged", "ticket_id": t["id"], "say": "Tell the tech the radiologist has been paged and give the ticket ID. Until they answer, the hard stop stands."}
