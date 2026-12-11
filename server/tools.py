"""Tool functions the Live model can call. Thin wrappers: the logic sits in calculators, knowledge and actions.

Docstrings are what the model reads, so they say when to call the tool and what the arguments mean.
"""
import asyncio
import time

from google.adk.tools.tool_context import ToolContext

from . import actions, calculators, config, knowledge, runtime
from .store import Store

STORE: Store | None = None  # set by main.create_app


def _rt(tool_context: ToolContext | None) -> runtime.SessionRT:
    sid = "local"
    try:
        sid = tool_context.session.id  # type: ignore[union-attr]
    except Exception:
        pass
    return runtime.get(sid)


def _trace(rt: runtime.SessionRT, name: str, args: dict, result: dict, t0: float):
    ms = round((time.time() - t0) * 1000, 1)
    rt.tool_calls.append({"name": name, "args": args, "ms": ms})
    if STORE:
        STORE.audit(rt.sid, "tool", {"name": name, "args": args, "result": result, "ms": ms})
    rt.push({"type": "tool", "name": name, "args": args, "ms": ms})


def get_worklist_study(tool_context: ToolContext = None) -> dict:
    """Returns the study currently on this room's worklist: worklist number, age, sex, study, protocol_id and the
    referral question. Call it when you need the patient's age or sex, or to check the protocol against the referral.
    Patient names are never returned."""
    t0, rt = time.time(), _rt(tool_context)
    res = actions.current_study()
    _trace(rt, "get_worklist_study", {}, res, t0)
    return res


def calc_contrast(protocol_id: str, weight_kg: float, tool_context: ToolContext = None) -> dict:
    """Computes the contrast volume, injection rate and phase timings for a protocol from the protocol table.
    Always call this for any contrast volume; never compute or recall a volume yourself.

    Args:
        protocol_id: Protocol ID from the Room Card, for example P-ABD-3P.
        weight_kg: Patient weight in kilograms, exactly as the tech said it.
    """
    t0, rt = time.time(), _rt(tool_context)
    res = calculators.contrast_volume(protocol_id, float(weight_kg))
    if res.get("ok") and res.get("contrast"):
        rt.facts["contrast"] = res
        rt.push({"type": "citation", "doc": res["source"]["doc"], "section": res["source"]["section"], "page": res["source"]["page"],
                 "quote": f"{res['protocol']}: {res['basis']} = {res['volume_ml']} mL at {res['rate_ml_per_s']} mL per second."})
    _trace(rt, "calc_contrast", {"protocol_id": protocol_id, "weight_kg": weight_kg}, res, t0)
    return res


def calc_egfr(creatinine_mg_dl: float, tool_context: ToolContext = None) -> dict:
    """Computes eGFR (CKD-EPI 2021) from the creatinine the tech said, using age and sex from the worklist, and returns
    the band and the rule from the Contrast Media SOP. Always call this when a creatinine value is mentioned.

    Args:
        creatinine_mg_dl: Serum creatinine in mg/dL, exactly as the tech said it.
    """
    t0, rt = time.time(), _rt(tool_context)
    study = actions.current_study()
    try:
        egfr = calculators.egfr_ckd_epi_2021(float(creatinine_mg_dl), study["age_years"], study["sex"])
    except ValueError as e:
        res = {"ok": False, "error": str(e)}
        _trace(rt, "calc_egfr", {"creatinine_mg_dl": creatinine_mg_dl}, res, t0)
        return res
    band = calculators.egfr_band(egfr)
    res = {"ok": True, "egfr": egfr, "unit": "mL/min/1.73 m2", "creatinine_mg_dl": float(creatinine_mg_dl),
           "age_years": study["age_years"], "sex": study["sex"], "worklist_no": study["worklist_no"], **band,
           "cite_as": "Contrast Media SOP, section 4.2, page 6"}
    rt.facts["egfr"] = res
    rt.push({"type": "citation", "doc": band["source"]["doc"], "section": band["source"]["section"], "page": band["source"]["page"],
             "quote": f"eGFR {egfr} ({band['band']}): {band['rule']}", "hard_stop": band["hard_stop"]})
    _trace(rt, "calc_egfr", {"creatinine_mg_dl": creatinine_mg_dl}, res, t0)
    return res


async def search_knowledge(query_en: str, tool_context: ToolContext = None) -> dict:
    """Searches the centre's SOPs, protocol book, vendor manual, reporting partner rules, past tickets and chat tips.
    Call it for any question the Room Card does not answer. Answer only from what it returns and name the source.

    Args:
        query_en: A short search query in English (translate the tech's question), for example
            "pacemaker MRI hard stop" or "stroke MRI minimum sequences".
    """
    t0, rt = time.time(), _rt(tool_context)
    if config.SLOW_SEARCH_MS > 0:  # simulate a slow enterprise connector
        await asyncio.sleep(config.SLOW_SEARCH_MS / 1000)
    res = knowledge.index().search(query_en)
    if res["found"]:
        top = res["results"][0]
        rt.push({"type": "citation", "doc": top["doc"], "section": top["section"], "page": top["page"], "heading": top["heading"],
                 "quote": top["text"][:260], "system": top["source_system"], "others": [r["cite_as"] for r in res["results"][1:]]})
    else:
        rt.push({"type": "no_source", "query": query_en})
    _trace(rt, "search_knowledge", {"query_en": query_en}, {"found": res["found"], "cite_as": res.get("cite_as")}, t0)
    return res


def lookup_error_code(code: str, tool_context: ToolContext = None) -> dict:
    """Looks up a scanner error code in the vendor manual and returns its meaning, the operator steps and when the
    scanner counts as down. Call it whenever the tech reads out an error code.

    Args:
        code: The code as heard, for example "E-3207" or "3207".
    """
    t0, rt = time.time(), _rt(tool_context)
    res = knowledge.lookup_error(code)
    if res["found"]:
        rt.push({"type": "citation", "doc": res["source"]["doc"], "section": res["source"]["section"], "page": res["source"]["page"],
                 "heading": f"{res['code']} {res['title']}", "quote": res["operator_steps"], "system": "SharePoint / Vendor manuals"})
    _trace(rt, "lookup_error_code", {"code": code}, {"found": res["found"], "code": res["code"]}, t0)
    return res


def check_stock(item: str, tool_context: ToolContext = None) -> dict:
    """Returns the on-hand count and minimum stock for an inventory item in this room.

    Args:
        item: Item name in English, for example "iohexol" or "injector syringe". Empty string lists everything.
    """
    t0, rt = time.time(), _rt(tool_context)
    rows = STORE.find_stock(item) if STORE else []
    res = {"found": bool(rows), "items": [{**r, "below_minimum": r["qty"] < r["min_qty"]} for r in rows]}
    _trace(rt, "check_stock", {"item": item}, res, t0)
    return res


def prepare_action(action_type: str, details: str = "", error_code: str = "", scanner_down: str = "", patient_on_table: str = "",
                   item: str = "", quantity: int = 0, tool_context: ToolContext = None) -> dict:
    """Drafts an action for read-back. Writes nothing. Returns a draft_id and the read_back text, or says what is missing.

    Args:
        action_type: One of fault_ticket, contrast_approval, stat_flag, incident_log, stock_update.
        details: One English sentence with the reason or what happened.
        error_code: For fault_ticket: the scanner error code.
        scanner_down: For fault_ticket: "yes" or "no". Leave empty if the tech has not said.
        patient_on_table: For fault_ticket: "yes" or "no". Leave empty if the tech has not said.
        item: For stock_update: the stock item.
        quantity: For stock_update: how many were used.
    """
    t0, rt = time.time(), _rt(tool_context)
    args = {"action_type": action_type, "details": details, "error_code": error_code, "scanner_down": scanner_down,
            "patient_on_table": patient_on_table, "item": item, "quantity": quantity}
    res = actions.prepare(rt, STORE, **args)
    _trace(rt, "prepare_action", {k: v for k, v in args.items() if v not in ("", 0)}, res, t0)
    return res


async def commit_action(draft_id: str, tool_context: ToolContext = None) -> dict:
    """Writes a drafted action to the connected system. Call it only after you read the draft back and the tech said
    yes or confirm. The system checks that a confirmation was really heard and refuses otherwise.

    Args:
        draft_id: The draft_id returned by prepare_action.
    """
    t0, rt = time.time(), _rt(tool_context)
    res = await actions.commit(rt, STORE, draft_id)
    _trace(rt, "commit_action", {"draft_id": draft_id}, res, t0)
    return res


def cancel_action(draft_id: str, tool_context: ToolContext = None) -> dict:
    """Cancels a draft when the tech says no or changes their mind. Nothing is written.

    Args:
        draft_id: The draft_id returned by prepare_action.
    """
    t0, rt = time.time(), _rt(tool_context)
    res = actions.cancel(rt, STORE, draft_id)
    _trace(rt, "cancel_action", {"draft_id": draft_id}, res, t0)
    return res


def escalate_oncall(reason: str, tool_context: ToolContext = None) -> dict:
    """Pages the on-call radiologist. Use it for a hard stop, or when no SOP covers the question, after the tech agrees.

    Args:
        reason: One English sentence saying why, including the worklist number if it is about a patient.
    """
    t0, rt = time.time(), _rt(tool_context)
    res = actions.escalate(rt, STORE, reason)
    _trace(rt, "escalate_oncall", {"reason": reason}, res, t0)
    return res


ALL = [get_worklist_study, calc_contrast, calc_egfr, search_knowledge, lookup_error_code, check_stock,
       prepare_action, commit_action, cancel_action, escalate_oncall]
