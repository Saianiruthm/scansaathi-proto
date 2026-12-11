"""Deterministic calculators. The model never does this arithmetic itself."""
import json
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def protocols() -> dict:
    data = json.loads((config.DATA_DIR / "protocols.json").read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def egfr_ckd_epi_2021(creatinine_mg_dl: float, age_years: float, sex: str) -> int:
    """CKD-EPI 2021 creatinine equation (race-free). Returns mL/min/1.73 m2, rounded."""
    s = (sex or "").strip().lower()
    if s in ("f", "female", "woman"):
        female = True
    elif s in ("m", "male", "man"):
        female = False
    else:
        raise ValueError("sex must be male or female")
    if not 0.2 <= creatinine_mg_dl <= 15:
        raise ValueError("creatinine out of range (0.2 to 15 mg/dL): ask the tech to repeat the value")
    if age_years < 18:
        raise ValueError("patient below 18 years: this equation does not apply, escalate to the radiologist")
    if age_years > 110:
        raise ValueError("age out of range")
    kappa = 0.7 if female else 0.9
    alpha = -0.241 if female else -0.302
    r = creatinine_mg_dl / kappa
    egfr = 142 * min(r, 1) ** alpha * max(r, 1) ** -1.200 * 0.9938 ** age_years * (1.012 if female else 1.0)
    return int(round(egfr))


def egfr_band(egfr: int) -> dict:
    """Band and rule from Contrast Media SOP v3 section 4.2 (synthetic demo SOP)."""
    src = {"doc": "Contrast Media SOP v3", "section": "4.2", "page": 6}
    if egfr >= 45:
        return {"band": "45 or above", "rule": "Proceed with contrast as per protocol.", "hard_stop": False, "source": src}
    if egfr >= 30:
        return {"band": "30 to 44", "rule": "IV contrast only with radiologist approval. Raise a contrast approval request and wait.",
                "hard_stop": True, "next_action": "contrast_approval", "source": src}
    return {"band": "below 30", "rule": "Do not give IV contrast. Escalate to the on-call radiologist.",
            "hard_stop": True, "next_action": "escalate_oncall", "source": src}


def contrast_volume(protocol_id: str, weight_kg: float) -> dict:
    pid = (protocol_id or "").strip().upper()
    table = protocols()
    if pid not in table:
        return {"ok": False, "error": f"unknown protocol_id {protocol_id!r}", "valid_protocol_ids": sorted(table)}
    p = table[pid]
    out = {"ok": True, "protocol_id": pid, "protocol": p["name"], "source": p["source"]}
    if p["mode"] == "none":
        out.update(contrast=False, message="This protocol uses no IV contrast.")
        return out
    if p["mode"] == "fixed":
        out.update(contrast=p["contrast"], volume_ml=p["fixed_ml"], rate_ml_per_s=p["rate_ml_s"], phases_s=p["phases_s"],
                   basis=f"fixed volume {p['fixed_ml']} mL", capped=False)
        return out
    if not 30 <= weight_kg <= 250:
        return {"ok": False, "error": "weight out of range (30 to 250 kg): ask the tech to repeat the weight"}
    raw = p["ml_per_kg"] * weight_kg
    vol = min(raw, p["max_ml"])
    out.update(contrast=p["contrast"], volume_ml=int(round(vol)), rate_ml_per_s=p["rate_ml_s"], phases_s=p["phases_s"],
               basis=f"{p['ml_per_kg']} mL per kg x {weight_kg:g} kg", capped=raw > p["max_ml"], max_ml=p["max_ml"])
    if out["capped"]:
        out["note"] = f"Capped at the protocol maximum of {p['max_ml']} mL. Inform the radiologist that the capped volume was used."
    return out
