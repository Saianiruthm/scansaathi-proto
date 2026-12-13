"""Unit tests for the parts that must never be wrong: calculators, grounding gate, confirm gate, idempotent commits."""
import asyncio
import time

import pytest

from server import actions, calculators, config, heard, knowledge, runtime
from server.store import Store


@pytest.fixture()
def store():
    return Store(":memory:")


@pytest.fixture()
def rt():
    return runtime.SessionRT("t1", loop=None, mode="ptt")


def _drain(rt):
    out = []
    while not rt.ui.empty():
        out.append(rt.ui.get_nowait())
    return out


def test_egfr_matches_deck_example():
    assert calculators.egfr_ckd_epi_2021(1.8, 58, "male") == 43
    assert calculators.egfr_band(43)["next_action"] == "contrast_approval"
    assert calculators.egfr_band(27)["next_action"] == "escalate_oncall"
    assert calculators.egfr_band(60)["hard_stop"] is False


def test_egfr_rejects_bad_input():
    with pytest.raises(ValueError):
        calculators.egfr_ckd_epi_2021(18, 58, "male")      # misheard 1.8 as 18
    with pytest.raises(ValueError):
        calculators.egfr_ckd_epi_2021(1.0, 9, "female")    # paediatric


def test_contrast_volume():
    r = calculators.contrast_volume("p-abd-3p", 62)
    assert r["volume_ml"] == 93 and r["rate_ml_per_s"] == 3.5 and r["phases_s"]["late arterial"] == 35
    assert calculators.contrast_volume("P-ABD-3P", 110)["volume_ml"] == 120      # capped
    assert calculators.contrast_volume("P-ABD-3P", 110)["capped"] is True
    assert calculators.contrast_volume("P-KUB", 70)["contrast"] is False
    assert calculators.contrast_volume("P-CTPA", 70)["volume_ml"] == 60
    assert calculators.contrast_volume("P-ABD-3P", 620)["ok"] is False             # misheard weight
    assert calculators.contrast_volume("P-NOPE", 62)["ok"] is False


@pytest.mark.parametrize("query,expect", [
    ("eGFR threshold for contrast radiologist approval", "4.2"),
    ("pacemaker MRI hard stop", "3.1"),
    ("stroke MRI minimum sequences", "3.1"),
    ("contrast reaction immediate steps", "5.1"),
    ("liver lesion which protocol triphasic", "1.2"),
    ("extravasation swelling at injection site", "5.3"),
])
def test_search_finds_the_right_section(query, expect):
    res = knowledge.index().search(query)
    assert res["found"], query
    assert res["results"][0]["section"] == expect, (query, res["results"][0]["cite_as"])


def test_search_refuses_when_no_sop_supports_it():
    for q in ("cricket score today", "how to bake bread", "best phone under 20000"):
        assert knowledge.index().search(q)["found"] is False, q


def test_error_code_lookup_normalises_what_was_heard():
    for heard in ("E-3207", "e 3207", "3207", "E3207"):
        assert knowledge.lookup_error(heard)["code"] == "E-3207"
    assert knowledge.lookup_error("E-9999")["found"] is False


@pytest.mark.parametrize("said,expect", [
    ("confirm", "yes"), ("Aama, confirm.", "yes"), ("haan bhej do", "yes"), ("சரி", "yes"), ("हाँ", "yes"),
    ("no wait", "no"), ("venda, cancel", "no"), ("नहीं", "no"), ("confirm... no wait", "no"), ("no. ok confirm", "yes"),
    ("creatinine 1.8 irukku", "none"), ("", "none"),
])
def test_spoken_decision(said, expect):
    assert runtime.spoken_decision(said) == expect


@pytest.mark.parametrize("said", [
    "கன்பார்ம்.", "கன்பார்ம் பண்ணு.", "கன்ஃபார்ம்", "கன்பர்ம்", "ஆமா கன்பார்ம்",                  # Tamil script
    "कन्फर्म", "कंफर्म कर दो", "कन्फ़र्म", "कनफर्म कीजिए", "हाँ जी कन्फर्म करो",                          # Devanagari
    "ಕನ್ಫರ್ಮ್", "ಕನ್ಫರ್ಮ್ ಮಾಡಿ", "ಕಂಫರ್ಮ್",                                                    # Kannada
    "కన్ఫర్మ్", "কনফার্ম", "કન્ફર્મ", "ਕਨਫ਼ਰਮ",                                                # no entry of their own
])
def test_confirm_is_recognised_in_whatever_script_the_transcriber_writes(said):
    assert heard.spoken_decision(said) == "yes"


@pytest.mark.parametrize("said", ["கேன்சல்", "கேன்ஸல் பண்ணு", "कैंसल", "कैन्सिल कर दो", "ಕ್ಯಾನ್ಸಲ್", "క్యాన్సిల్"])
def test_cancel_is_recognised_in_whatever_script(said):
    assert heard.spoken_decision(said) == "no"


@pytest.mark.parametrize("said", [
    "கன்சோல்", "कंसोल", "console", "கம்பெனி", "कंपनी", "காண்ட்ராஸ்ட்", "சாரி",      # sound-alikes
    "கன்பார்ம் பண்ணலாமா", "confirm-aa?", "did you confirm the creatinine",       # questions about confirming
    "confirm, creatinine 2.1", "confirm cheyyoddu", "కన్ఫర్మ్ చేయొద్దు",            # unknown words after the command
])
def test_gate_stays_shut_on_sound_alikes_and_on_unknown_words_after_confirm(said):
    assert heard.spoken_decision(said) == "none"


@pytest.mark.parametrize("said", [
    "don't confirm", "do not send it", "mat confirm karo", "confirm mat karo", "मत कन्फर्म करो", "confirm nahi",
    "not ok", "கன்பார்ம் பண்ணாதே", "confirm pannaadhe", "ok wait",
])
def test_negation_before_or_after_the_command_is_a_no(said):
    assert heard.spoken_decision(said) == "no"


def test_romanize_folds_the_indic_scripts_to_the_same_letters():
    assert {heard.romanize(w) for w in ("कन्फर्म", "ಕನ್ಫರ್ಮ್", "కన్ఫర్మ్", "કન્ફર્મ")} == {"kanpharm"}
    assert heard.romanize("கன்பார்ம்") == "kanparm" and heard.romanize("ಕ್ಯಾನ್ಸಲ್") == "kyansal"
    assert heard.tokens("கன்பார்ம் பண்ணு. 1.8, don't") == ["கன்பார்ம்", "பண்ணு", "1", "8", "don't"]


def test_utterance_is_stamped_when_it_started_not_when_its_transcript_landed(rt, store, monkeypatch):
    """The tech says "aama, raise it"; the draft is made; the transcript of that sentence lands afterwards.
    It must not confirm the draft it asked for."""
    monkeypatch.setattr(config, "CONFIRM_WAIT_S", 0.1)
    monkeypatch.setattr(config, "ACK_DELAY_S", -1)
    rt.mark_ptt_start()
    rt.add_user_text("aa", final=False)
    time.sleep(0.02)
    d = _draft_fault(rt, store)
    rt.add_user_text("ma", final=False)
    rt.add_user_text("Aama.", final=True)
    assert rt.heard_for(rt.drafts[d["draft_id"]]) == ""
    assert asyncio.run(actions.commit(rt, store, d["draft_id"]))["status"] == "refused"
    # no fragments at all before the draft: the push-to-talk press still dates the utterance
    rt.mark_ptt_start()
    time.sleep(0.02)
    d2 = _draft_fault(rt, store)
    rt.add_user_text("ok", final=True)
    assert asyncio.run(actions.commit(rt, store, d2["draft_id"]))["status"] == "refused"
    # a press after the read-back counts, fragments or not
    time.sleep(0.02)
    rt.mark_ptt_start()
    rt.add_user_text("கன்", final=False)
    rt.add_user_text("பார்ம்", final=False)
    assert rt.confirmation(rt.drafts[d2["draft_id"]]) == "yes"          # fragments join into one word
    rt.add_user_text("கன்பார்ம்.", final=True)
    assert rt.heard_for(rt.drafts[d2["draft_id"]]) == "கன்பார்ம்."
    assert asyncio.run(actions.commit(rt, store, d2["draft_id"]))["status"] == "committed"


def test_unfinished_transcript_is_kept_once(rt):
    t0 = time.time()
    rt.add_user_text("wait ", final=False)
    rt.add_user_text("a minute", final=False)
    rt.mark_turn_end()                                   # the agent's turn ended before a whole-utterance transcript
    rt.add_user_text("Wait a minute.", final=True)       # which then lands late
    assert [t for _, t in rt.user_text] == ["wait a minute"] and rt.heard_since(t0) == "wait a minute"
    rt.add_user_text("confirm", typed=True)
    assert runtime.spoken_decision(rt.heard_since(t0)) == "yes"


def test_refusal_tells_the_agent_not_to_read_the_draft_again(rt, store, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_WAIT_S", 0.1)
    d = _draft_fault(rt, store)
    time.sleep(0.02)
    rt.add_user_text("confirm cheyyoddu", typed=True)
    res = asyncio.run(actions.commit(rt, store, d["draft_id"]))
    assert res["status"] == "refused" and "Do not read the draft again" in res["next"]
    gate = [m for m in _drain(rt) if m["type"] == "gate"][-1]
    assert gate["decision"] == "none" and gate["heard"] == "confirm cheyyoddu"
    assert "confirm or cancel" in d["next"]


def _draft_fault(rt, store):
    return actions.prepare(rt, store, "fault_ticket", details="Returned after warm-up", error_code="3207",
                           scanner_down="yes", patient_on_table="no")


def test_prepare_asks_for_missing_slots_and_writes_nothing(rt, store):
    res = actions.prepare(rt, store, "fault_ticket", error_code="E-3207")
    assert res["status"] == "needs_info" and set(res["missing"]) == {"scanner_down", "patient_on_table"}
    assert actions.prepare(rt, store, "fault_ticket", error_code="E-9999", scanner_down="yes", patient_on_table="no")["status"] == "needs_info"
    d = _draft_fault(rt, store)
    assert d["status"] == "drafted"
    assert store.board()["tickets"] == []
    # spoken read-back carries what the tech said; auto-filled fields are on the card only
    assert "Error code: E-3207" in d["read_back"] and "Scanner down: yes" in d["read_back"] and "Patient on table: no" in d["read_back"]
    assert "First seen" not in d["read_back"] and "Scanner:" not in d["read_back"]
    assert {"Scanner", "First seen"} <= {k for k, _ in rt.drafts[d["draft_id"]]["fields"]}


def test_commit_refused_without_confirmation(rt, store, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_WAIT_S", 0.2)
    d = _draft_fault(rt, store)
    res = asyncio.run(actions.commit(rt, store, d["draft_id"]))
    assert res["status"] == "refused" and store.board()["tickets"] == []
    rt.add_user_text("illa, wait")
    assert asyncio.run(actions.commit(rt, store, d["draft_id"]))["status"] == "refused"


def test_commit_after_spoken_confirm_is_idempotent(rt, store, monkeypatch):
    monkeypatch.setattr(config, "ACK_DELAY_S", -1)
    d = _draft_fault(rt, store)
    rt.add_user_text("Aama, confirm.")
    first = asyncio.run(actions.commit(rt, store, d["draft_id"]))
    again = asyncio.run(actions.commit(rt, store, d["draft_id"]))
    assert first["status"] == "committed" and first["ticket_id"] == "RAD-2291"
    assert again["ticket_id"] == first["ticket_id"] and len(store.board()["tickets"]) == 1
    t = store.board()["tickets"][0]
    assert t["queue"] == "Vendor service desk" and t["payload"]["error_code"] == "E-3207" and t["payload"]["patient_on_table"] is False


def test_open_mic_ignores_speech_before_readback_ends(store, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_WAIT_S", 0.1)
    monkeypatch.setattr(config, "ACK_DELAY_S", -1)
    rt = runtime.SessionRT("t2", loop=None, mode="vad")
    d = _draft_fault(rt, store)
    rt.add_user_text("confirm pannunga")           # the agent's own read-back leaking into the mic
    assert asyncio.run(actions.commit(rt, store, d["draft_id"]))["status"] == "refused"
    rt.mark_turn_end()
    rt.add_user_text("confirm")
    assert asyncio.run(actions.commit(rt, store, d["draft_id"]))["status"] == "committed"


def test_tap_confirm_works_when_transcript_is_missing(rt, store, monkeypatch):
    monkeypatch.setattr(config, "ACK_DELAY_S", -1)
    d = _draft_fault(rt, store)
    rt.tap_confirmed.add(d["draft_id"])
    assert asyncio.run(actions.commit(rt, store, d["draft_id"]))["status"] == "committed"


def test_contrast_approval_needs_a_calculated_egfr_in_band(rt, store):
    assert actions.prepare(rt, store, "contrast_approval")["status"] == "rejected"          # no calc_egfr yet
    rt.facts["egfr"] = {"egfr": 60, "creatinine_mg_dl": 1.1}
    assert actions.prepare(rt, store, "contrast_approval")["status"] == "rejected"          # not needed
    rt.facts["egfr"] = {"egfr": 25, "creatinine_mg_dl": 2.9}
    assert "escalate" in actions.prepare(rt, store, "contrast_approval")["reason"]          # below 30: no approval route
    rt.facts["egfr"] = {"egfr": 43, "creatinine_mg_dl": 1.8}
    d = actions.prepare(rt, store, "contrast_approval", details="Triphasic for liver SOL")
    assert d["status"] == "drafted" and "eGFR: 43" in d["read_back"] and "4471" in d["read_back"]


def test_stock_update_decrements_once_and_flags_minimum(rt, store, monkeypatch):
    monkeypatch.setattr(config, "ACK_DELAY_S", -1)
    assert actions.prepare(rt, store, "stock_update", item="cannula", quantity=1)["status"] == "needs_info"   # 18G or 20G?
    assert actions.prepare(rt, store, "stock_update", item="iohexol", quantity=99)["status"] == "rejected"
    d = actions.prepare(rt, store, "stock_update", item="iohexol", quantity=2)
    rt.add_user_text("yes")
    res = asyncio.run(actions.commit(rt, store, d["draft_id"]))
    asyncio.run(actions.commit(rt, store, d["draft_id"]))
    assert res["on_hand"] == 5 and res["below_minimum"] is True
    assert [s for s in store.board()["stock"] if s["item"].startswith("iohexol")][0]["qty"] == 5


def test_cancel_and_expiry(rt, store, monkeypatch):
    d = _draft_fault(rt, store)
    assert actions.cancel(rt, store, d["draft_id"])["status"] == "cancelled"
    rt.add_user_text("confirm")
    assert asyncio.run(actions.commit(rt, store, d["draft_id"]))["status"] == "refused"
    d2 = _draft_fault(rt, store)
    monkeypatch.setattr(config, "DRAFT_TTL_S", -1)
    assert asyncio.run(actions.commit(rt, store, d2["draft_id"]))["status"] == "refused"
    assert store.board()["tickets"] == []


def test_preflight_stops_on_a_placeholder_project():
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("GOOGLE_")}
    env.update(GOOGLE_GENAI_USE_ENTERPRISE="TRUE", GOOGLE_CLOUD_PROJECT="project-id", GOOGLE_CLOUD_LOCATION="us-central1")
    r = subprocess.run([sys.executable, "-m", "server.preflight"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "[FAIL] GOOGLE_CLOUD_PROJECT" in r.stdout and "gcloud projects list" in r.stdout
    assert "Live session: skipped" in r.stdout          # no network call is attempted with bad settings


def test_env_file_is_read_without_python_dotenv(tmp_path, monkeypatch):
    import sys

    env = tmp_path / ".env"
    env.write_text("# comment\nSCAN_TEST_A=one\nSCAN_TEST_B = 'two'\nSCAN_TEST_C=from-file\n\nnot a setting\n")
    monkeypatch.setitem(sys.modules, "dotenv", None)           # as in a venv where the install failed
    monkeypatch.setenv("SCAN_TEST_C", "already-set")
    monkeypatch.delenv("SCAN_TEST_A", raising=False)
    monkeypatch.delenv("SCAN_TEST_B", raising=False)
    config.load_env_file(env)
    import os
    assert os.environ["SCAN_TEST_A"] == "one" and os.environ["SCAN_TEST_B"] == "two"
    assert os.environ["SCAN_TEST_C"] == "already-set"          # the shell environment wins over the file
    monkeypatch.delenv("SCAN_TEST_A"); monkeypatch.delenv("SCAN_TEST_B")
    config.load_env_file(tmp_path / "missing.env")             # a missing file is not an error


def test_preflight_names_an_old_python_and_missing_packages(capsys):
    from server import preflight

    assert preflight.check_runtime(version=(3, 9, 6), required=["json", "surely_not_installed_pkg"]) is False
    out = capsys.readouterr().out
    assert "[FAIL] Python: 3.9.6" in out and "brew install python@3.13" in out
    assert "[FAIL] packages: missing: surely_not_installed_pkg" in out and "fails until Python is upgraded" in out
    preflight.ok_all = True
    assert preflight.check_runtime() is True                   # this environment is complete
    assert "[OK  ] packages: all installed" in capsys.readouterr().out


def test_preflight_and_config_stay_runnable_on_old_python():
    """They must load on Python 3.9 to report the problem, so no newer syntax and no `X | None` annotations."""
    import ast

    for name in ("preflight.py", "config.py", "__init__.py"):
        src = (config.ROOT / "server" / name).read_text(encoding="utf-8")
        tree = ast.parse(src, feature_version=(3, 9))
        for node in ast.walk(tree):
            ann = getattr(node, "annotation", None) or getattr(node, "returns", None)
            assert not (ann is not None and any(isinstance(n, ast.BinOp) for n in ast.walk(ann))), f"{name}: union annotation"
