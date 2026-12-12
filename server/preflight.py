"""Terminal check before opening the console: Python, packages, settings, credentials, one real Live API session.

  python -m server.preflight

Prints one line per check. Exit code 0 means the console should connect; 1 means fix the line marked FAIL first.
This file and server/config.py avoid newer syntax on purpose, so the check still runs on an old interpreter and
can say so.
"""
import asyncio
import importlib.util
import os
import sys

from . import config

MIN_PYTHON = (3, 11)
REQUIRED = ["google.adk", "google.genai", "fastapi", "uvicorn", "dotenv", "numpy", "websockets"]
PLACEHOLDERS = {"", "project-id", "your-project-id", "PROJECT_ID", "YOUR_ID", "YOUR_PROJECT_ID"}
ok_all = True


def line(ok, name: str, detail: str = "", fix: str = ""):
    global ok_all
    tag = "OK  " if ok is True else "WARN" if ok is None else "FAIL"
    print(f"[{tag}] {name}" + (f": {detail}" if detail else ""))
    if ok is False:
        ok_all = False
        if fix:
            print(f"       fix: {fix}")


def check_runtime(version=None, required=None) -> bool:
    v = tuple(version or sys.version_info[:3])
    ok = v >= MIN_PYTHON
    line(ok, "Python", ".".join(str(n) for n in v) + " at " + sys.executable,
         "google-adk needs Python %d.%d or newer. Install one (macOS: brew install python@3.13), then recreate the "
         "venv with it: rm -rf .venv && python3.13 -m venv .venv" % MIN_PYTHON)
    missing = []
    for name in (REQUIRED if required is None else required):
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    line(not missing, "packages", "all installed" if not missing else "missing: " + ", ".join(missing),
         "activate the venv, then: python -m pip install --upgrade pip && pip install -r requirements.txt"
         + ("" if ok else "  (this fails until Python is upgraded)"))
    return ok and not missing


def enterprise() -> bool:
    v = os.getenv("GOOGLE_GENAI_USE_ENTERPRISE", os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "")).strip().lower()
    return v in ("1", "true")


def check_settings() -> bool:
    env_file = config.ROOT / ".env"
    line(True if env_file.exists() else None, ".env file",
         str(env_file) if env_file.exists() else "missing (copy .env.example to .env); using the shell environment")
    if enterprise():
        proj, loc = os.getenv("GOOGLE_CLOUD_PROJECT", ""), os.getenv("GOOGLE_CLOUD_LOCATION", "")
        line(proj not in PLACEHOLDERS, "GOOGLE_CLOUD_PROJECT", proj or "not set",
             "set it to the project ID printed by: gcloud projects list")
        line(bool(loc) and loc != "global", "GOOGLE_CLOUD_LOCATION", loc or "not set",
             "use a regional location such as us-central1 (not global)")
        return proj not in PLACEHOLDERS and bool(loc)
    key = os.getenv("GOOGLE_API_KEY", "")
    line(bool(key), "GOOGLE_API_KEY (AI Studio backend)", "set" if key else "not set",
         "set GOOGLE_API_KEY, or switch to the Agent Platform block in .env")
    return bool(key)


def check_credentials() -> bool:
    if not enterprise():
        return True
    pinned = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    if pinned and not os.path.exists(pinned):
        line(False, "GOOGLE_APPLICATION_CREDENTIALS", pinned + " does not exist",
             "copy the credentials file there again, or remove the line from .env")
        return False
    try:
        import google.auth

        creds, adc_project = google.auth.default()
        quota = getattr(creds, "quota_project_id", None)
        where = "pinned file " + pinned if pinned else "the machine-wide gcloud file"
        line(True, "application default credentials", f"found in {where} (quota project: {quota or adc_project or 'none'})")
        want = os.getenv("GOOGLE_CLOUD_PROJECT", "")
        if quota and quota != want:
            line(None, "quota project differs from GOOGLE_CLOUD_PROJECT", f"{quota} vs {want}")
            print(f"       fix: gcloud auth application-default set-quota-project {want}")
        return True
    except Exception as e:
        line(False, "application default credentials", f"{type(e).__name__}: {str(e).splitlines()[0]}",
             "gcloud auth application-default login")
        return False


def hint(msg: str) -> str:
    m = msg.lower()
    if "403" in m or "permission" in m:
        return "enable the API (gcloud services enable aiplatform.googleapis.com) and check the active account and project"
    if "404" in m or "not found" in m:
        return "the location may not serve this model: set GOOGLE_CLOUD_LOCATION=us-central1, and check SCANSAATHI_MODEL"
    if "billing" in m:
        return "link a billing account to the project"
    if "api key" in m or "401" in m or "unauthenticated" in m:
        return "check the key, or run: gcloud auth application-default login"
    return "see the Troubleshooting table in README.md"


async def check_live() -> None:
    from google import genai
    from google.genai import types

    try:
        client = genai.Client()
        cfg = types.LiveConnectConfig(response_modalities=["AUDIO"])
        async with client.aio.live.connect(model=config.MODEL, config=cfg) as session:
            line(True, f"Live session opened with {config.MODEL}", config.backend())
            try:  # one round trip, so the first console turn is not the first real call
                await session.send_realtime_input(text="Say OK.")
                got_audio = False

                async def first_audio():
                    nonlocal got_audio
                    async for msg in session.receive():
                        if msg.data or (msg.server_content and msg.server_content.turn_complete):
                            got_audio = bool(msg.data) or got_audio
                            if msg.server_content and msg.server_content.turn_complete or got_audio:
                                return

                await asyncio.wait_for(first_audio(), 20)
                line(True if got_audio else None, "model replied with audio" if got_audio else "session open, no audio reply to a text turn",
                     "" if got_audio else "voice may still work; try the console")
            except Exception as e:
                line(None, "round trip", f"{type(e).__name__}: {str(e).splitlines()[0][:160]}")
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:220]}"
        line(False, f"Live session with {config.MODEL}", msg, hint(msg))


def main() -> int:
    print(f"ScanSaathi preflight  |  backend: {config.backend()}  |  model: {config.MODEL}\n")
    runtime_ok = check_runtime()
    settings_ok = check_settings()
    creds_ok = check_credentials() if (runtime_ok and settings_ok) else False
    if runtime_ok and settings_ok and creds_ok:
        asyncio.run(check_live())
    else:
        line(None, "Live session", "skipped until the lines above are fixed")
    print("\nReady: start the server with  python -m uvicorn server.main:app --port 8000" if ok_all
          else "\nNot ready: fix the FAIL lines above and run this again.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
