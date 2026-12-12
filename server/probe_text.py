"""Which way of sending a text turn does the model answer when push-to-talk has server VAD off?

  python -m server.probe_text

Opens one short Live session per candidate, with the same manual-activity configuration the console uses in
push-to-talk mode, sends one text turn and waits for audio. Prints the result for each and the TEXT_TURN value to
put in .env. Typed text, the spoken ticket acknowledgement and the Confirm tap all travel this way.
"""
import asyncio
import sys

from . import config

PROMPT = "Reply with the single word OK."


async def try_mode(client, types, mode):
    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)))
    result = {"mode": mode, "audio_bytes": 0, "error": "", "seconds": None}
    try:
        async with client.aio.live.connect(model=config.MODEL, config=cfg) as session:
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            if mode == "silence":
                await session.send_realtime_input(activity_start=types.ActivityStart())
                await session.send_realtime_input(audio=types.Blob(data=b"\x00" * 6400, mime_type="audio/pcm;rate=16000"))
                await session.send_realtime_input(text=PROMPT)
                await session.send_realtime_input(activity_end=types.ActivityEnd())
            else:
                await session.send_realtime_input(text=PROMPT)

            async def listen():
                async for msg in session.receive():
                    if msg.data:
                        if not result["audio_bytes"]:
                            result["seconds"] = round(loop.time() - t0, 2)
                        result["audio_bytes"] += len(msg.data)
                    if msg.server_content and msg.server_content.turn_complete:
                        return

            await asyncio.wait_for(listen(), 12)
    except asyncio.TimeoutError:
        if not result["audio_bytes"]:
            result["error"] = "no reply within 12 s"
    except Exception as e:  # report and move on to the next candidate
        result["error"] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:160])
    return result


async def main():
    from google import genai
    from google.genai import types

    print("ScanSaathi text-turn probe  |  %s  |  %s  |  push-to-talk configuration (server VAD off)\n" % (config.backend(), config.MODEL))
    client = genai.Client()
    working = []
    for mode in ("plain", "silence"):
        r = await try_mode(client, types, mode)
        ok = r["audio_bytes"] > 0 and not r["error"]
        detail = "audio after %s s" % r["seconds"] if ok else (r["error"] or "session closed without audio")
        print("[%s] TEXT_TURN=%s: %s" % ("OK  " if ok else "FAIL", mode, detail))
        if ok:
            working.append(mode)
    current = config.TEXT_TURN
    if not working:
        print("\nNeither mode got a reply. Voice turns are unaffected; typed text, spoken acknowledgements and the "
              "Confirm tap will not work in push-to-talk. Open-mic mode sends text without markers and may still work.")
        return 1
    best = "plain" if "plain" in working else working[0]
    if best == current:
        print("\n.env is already right: TEXT_TURN=%s" % current)
    else:
        print("\nSet TEXT_TURN=%s in .env (it is %s now) and restart the server." % (best, current))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
