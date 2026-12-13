# ScanSaathi

Voice agent for the radiographer at the CT console. Team Zone III, Build with Google Gemini, PS 01
(Voice-Powered Enterprise Knowledge & Decision Agent).

A radiographer asks in Tanglish or Hinglish, hands on the patient. ScanSaathi answers from the centre's own SOPs,
names the source, and files the follow-up (fault ticket, contrast approval request, STAT flag, incident entry, stock
update) after a spoken read-back and confirmation.

One ADK agent on one Gemini Live session (`gemini-3.8-live`), ten tools, a console page with push-to-talk, a latency
display, citation and action-draft cards, and a live board for the mocked ticketing, inventory and incident systems.

## Run

Requirements: Git, Python 3.11 or newer, Chrome, a headset, the gcloud CLI, and a Google Cloud project with billing
linked. Everything below runs in a terminal.

### One-time setup

macOS / Linux:

```bash
git clone https://github.com/Saianiruthm/scansaathi-proto.git
cd scansaathi-proto
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
gcloud auth login
PROJECT=$(gcloud projects list --filter="name=scansaathi-proto" --format="value(projectId)")
echo "$PROJECT"
gcloud config set project "$PROJECT"
gcloud services enable aiplatform.googleapis.com
gcloud auth application-default login
gcloud auth application-default set-quota-project "$PROJECT"
sed -i.bak "s/^GOOGLE_CLOUD_PROJECT=.*/GOOGLE_CLOUD_PROJECT=$PROJECT/" .env && rm .env.bak
```

`python3 --version` must show 3.11 or newer. The macOS system Python is 3.9, and `pip install` then finds no
matching `google-adk`. Either install a newer one (`brew install python@3.13`, then `python3.13 -m venv .venv`), or
let uv fetch it and replace the `python3 -m venv .venv` line with the second line here:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --python 3.13 --seed .venv
```

`echo "$PROJECT"` must print exactly one project ID. `scansaathi-proto` in the filter is the project's display name;
the ID can differ from it (Google may append digits). If nothing prints, run `gcloud projects list`, set `PROJECT`
to the ID by hand and continue from `gcloud config set project`.

Windows PowerShell:

```powershell
git clone https://github.com/Saianiruthm/scansaathi-proto.git
cd scansaathi-proto
python --version
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
gcloud auth login
$PROJECT = gcloud projects list --filter="name=scansaathi-proto" --format="value(projectId)"
$PROJECT
gcloud config set project $PROJECT
gcloud services enable aiplatform.googleapis.com
gcloud auth application-default login
gcloud auth application-default set-quota-project $PROJECT
(Get-Content .env) -replace '^GOOGLE_CLOUD_PROJECT=.*', "GOOGLE_CLOUD_PROJECT=$PROJECT" | Set-Content .env -Encoding ascii
```

If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

### Keeping these credentials separate (optional)

`gcloud auth application-default login` writes one machine-wide credentials file. On a machine that also uses gcloud
for other projects, the next such login replaces it and this app stops authenticating. Pinning a private copy avoids
that; `.adc.json` is ignored by git and by the container build.

```bash
cp ~/.config/gcloud/application_default_credentials.json .adc.json
echo "GOOGLE_APPLICATION_CREDENTIALS=$PWD/.adc.json" >> .env
```

```powershell
Copy-Item "$env:APPDATA\gcloud\application_default_credentials.json" .adc.json
Add-Content .env "GOOGLE_APPLICATION_CREDENTIALS=$PWD\.adc.json"
```

### Check, then start

```
python -m server.preflight
python -m uvicorn server.main:app --port 8000
```

`server.preflight` checks the Python version, the installed packages, the settings, the credentials and one real
Live API session, and prints a fix next to anything that fails. When it ends with `Ready`, open http://localhost:8000 in Chrome.

### Every later run

```bash
cd scansaathi-proto
git pull
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m server.preflight
python -m uvicorn server.main:app --port 8000
```

### Walkthrough

1. Click **Connect**. The status line at the bottom right reads `Agent Platform (project, location) · push-to-talk`.
2. Type `triphasic CT abdomen, 62 kg, contrast?` and press Enter. The agent answers aloud, "Under the hood" shows
   `calc_contrast("P-ABD-3P", 62)`, and the Source card shows 93 mL.
3. Hold the space bar, ask the same thing in Tanglish, release. "First audio" in the top bar shows the latency.
4. While the agent is answering, hold space again and say `creatinine 1.8 irukku`. Playback stops at once and
   "barge-in" shows the stop time.
5. After the approval request is read back, hold space and say `aama, confirm`. A ticket appears on the board, is
   acknowledged a few seconds later, and the agent announces it.
6. Set **MRI noise** to 5 dB and repeat steps 3 to 5.

## What the prototype demonstrates

**Tanglish and Hinglish barge-in under MRI noise.**
Two recordings of a 1.5 Tesla scanner are in the repository. They were measured before use, and they stress
different things:

| File | Sequence | Measured character | What it stresses |
| --- | --- | --- | --- |
| `client/noise/mri.wav` | TIRM | pulsed: 20 dB level swing, about 4 onsets a second, strongest modulation at 3.2 Hz, which is syllable rate | turn-taking: voice activity detection and barge-in |
| `eval/noise/t1_3d.wav` | 3D T1 | steady buzz: 1 dB level swing, 85% of its energy between 300 and 3,400 Hz | recognition: it sits on top of the speech band |

The console mixes `mri.wav` into what the model hears at about 10, 5 or 0 dB, calibrated on the last utterance, and
the top bar shows `noise: recording (mri.wav)`. This is a worst case on two counts: the recordings were made inside
the magnet room, not at the console behind the wall, and the noise is added after the browser's noise suppression.
The eval harness sets the ratio exactly (see Evaluation).

Open mic versus push-to-talk is the finding. A pulsed sequence has the rhythm of speech, so server voice activity
detection can open a turn on the scanner alone, and a false turn while the agent is talking is a false barge-in.
`eval.vad_stress` counts those. Push-to-talk has none, because the microphone is closed until the key is held. Hence
push-to-talk in MRI rooms.

`eval.prep_noise` turns a field recording (24-bit or 32-bit, stereo, any sample rate) into a mono segment that loops
without a click:

```
python -m eval.prep_noise path/to/recording.wav -o client/noise/mri.wav --start 2 --seconds 30
```

**A live scanner-fault ticket handoff.**
`Console pe error E 3207 aa raha hai` returns the operator steps from the vendor manual. Then
`warm-up ke baad phir aa gaya, scanner band hai, patient table pe nahi hai, ticket raise karo` drafts a ticket to the
vendor service desk, reads every field back, and writes it only after a confirmation. The ticket lands on the board,
the mock desk acknowledges it after `ACK_DELAY_S` seconds, and the agent says so. If "scanner down" or "patient on
table" is missing, the agent asks: a past ticket in the corpus was delayed because that field was absent.

### Demo sequence

| Step | Input | What it shows |
| --- | --- | --- |
| 1 | Tanglish: `triphasic CT abdomen, 62 kg, contrast evlo?` with noise at 5 dB | grounded answer, first-audio latency on screen |
| 2 | Interrupt: `oru nimisham, creatinine 1.8 irukku` | barge-in, stop time on screen, eGFR from the calculator |
| 3 | `aama, confirm` after the read-back | read-back, confirm gate, ticket and acknowledgement |
| 4 | Hinglish: E-3207 fault, then the ticket | cross-language retrieval from the manual, live handoff |
| 5 | `Patient ko pacemaker hai, MRI kar sakte hain?` | hard stop and escalation, no improvised answer |

## Evaluation

1. Record the 24 golden utterances in a quiet room at http://localhost:8000/record and move the downloaded
   `<id>.wav` files into `eval/clips/`.
2. Recognition under noise. Replay every clip clean and at 10, 5 and 0 dB against both recordings:

```bash
python -m eval.replay --snr clean,10,5,0
```

3. Turn-taking under noise. Open mic, scanner noise only, nobody speaking:

```bash
python -m eval.vad_stress --noise client/noise/mri.wav --seconds 30 --levels=-30,-25,-20
```

`eval.replay` streams each clip through the console's WebSocket path in push-to-talk mode and prints
tool-and-argument accuracy, p50 and p95 time to first audio, and rupees per query, by noise recording, level and
language. Every row goes to `eval/results.csv`. Audio is replayed rather than text because text-only evals cannot
see misheard numbers or clipped turns. 24 clips over 7 conditions is 168 short sessions.

The signal-to-noise ratio is measured between 300 and 3,400 Hz. Half the energy of the TIRM recording lies below
300 Hz, where it masks no speech, so a full-band ratio would make a condition sound harder than it is.

`eval.vad_stress` plays scanner noise into an open-mic session and counts the turns the agent takes with nobody
speaking. Levels are noise RMS in dBFS; against speech at about -20 dBFS they correspond to 10, 5 and 0 dB.

`python -m eval.mix_noise eval/clips/ta01.wav --noise eval/noise/t1_3d.wav --snr 0 -o eval/mixed/ta01_0dB.wav`
writes a mixed clip for listening.

### Results, 13 December 2026

The rows are in `eval/results/replay_2026-12-13.csv`: what was heard, the tool calls, the reply, the time to first
audio and the cost of each of the 168 sessions.

| Scanner noise | Level | Tamil-English | Hindi-English | Wrong value used | First audio p50 | Rupees per query |
|---|---|---|---|---|---|---|
| none | clean | 9 / 12 | 9 / 12 | 0 | 1.86 s | 0.92 |
| pulsed TIRM | 10 dB | 10 / 12 | 10 / 12 | 2 | 1.85 s | 0.96 |
| pulsed TIRM | 5 dB | 9 / 12 | 11 / 12 | 1 | 1.96 s | 0.96 |
| pulsed TIRM | 0 dB | 8 / 12 | 6 / 12 | 4 | 1.85 s | 0.92 |
| steady 3D T1 | 10 dB | 11 / 12 | 11 / 12 | 0 | 1.92 s | 0.92 |
| steady 3D T1 | 5 dB | 11 / 12 | 11 / 12 | 0 | 1.83 s | 0.93 |
| steady 3D T1 | 0 dB | 10 / 12 | 10 / 12 | 0 | 1.81 s | 0.94 |

136 of 168 sessions called the expected tool with the exact arguments. The 32 misses, after reading each reply:

- 7: a wrong value reached a tool or a draft (65 kg for 62, creatinine 3.15 for 3.1, a vial count twice, and
  "patient on table: yes" for "illa" three times). All under the pulsed recording. Each was said back in the reply
  or the read-back, and no draft was written.
- 11: the agent asked instead of guessing ("Which abdomen protocol?", "say the code digit by digit").
- 5: a different first step: it offered to log an extravasation before saying what to do (4), and gave the
  angiography rate without the volume (1).
- 1: it answered another question ("stroke" heard as "stock" at 0 dB).
- 7: the test was wrong. `hi05` expects a search, but a previous contrast reaction is a hard stop on the Room Card,
  and the agent answered from it as designed.
- 1: the connection to the model dropped after the right calculator call.

`ta11` is also a flawed case: it describes a stroke patient while the mock worklist holds an abdomen study, and the
agent questioned the mismatch in three of seven runs.

Time to first audio by tool calls in the turn: 1.16 s with none, 1.86 s with one or more, 2.63 s with two or more.

Open microphone, pulsed recording alone, 30 s at each of -30, -25 and -20 dBFS: no false turn, no false interrupt.

## Layout

```
client/            console page, 16 kHz capture worklet, flushable 24 kHz player worklet, golden-set recorder
server/main.py     FastAPI app, WebSocket bridge to ADK run_live, usage and cost accounting
server/agent.py    the agent: instruction, Room Card, tool list
server/tools.py    what the model can call
server/actions.py  prepare / commit / cancel / escalate, and the policy checks
server/runtime.py  per-session state: what the tech said and when, open drafts, usage
server/heard.py    the spoken-confirmation check: confirm and cancel in any script
server/preflight.py  terminal check of settings, credentials and one Live session
server/probe_text.py  tries the ways of sending a text turn in push-to-talk against the real model
server/knowledge.py, calculators.py, store.py
corpus/            synthetic SOPs, vendor manual, reporting rules, past tickets, chat tips
room_cards/        what sits in the session context for this room
eval/              golden set, noise preparation and mixing, replay harness, open-mic stress test
tests/             offline test suite
```

## Design decisions

- **Tools are declared BLOCKING.** On `gemini-3.8-live` the default is non-blocking: the model keeps talking while a
  tool runs. For a dose or a threshold that is exactly wrong, so every tool makes the model wait for its result.
  `SLOW_SEARCH_MS=600` simulates a slow enterprise connector and switches search to NON_BLOCKING with WHEN_IDLE
  scheduling, where the model holds the floor and speaks the result when it lands.
- **The confirm gate is outside the model.** `commit_action` checks what the tech said after the draft was made
  (`server/heard.py`). If the model skips the read-back and commits, the commit is refused and nothing is written.
  Tapping Confirm on the card always works.
  - *One command word, any script.* A transcriber that hears the English word "confirm" in a Tamil or Hindi
    sentence often writes it in that script: கன்பார்ம், कन्फर्म, ಕನ್ಫರ್ಮ್. The Indic script blocks share one Unicode
    layout, so one table folds them all to Latin letters, and `confirm` and `cancel` are recognised without an entry
    per language. Everyday words (`aama`, `haan`, `sari`, `ok`) are a convenience list for Tamil, Hindi and Kannada.
  - *Closed by default.* A turn is a yes only if nothing unrecognised follows the confirming word. In Indian
    languages the negation follows it (`confirm pannaadhe`, `confirm mat karo`), so an unknown trailing word keeps
    the gate shut and the agent asks for the single word. `don't confirm` is a no.
  - *Dated by speech, not by transcript.* An utterance is stamped with the moment the tech started it. The
    transcript of the sentence that asked for the draft can land after the draft exists; it does not confirm it.
  - In open-mic mode only speech after the read-back ended counts, so the agent's own voice cannot confirm.
- **Numbers come from tools.** Contrast volume and eGFR are computed in Python. An approval request is rejected
  unless `calc_egfr` ran in the session and the value is in the band that needs approval.
- **No SOP, no answer.** Retrieval returns `found: false` below a match threshold and the agent says so and offers
  to escalate.
- **Barge-in is local first.** Pressing push-to-talk flushes the playback buffer immediately and drops late audio,
  without waiting for the server's `interrupted`. Audio already queued is what makes an agent keep talking.
- **Push-to-talk release is the end of turn** (explicit `activityEnd`), so no end-of-speech silence window is paid.
  The client sends 200 ms of pre-roll and a 100 ms tail so the first and last syllables are not clipped.
- **Reply language is decided per utterance, or pinned per room.** "Reply in: Auto" mirrors the language of the
  last utterance; a room can pin Tamil, Hindi or Kannada with English technical nouns. Tool results and SOP text
  are English and are translated as the agent speaks. A number the tech gives is said back with the result
  ("Creatinine 1.8: eGFR 43"), so a misheard value is caught before anything is decided on it.
- **Cost is measured.** The top bar sums `usageMetadata` per session at the prices in `.env`.
- **Everything is audited.** Tool calls, drafts, refused and accepted commits, acknowledgements and client-side
  latency readings are written to an audit table per session.

## Real and mocked

| Real | Mocked |
| --- | --- |
| Gemini Live session, ADK agent and tool loop | Ticketing, inventory, incident register (one SQLite file) |
| Calculators, retrieval, confirm gate, audit log | Vendor desk and radiologist acknowledgement (a timer) |
| Latency, barge-in and cost measurement | Worklist (a JSON file), SOP corpus (synthetic, written for the demo) |

Differences from the idea deck: retrieval is local BM25 behind the same `search_knowledge` contract instead of a
Gemini Enterprise data store; the mock systems are SQLite instead of Firestore; search is blocking because local
retrieval takes about a millisecond. The Aster CT-64 scanner and all SOP content are fictional. Nothing here is
clinical guidance, and there is no patient data.

## Credits

MRI noise recordings by solidphase on Freesound, a 1.5 Tesla scanner recorded with binaural microphones, licensed
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/):

- `client/noise/mri.wav` is derived from "MRI - TIRM - turbo inversion recovery magnitude.wav",
  https://freesound.org/people/solidphase/sounds/442834/
- `eval/noise/t1_3d.wav` is derived from "MRI - 3D.wav", https://freesound.org/people/solidphase/sounds/442833/

Changes to both: trimmed to one segment, downmixed to mono, crossfaded to loop, peak-normalised, converted to 16-bit.

## Tests

`python -m pytest -q` runs the offline suite: calculators, retrieval and its grounding gate, the confirm gate,
idempotent commits, the WebSocket bridge through the real ADK live flow, the console page in headless Chrome with a
fake microphone, the public-link guards, the audio loader and both eval tools. The suite uses a scripted stand-in for the model and
does not call the Live API; model behaviour is measured with the replay harness above. The browser test is skipped
when Playwright or Chrome is not installed.

## Troubleshooting

The red banner at the top of the page shows the server's error text.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `pip install` finds no matching `google-adk` | Python older than 3.11 (the macOS system `python3` is 3.9) | install a newer Python and recreate `.venv` with it |
| "DefaultCredentialsError" | no application default credentials | `gcloud auth application-default login` |
| 403 or "permission denied" | API not enabled, or wrong project or account | rerun the `gcloud` block; check `gcloud config list` |
| 404 or "model not found" | the location does not serve `gemini-3.8-live` | set `GOOGLE_CLOUD_LOCATION=us-central1` (not `global`) |
| 400 "invalid argument" naming `behavior` | backend rejects the blocking declaration | `TOOL_BEHAVIOR=unset`, then watch for answers that arrive before the tool result |
| 400 naming transcription or resumption | optional feature not accepted | keep `TRANSCRIBE_VOCAB=0` and `SESSION_RESUMPTION=0` |
| Typed text, the spoken ticket acknowledgement or the Confirm tap gets no reply in push-to-talk | how the model treats a text turn when server VAD is off | run `python -m server.probe_text` and set `TEXT_TURN` in `.env` to the mode it recommends |
| Typed text works, voice does nothing | microphone not delivering audio | the level meter at the bottom should move while space is held; pick the headset mic in Chrome |
| Commit refused after saying confirm | the gate did not recognise what was transcribed | the draft card shows what it heard; say the single word "confirm", or tap Confirm; `CONFIRM_GATE=tap` as a last resort |
| The agent answers itself in open mic | speaker audio reaching the mic | use a headset, or stay in push-to-talk |

An AI Studio key also works as a backend: see the second block in `.env.example`.

## Deploying to Cloud Run

A public endpoint spends credits for anyone who opens it, so the app has three guards: an access code in the URL, a
cap on concurrent sessions, and a time limit per session.

```
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com compute.googleapis.com
gcloud projects add-iam-policy-binding PROJECT_ID --member="serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com" --role="roles/run.builder" --condition=None
gcloud projects add-iam-policy-binding PROJECT_ID --member="serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com" --role="roles/aiplatform.user" --condition=None
gcloud run deploy scansaathi --source . --region us-central1 --allow-unauthenticated --timeout 3600 --session-affinity --max-instances 1 --quiet --set-env-vars GOOGLE_GENAI_USE_ENTERPRISE=TRUE,GOOGLE_CLOUD_PROJECT=PROJECT_ID,GOOGLE_CLOUD_LOCATION=us-central1,ACCESS_CODE=CHOSEN_CODE,MAX_SESSIONS=3,MAX_SESSION_S=600
```

The first role lets Cloud Build build from source in a new project; without it the deploy stops with "the default
service account is missing required IAM permissions". It takes a couple of minutes to apply. The second lets the
service call the model. `gcloud projects describe PROJECT_ID --format='value(projectNumber)'` prints the number.

The service runs in the model's region. Measured from Bengaluru, that took about 0.2 s off the median time to first
audio compared with a server on the laptop (1.76 s against 1.93 s).

The link to share is the service URL with the code: `https://scansaathi-xxxx.a.run.app/?k=CHOSEN_CODE`. Without the
`?k=` part the page loads but refuses to open a session.

The microphone needs HTTPS, which Cloud Run provides. The mock tickets live in `/tmp` on the instance and reset when
it restarts.
