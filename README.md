# ScanSaathi

Voice agent for the radiographer at the CT console. Team Zone III, Build with Google Gemini, PS 01
(Voice-Powered Enterprise Knowledge & Decision Agent).

A radiographer asks in Tanglish or Hinglish, hands on the patient. ScanSaathi answers from the centre's own SOPs,
names the source, and files the follow-up (fault ticket, contrast approval request, STAT flag, incident entry, stock
update) after a spoken read-back and confirmation.

One ADK agent on one Gemini Live session (`gemini-3.8-live`), ten tools, a console page with push-to-talk, a latency
display, citation and action-draft cards, and a live board for the mocked ticketing, inventory and incident systems.

## Run

Requirements: Python 3.11 or newer, Chrome, a headset, the gcloud CLI, and a Google Cloud project with billing linked.
Everything below runs in a terminal from the repository folder.

### One-time setup

Windows PowerShell:

```powershell
# if Activate.ps1 is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

gcloud auth login
$PROJECT = gcloud projects list --filter="name=scansaathi-proto" --format="value(projectId)"
$PROJECT                                   # must print exactly one project ID
gcloud config set project $PROJECT
gcloud services enable aiplatform.googleapis.com
gcloud auth application-default login
gcloud auth application-default set-quota-project $PROJECT
(Get-Content .env) -replace '^GOOGLE_CLOUD_PROJECT=.*', "GOOGLE_CLOUD_PROJECT=$PROJECT" | Set-Content .env -Encoding ascii
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

gcloud auth login
PROJECT=$(gcloud projects list --filter="name=scansaathi-proto" --format="value(projectId)")
echo "$PROJECT"                            # must print exactly one project ID
gcloud config set project "$PROJECT"
gcloud services enable aiplatform.googleapis.com
gcloud auth application-default login
gcloud auth application-default set-quota-project "$PROJECT"
sed -i.bak "s/^GOOGLE_CLOUD_PROJECT=.*/GOOGLE_CLOUD_PROJECT=$PROJECT/" .env && rm .env.bak
```

`scansaathi-proto` in the filter is the project's display name. The project ID it prints can differ from the name
(Google may append digits). If nothing prints, run `gcloud projects list`, then set `PROJECT` to the ID by hand and
continue from `gcloud config set project`.

### Check, then start

```
python -m server.preflight
python -m uvicorn server.main:app --port 8000
```

`server.preflight` checks the settings, the credentials and one real Live API session, and prints a fix next to
anything that fails. When it ends with `Ready`, open http://localhost:8000 in Chrome.

### Every later run

```
.venv\Scripts\Activate.ps1        # macOS / Linux: source .venv/bin/activate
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
The scanner recording at `client/noise/mri.wav` is mixed into what the model hears at 10, 5 or 0 dB signal-to-noise
ratio. The top bar shows `noise: recording (mri.wav)`; without the file it falls back to a synthetic buzz, which is a
wiring check and not evidence. This is a worst case on two counts: the recording was made inside the magnet room,
not at the console behind the wall, and it is mixed in after the browser's noise suppression.

`eval.prep_noise` turns a field recording (24-bit or 32-bit, stereo, any sample rate) into that file: mono, a 30 s
segment that loops without a click, peak-normalised.

```
python -m eval.prep_noise path/to/recording.wav -o client/noise/mri.wav --start 2 --seconds 30
```

Open mic versus push-to-talk is the finding: at 0 dB, server voice activity detection can trigger on the scanner;
push-to-talk does not, because the turn boundary is the operator's thumb. Hence push-to-talk in MRI rooms.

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

```
# 1. Record the 24 golden utterances in a quiet room at http://localhost:8000/record
#    and move the downloaded <id>.wav files into eval/clips/
# 2. Replay them through the console's WebSocket path at four noise levels
python -m eval.replay --noise client/noise/mri.wav --snr clean,10,5,0
```

The harness prints tool-and-argument accuracy, p50 and p95 time to first audio, and rupees per query, by language and
noise level, and writes every row to `eval/results.csv`. Audio is replayed rather than text because text-only evals
cannot see misheard numbers, clipped turns or late barge-in. Without `--noise` the synthetic stand-in is used and the
output says so.

`python -m eval.mix_noise eval/clips/ta01.wav --noise client/noise/mri.wav --snr 0 -o eval/mixed/ta01_0dB.wav`
writes the mixed clip for listening.

## Layout

```
client/            console page, 16 kHz capture worklet, flushable 24 kHz player worklet, golden-set recorder
server/main.py     FastAPI app, WebSocket bridge to ADK run_live, usage and cost accounting
server/agent.py    the agent: instruction, Room Card, tool list
server/tools.py    what the model can call
server/actions.py  prepare / commit / cancel / escalate, and the policy checks
server/runtime.py  per-session state and the spoken-confirmation check
server/preflight.py  terminal check of settings, credentials and one Live session
server/knowledge.py, calculators.py, store.py
corpus/            synthetic SOPs, vendor manual, reporting rules, past tickets, chat tips
room_cards/        what sits in the session context for this room
eval/              golden set, noise preparation and mixing, replay harness
tests/             offline test suite
```

## Design decisions

- **Tools are declared BLOCKING.** On `gemini-3.8-live` the default is non-blocking: the model keeps talking while a
  tool runs. For a dose or a threshold that is exactly wrong, so every tool makes the model wait for its result.
  `SLOW_SEARCH_MS=600` simulates a slow enterprise connector and switches search to NON_BLOCKING with WHEN_IDLE
  scheduling, where the model holds the floor and speaks the result when it lands.
- **The confirm gate is outside the model.** `commit_action` checks the input transcript for a confirmation heard
  after the draft was made. If the model skips the read-back and commits, the commit is refused and nothing is
  written. In open-mic mode only speech after the read-back ended counts, so the agent's own voice cannot confirm.
  Tapping Confirm on the card always works.
- **Numbers come from tools.** Contrast volume and eGFR are computed in Python. An approval request is rejected
  unless `calc_egfr` ran in the session and the value is in the band that needs approval.
- **No SOP, no answer.** Retrieval returns `found: false` below a match threshold and the agent says so and offers
  to escalate.
- **Barge-in is local first.** Pressing push-to-talk flushes the playback buffer immediately and drops late audio,
  without waiting for the server's `interrupted`. Audio already queued is what makes an agent keep talking.
- **Push-to-talk release is the end of turn** (explicit `activityEnd`), so no end-of-speech silence window is paid.
  The client sends 200 ms of pre-roll and a 100 ms tail so the first and last syllables are not clipped.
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

MRI noise: `client/noise/mri.wav` is derived from "MRI - TIRM - turbo inversion recovery magnitude.wav" by solidphase
(https://freesound.org/people/solidphase/sounds/442834/), a 1.5 Tesla scanner recorded with binaural microphones,
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: trimmed to a 30 s segment,
downmixed to mono, crossfaded to loop, peak-normalised, converted to 16-bit.

## Tests

`python -m pytest -q` runs the offline suite: calculators, retrieval and its grounding gate, the confirm gate,
idempotent commits, the WebSocket bridge through the real ADK live flow, the console page in headless Chrome with a
fake microphone, the public-link guards and the eval harness. The suite uses a scripted stand-in for the model and
does not call the Live API; model behaviour is measured with the replay harness above. The browser test is skipped
when Playwright or Chrome is not installed.

## Troubleshooting

The red banner at the top of the page shows the server's error text.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| "DefaultCredentialsError" | no application default credentials | `gcloud auth application-default login` |
| 403 or "permission denied" | API not enabled, or wrong project or account | rerun the `gcloud` block; check `gcloud config list` |
| 404 or "model not found" | the location does not serve `gemini-3.8-live` | set `GOOGLE_CLOUD_LOCATION=us-central1` (not `global`) |
| 400 "invalid argument" naming `behavior` | backend rejects the blocking declaration | `TOOL_BEHAVIOR=unset`, then watch for answers that arrive before the tool result |
| 400 naming transcription or resumption | optional feature not accepted | keep `TRANSCRIBE_VOCAB=0` and `SESSION_RESUMPTION=0` |
| Typed text gets no reply, or two replies, in push-to-talk | how the model treats text when server VAD is off | flip `TEXT_IN_ACTIVITY` (1 or 0); the same switch governs the spoken acknowledgement |
| Typed text works, voice does nothing | microphone not delivering audio | the level meter at the bottom should move while space is held; pick the headset mic in Chrome |
| Commit refused after saying confirm | the transcript did not catch it | check the Live transcript; say "confirm" or "aama" clearly, or tap Confirm; `CONFIRM_GATE=tap` as a last resort |
| The agent answers itself in open mic | speaker audio reaching the mic | use a headset, or stay in push-to-talk |

An AI Studio key also works as a backend: see the second block in `.env.example`.

## Deploying to Cloud Run

A public endpoint spends credits for anyone who opens it, so the app has three guards: an access code in the URL, a
cap on concurrent sessions, and a time limit per session.

```
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud run deploy scansaathi --source . --region asia-south1 --allow-unauthenticated --timeout 3600 --session-affinity --max-instances 1 --set-env-vars GOOGLE_GENAI_USE_ENTERPRISE=TRUE,GOOGLE_CLOUD_PROJECT=PROJECT_ID,GOOGLE_CLOUD_LOCATION=us-central1,ACCESS_CODE=CHOSEN_CODE,MAX_SESSIONS=3,MAX_SESSION_S=600
```

The link to share is the service URL with the code: `https://scansaathi-xxxx.a.run.app/?k=CHOSEN_CODE`. Without the
`?k=` part the page loads but refuses to open a session.

The service identity needs access to the model (the default compute service account unless another is set):

```
gcloud projects add-iam-policy-binding PROJECT_ID --member="serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com" --role="roles/aiplatform.user"
```

The microphone needs HTTPS, which Cloud Run provides. The mock tickets live in `/tmp` on the instance and reset when
it restarts.
