// ScanSaathi console client: push-to-talk capture, flushable playback, latency HUD, cards, board, MRI noise mixer.
'use strict';
const $ = (id) => document.getElementById(id);
const KEY = new URLSearchParams(location.search).get('k') || '';   // access code for a public demo link
const TAIL_MS = 100;       // keep sending this long after release so the last syllable is not clipped
const PREROLL = 5;         // 40 ms frames kept from before the press (200 ms)
const S = { ws: null, ctx: null, cap: null, player: null, mode: 'ptt', down: false, connected: false,
  preroll: [], playing: false, dropAudio: false, tEos: 0, awaitFirst: false, tBarge: 0, awaitFlush: false,
  speechRms: 0.05, noiseRms: 0.1, noiseGain: null, monitorGain: null, noiseKind: 'none', open: { user: null, agent: null }, tailUntil: 0,
  draftId: null, seenTickets: new Set(), levels: [], onsetAt: 0, quietSince: 0, sessionId: null };

// ---------------------------------------------------------------- audio
async function startAudio() {
  S.ctx = new AudioContext({ latencyHint: 'interactive' });
  await S.ctx.audioWorklet.addModule('/static/capture-worklet.js');
  await S.ctx.audioWorklet.addModule('/static/player-worklet.js');
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  const mic = S.ctx.createMediaStreamSource(stream);
  const mix = S.ctx.createGain();
  S.noiseGain = S.ctx.createGain(); S.noiseGain.gain.value = 0;
  S.monitorGain = S.ctx.createGain(); S.monitorGain.gain.value = 0;
  S.cap = new AudioWorkletNode(S.ctx, 'capture-processor', { numberOfInputs: 2, numberOfOutputs: 0 });
  mic.connect(mix); S.noiseGain.connect(mix);
  mix.connect(S.cap, 0, 0); mic.connect(S.cap, 0, 1);
  S.noiseGain.connect(S.monitorGain); S.monitorGain.connect(S.ctx.destination);
  S.player = new AudioWorkletNode(S.ctx, 'player-processor', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
  S.player.connect(S.ctx.destination);
  S.cap.port.onmessage = onMicFrame;
  S.player.port.onmessage = onPlayerEvent;
  await loadNoise();
}

function onMicFrame(e) {
  const { pcm, rmsMic, rmsMix } = e.data;
  const now = performance.now();
  S.levels.push(rmsMix); if (S.levels.length > 60) S.levels.shift();
  drawMeter();
  // crude client-side speech onset, used only to time barge-in in open-mic mode
  if (rmsMic > 0.03) { if (now - S.quietSince > 300 && !S.onsetAt) S.onsetAt = now; } else { S.quietSince = now; S.onsetAt = 0; }
  if (S.down && rmsMic > 0.01) S.speechRms = 0.8 * S.speechRms + 0.2 * rmsMic;
  if (!S.connected) return;
  if (S.mode === 'vad' || S.down || now < S.tailUntil) S.ws.send(pcm);
  else { S.preroll.push(pcm); if (S.preroll.length > PREROLL) S.preroll.shift(); }
}

function onPlayerEvent(e) {
  const now = performance.now();
  if (e.data.type === 'started') {
    S.playing = true;
    if (S.awaitFirst) {
      S.awaitFirst = false;
      const ms = Math.round(now - S.tEos);
      hud('hudTtfa', `first audio ${(ms / 1000).toFixed(2)} s`, ms > 1500);
      sendJson({ type: 'metrics', ttfa_ms: ms, mode: S.mode, snr: $('snr').value, noise: S.noiseKind });
    }
  } else if (e.data.type === 'idle') {
    S.playing = false;
  } else if (e.data.type === 'flushed') {
    S.playing = false;
    if (S.awaitFlush) {
      S.awaitFlush = false;
      const ms = Math.max(1, Math.round(now - S.tBarge));
      hud('hudBarge', `barge-in ${ms} ms`, ms > 300);
      sendJson({ type: 'metrics', barge_in_ms: ms, mode: S.mode, snr: $('snr').value, noise: S.noiseKind });
    }
  }
}

function flushPlayback(startedAt) {
  if (S.playing) { S.tBarge = startedAt; S.awaitFlush = true; markInterrupted(); }
  S.player.port.postMessage({ type: 'flush' });
}

// ---------------------------------------------------------------- noise
async function loadNoise() {
  let buf = null;
  try {
    const cfg = await (await fetch('/api/config')).json();
    if (cfg.noise_file) {       // a real recording dropped into client/noise/ as mri.wav (or .mp3, .ogg)
      buf = await S.ctx.decodeAudioData(await (await fetch('/static/noise/' + cfg.noise_file)).arrayBuffer());
      S.noiseKind = 'recording (' + cfg.noise_file + ')';
    }
  } catch (_) { buf = null; }
  if (!buf) { buf = synthNoise(); S.noiseKind = 'synthetic'; }
  const d = buf.getChannelData(0); let s = 0;
  for (let i = 0; i < d.length; i += 7) s += d[i] * d[i];
  S.noiseRms = Math.sqrt(s / (d.length / 7)) || 0.1;
  const src = S.ctx.createBufferSource(); src.buffer = buf; src.loop = true; src.connect(S.noiseGain); src.start();
  $('noiseSrc').textContent = 'noise: ' + S.noiseKind;
  applyNoise();        // honour a level or "hear noise" chosen before connecting
}

function synthNoise() {
  // Stand-in for a scanner: a gated 1 kHz gradient buzz, a low cold-head thump and broadband hiss. Not a real MRI.
  const sr = S.ctx.sampleRate, n = sr * 4, buf = S.ctx.createBuffer(1, n, sr), d = buf.getChannelData(0);
  for (let i = 0; i < n; i++) {
    const t = i / sr, gate = (t * 11) % 1 < 0.72 ? 1 : 0.08;
    const buzz = Math.sign(Math.sin(2 * Math.PI * 1040 * t)) * 0.5 + Math.sin(2 * Math.PI * 2080 * t) * 0.25;
    const thump = Math.sin(2 * Math.PI * 62 * t) * (((t * 1.1) % 1) < 0.25 ? 0.5 : 0.1);
    d[i] = 0.5 * gate * buzz + 0.3 * thump + 0.12 * (Math.random() * 2 - 1);
  }
  return buf;
}

function applyNoise() {
  const v = $('snr').value;
  // gain so that speech RMS over noise RMS equals the chosen SNR, calibrated on the last utterance
  const g = v === 'off' ? 0 : S.speechRms / (S.noiseRms * Math.pow(10, Number(v) / 20));
  if (S.noiseGain) S.noiseGain.gain.setTargetAtTime(g, S.ctx.currentTime, 0.05);
  if (S.monitorGain) S.monitorGain.gain.setTargetAtTime($('monitor').checked ? 0.6 : 0, S.ctx.currentTime, 0.05);
}

// ---------------------------------------------------------------- socket
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  S.ws = new WebSocket(`${proto}://${location.host}/ws/console?mode=${S.mode}&lang=${$('lang').value}&k=${encodeURIComponent(KEY)}`);
  S.ws.binaryType = 'arraybuffer';
  S.ws.onopen = () => { S.connected = true; setStatus('connecting to the model…'); };
  S.ws.onclose = () => { S.connected = false; setStatus('disconnected'); $('ptt').classList.remove('live'); $('ptt').textContent = 'Reconnect'; $('ptt').dataset.state = 'reconnect'; };
  S.ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) {
      if (!S.dropAudio) S.player.port.postMessage({ pcm: ev.data }, [ev.data]);
      return;
    }
    handle(JSON.parse(ev.data));
  };
}
function sendJson(o) { if (S.connected && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }

function handle(m) {
  switch (m.type) {
    case 'ready':
      S.sessionId = m.session; setStatus(`${m.backend} · ${m.mode === 'ptt' ? 'push-to-talk' : 'open mic'}`); renderBoard(m.board); readyUi(); break;
    case 'transcript': addText(m.role, m.text, m.final); break;
    case 'interrupted': S.player.port.postMessage({ type: 'flush' });
      if (S.mode === 'vad' && S.playing) { S.tBarge = S.onsetAt || performance.now(); S.awaitFlush = true; markInterrupted(); }
      endBubble('agent'); break;
    case 'turn_complete': endBubble('agent'); break;
    case 'usage': $('hudCost').textContent = `₹${m.inr.toFixed(2)} this session`; break;
    case 'tool': trace(`${m.name}(${Object.values(m.args || {}).map((v) => JSON.stringify(v)).join(', ')})  ${m.ms} ms`); break;
    case 'citation': showSource(m); break;
    case 'no_source': showNoSource(m); break;
    case 'draft': showDraft(m); break;
    case 'gate': gateNote(m); break;
    case 'committed': showCommitted(m); break;
    case 'cancelled': $('draftCard').className = 'card'; $('draftState').textContent = 'cancelled'; $('draftButtons').classList.add('hidden'); break;
    case 'ack': draftNote(m.note, false); system(`${m.ticket_id}: ${m.note}`); break;
    case 'board': renderBoard(m.board); break;
    case 'error': banner(m.message); break;
  }
}

// ---------------------------------------------------------------- push-to-talk
function press() {
  if (!S.connected || S.down || S.mode !== 'ptt') return;
  const now = performance.now();
  S.down = true; S.dropAudio = true; S.awaitFirst = false;
  $('ptt').classList.add('down'); $('ptt').textContent = 'Listening';
  flushPlayback(now);                       // local barge-in: do not wait for the server
  sendJson({ type: 'activity_start' });
  for (const f of S.preroll) S.ws.send(f);
  S.preroll = [];
  endBubble('user');
}
function release() {
  if (!S.down) return;
  S.down = false; S.tEos = performance.now(); S.tailUntil = S.tEos + TAIL_MS;
  $('ptt').classList.remove('down'); $('ptt').textContent = 'Hold to talk';
  setTimeout(() => { sendJson({ type: 'activity_end' }); S.dropAudio = false; S.awaitFirst = true; applyNoise(); }, TAIL_MS);
}

// ---------------------------------------------------------------- ui
function readyUi() {
  const b = $('ptt'); b.disabled = false; b.dataset.state = 'live';
  if (S.mode === 'ptt') { b.textContent = 'Hold to talk'; b.classList.remove('live'); $('pttTitle').textContent = 'Hold the button or the space bar'; $('pttSub').textContent = 'Release ends your turn. Press while the agent speaks to cut in.'; }
  else { b.textContent = 'Mic is open'; b.classList.add('live'); $('pttTitle').textContent = 'Open mic: just speak'; $('pttSub').textContent = 'Server voice activity detection decides when you start and stop.'; }
}
function setStatus(t) { $('status').textContent = t; }
function hud(id, text, bad) { const el = $(id); el.textContent = text; el.classList.toggle('bad', !!bad); }
function banner(text) { const el = $('banner'); el.textContent = text; el.classList.remove('hidden'); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
function addText(role, text, final) {
  // Partials are fragments to append; the final message carries the whole utterance and replaces them.
  let node = S.open[role];
  if (!node) {
    const div = document.createElement('div'); div.className = 'bubble ' + (role === 'agent' ? 'agent' : 'user');
    node = document.createTextNode(''); div.appendChild(node); $('log').appendChild(div); S.open[role] = node;
  }
  if (final) { node.nodeValue = text; S.open[role] = null; } else node.nodeValue += text;
  $('log').scrollTop = $('log').scrollHeight;
}
function endBubble(role) { if (role) S.open[role] = null; else S.open = { user: null, agent: null }; }
function markInterrupted() {
  const bubbles = document.querySelectorAll('.bubble.agent'); const last = bubbles[bubbles.length - 1];
  if (last && !last.querySelector('.tag')) { const t = document.createElement('span'); t.className = 'tag'; t.textContent = 'interrupted'; last.appendChild(t); }
}
function system(text) { const d = document.createElement('div'); d.className = 'bubble system'; d.textContent = text; $('log').appendChild(d); $('log').scrollTop = $('log').scrollHeight; endBubble(); }
function trace(line) { const el = $('trace'); if (el.classList.contains('muted')) { el.textContent = ''; el.classList.remove('muted'); } const d = document.createElement('div'); d.textContent = line; el.prepend(d); while (el.children.length > 8) el.lastChild.remove(); }
function showSource(m) {
  $('sourceCard').className = 'card' + (m.hard_stop ? ' stop' : '');
  $('source').className = '';
  $('source').innerHTML = `<div class="src-title">${esc(m.doc)}<span>section ${esc(m.section)} · page ${esc(m.page)}</span></div>` +
    (m.heading ? `<div class="muted">${esc(m.heading)}</div>` : '') + `<div class="quote">“${esc(m.quote)}”</div>` +
    (m.system ? `<div class="note muted">from ${esc(m.system)}</div>` : '') +
    (m.others && m.others.length ? `<div class="note muted">also: ${m.others.map(esc).join(' · ')}</div>` : '');
}
function showNoSource(m) { $('sourceCard').className = 'card stop'; $('source').className = ''; $('source').innerHTML = `<div class="src-title">No supporting SOP found</div><div class="muted">query: ${esc(m.query)}</div><div class="note">The agent will not answer from general knowledge.</div>`; }
function showDraft(m) {
  S.draftId = m.draft_id;
  $('draftCard').className = 'card active'; $('draftState').textContent = `${m.draft_id} · read back, waiting for confirm`;
  $('draft').className = '';
  $('draft').innerHTML = `<div class="src-title">${esc(m.title)}<span>to ${esc(m.queue)}</span></div><div class="kv" style="margin-top:8px">` +
    m.fields.map((f) => `<div class="k">${esc(f.k)}</div><div class="v">${esc(f.v)}</div>`).join('') + '</div><div id="draftNote"></div>';
  $('draftButtons').classList.remove('hidden');
}
function draftNote(text, bad) { const el = $('draftNote'); if (!el) return; const d = document.createElement('div'); d.className = 'note'; d.style.color = bad ? 'var(--red)' : 'var(--green)'; d.textContent = text; el.appendChild(d); }
function gateNote(m) {
  // One line per draft, updated in place: what the gate decided, what it heard, and how often.
  const host = $('draftNote'); if (!host) return;
  let el = $('gateNote');
  if (!el) { el = document.createElement('div'); el.id = 'gateNote'; el.className = 'note'; el.style.color = 'var(--red)'; el.dataset.n = '0'; host.appendChild(el); }
  const n = Number(el.dataset.n) + 1; el.dataset.n = String(n);
  const heard = m.heard ? ` Heard “${m.heard.slice(-60)}”` : ' Nothing was heard after the read-back.';
  el.textContent = (m.decision === 'no' ? 'Heard a no: nothing written.' : 'No confirmation recognised: nothing written.') + heard +
    (m.decision === 'no' ? '' : ' Say “confirm” or tap Confirm.') + (n > 1 ? ` (${n} times)` : '');
}
function showCommitted(m) {
  const id = m.ticket_id || m.incident_id || (m.item ? `${m.item}: ${m.on_hand} left` : 'done');
  if (m.kind === 'escalation' || !$('draftNote')) { system(`${m.title || m.kind}: ${id}`); if (m.kind === 'escalation') return; }
  $('draftCard').className = 'card done'; $('draftState').textContent = 'committed'; $('draftButtons').classList.add('hidden');
  const g = $('gateNote'); if (g) g.remove();
  draftNote(`Written: ${id}` + (m.sent_to ? ` → ${m.sent_to}` : ''), false);
}
function renderBoard(b) {
  if (!b) return;
  $('tickets').className = b.tickets.length ? '' : 'muted';
  $('tickets').innerHTML = b.tickets.length ? b.tickets.map((t) => {
    const fresh = !S.seenTickets.has(t.id + t.status); S.seenTickets.add(t.id + t.status);
    const last = t.history[t.history.length - 1];
    return `<div class="ticket${fresh ? ' new' : ''}"><span class="st ${esc(t.status)}">${esc(t.status)}</span><span class="id">${esc(t.id)}</span> ${esc(t.title)}<div class="sub">${esc(t.queue)} · ${esc(last.note)}</div></div>`;
  }).join('') : 'No tickets yet.';
  $('stock').innerHTML = '<table>' + b.stock.map((s) => `<tr class="${s.qty < s.min_qty ? 'low' : ''}"><td>${esc(s.item)}</td><td class="n">${s.qty}</td><td class="muted">&nbsp;min ${s.min_qty}</td></tr>`).join('') + '</table>';
  $('incidents').className = b.incidents.length ? '' : 'muted';
  $('incidents').innerHTML = b.incidents.length ? b.incidents.map((i) => `<div class="ticket"><span class="id">INC-${i.id}</span> ${esc(i.details)}</div>`).join('') : 'No entries.';
}
function drawMeter() {
  const c = $('meter'), g = c.getContext('2d'), w = c.width, h = c.height;
  g.clearRect(0, 0, w, h);
  S.levels.forEach((v, i) => { const bh = Math.min(h, 3 + v * 260); g.fillStyle = S.down || S.mode === 'vad' ? '#1a73e8' : '#dadce0'; g.fillRect(i * (w / 60), (h - bh) / 2, 2.5, bh); });
}

// ---------------------------------------------------------------- wiring
$('ptt').disabled = false;
$('ptt').addEventListener('pointerdown', async (e) => {
  e.preventDefault();
  const st = $('ptt').dataset.state;
  if (!S.ctx) {
    $('ptt').disabled = true; $('ptt').textContent = 'Starting…';
    try { await startAudio(); connect(); } catch (err) { banner('Microphone or audio failed: ' + err.message); $('ptt').disabled = false; $('ptt').textContent = 'Connect'; }
    return;
  }
  if (st === 'reconnect') { $('ptt').disabled = true; connect(); return; }
  press();
});
window.addEventListener('pointerup', release);
window.addEventListener('keydown', (e) => { if (e.code === 'Space' && !e.repeat && document.activeElement !== $('textInput')) { e.preventDefault(); press(); } });
window.addEventListener('keyup', (e) => { if (e.code === 'Space' && document.activeElement !== $('textInput')) { e.preventDefault(); release(); } });
function reconnect() { if (S.ws) { S.ws.onclose = null; S.ws.close(); S.connected = false; connect(); } }
$('mode').addEventListener('change', () => { S.mode = $('mode').value; reconnect(); });
$('lang').addEventListener('change', reconnect);      // the reply language is fixed when a session opens
$('snr').addEventListener('change', applyNoise);
$('monitor').addEventListener('change', applyNoise);
$('textForm').addEventListener('submit', (e) => { e.preventDefault(); const t = $('textInput').value.trim(); if (!t) return; addText('user', t, true); S.tEos = performance.now(); S.awaitFirst = true; sendJson({ type: 'text', text: t }); $('textInput').value = ''; });
$('btnConfirm').addEventListener('click', () => S.draftId && sendJson({ type: 'confirm_tap', draft_id: S.draftId }));
$('btnCancel').addEventListener('click', () => S.draftId && sendJson({ type: 'cancel_tap', draft_id: S.draftId }));
$('btnReset').addEventListener('click', async () => { await fetch('/api/reset?k=' + encodeURIComponent(KEY), { method: 'POST' }); S.seenTickets.clear(); renderBoard(await (await fetch('/api/board')).json()); });
fetch('/api/board').then((r) => r.json()).then(renderBoard).catch(() => {});
// Audio cannot start before a click, so the recording is only decoded on Connect. Say what is waiting.
fetch('/api/config').then((r) => r.json()).then((c) => {
  if (!S.ctx) $('noiseSrc').textContent = `noise: ${c.noise_file || 'synthetic'}, loads on Connect`;
}).catch(() => {});
window.__scansaathi = S; // for tests
