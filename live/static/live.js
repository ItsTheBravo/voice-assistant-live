// VoiceAI Live: the browser side of the voice demo. While it listens it streams the microphone (with the browser's echo
// cancellation) to the local server, which tells speech from noise and decides when a sentence has ended; it shows the
// answer and plays the spoken reply sentence by sentence.
"use strict";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

const S = {
  ws: null, config: null, ready: false,
  state: "idle", handsFree: false, bargeIn: params.get("barge") === "1",
  persona: params.get("persona") || "", today: params.get("today") || "",
  voice: localStorage.getItem("hl.voice") || "", speed: Number(localStorage.getItem("hl.speed") || 1),
  // microphone
  stream: null, capCtx: null, node: null, inLevel: 0, pending: [], guardUntil: 0, streaming: false,
  micId: localStorage.getItem("hl.mic") || "", micLabel: "",
  // speaker
  outCtx: null, analyser: null, queue: [], playing: null, turn: -1, audioEnded: true, spoken: [],
  nextIndex: 0, decoding: 0, hosts: null, host: null,
  outLevel: 0, level: 0, callTimer: null, call: null,
};

const SEND_FRAMES = 2;         // the microphone goes to the server 40 ms at a time (two 20 ms frames)

// ---- state ---------------------------------------------------------------------------------------------------------
const LABELS = {
  idle: "Tap the mic to talk", listening: "Listening…", hearing: "Hearing you · tap to send",
  thinking: "Thinking…", speaking: "Speaking · tap to interrupt", offline: "Reconnecting…",
};

function setState(state) {
  S.state = state;
  $("app").dataset.state = state;
  $("state-pill").textContent = LABELS[state] || state;
}

// ---- connection ----------------------------------------------------------------------------------------------------
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  S.ws = ws;
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "hello", persona: S.persona, today: S.today, voice: S.voice, speed: S.speed }));
  };
  ws.onmessage = (event) => onMessage(JSON.parse(event.data));
  ws.onclose = () => {
    S.ready = false;
    setState("offline");
    setTimeout(connect, 1500);
  };
}

function send(message) {
  if (S.ws && S.ws.readyState === WebSocket.OPEN) S.ws.send(JSON.stringify(message));
}

function onMessage(m) {
  switch (m.type) {
    case "ready":
      S.ready = true;
      S.persona = m.persona;
      $("today").textContent = dayLabel(m.today);
      selectPersona(m.login);
      setState(S.handsFree ? "listening" : "idle");
      break;
    case "partial":
      if (S.state === "hearing") showYou(m.text, false);   // (not a sentence heard while an answer is coming)
      break;
    case "speech_start":
      // The server heard speech start. While an answer is being worked out the screen stays on it (the page streams
      // then too, so the rep can carry on); talking over an answer being spoken ("Interrupt by talking", with a
      // headset) stops it, here and on the server.
      if (S.state === "thinking") break;
      if (S.state === "speaking") stopPlayback(true);
      showYou("", false);
      setState("hearing");
      break;
    case "speech_dropped":
      // Too little speech to be a question: a cough, a click, a word from across the room.
      if (S.state === "hearing") setState(m.busy ? "thinking" : "listening");
      if (!$("you").classList.contains("final")) showYou("", false);
      break;
    case "speech_end":
      if (S.state !== "thinking") chime(false);
      setState("thinking");
      break;
    case "heard":
      if (!m.busy && S.state !== "speaking") showYou(m.text, true);   // (an answer to it shows it anyway)
      break;
    case "ignored":
      // No answer for it. When another answer is still coming, or playing, the screen stays on that one.
      if (m.busy || S.state === "speaking") break;
      if (S.state === "thinking") setState(S.handsFree ? "listening" : "idle");
      if (m.reason === "unclear" || m.reason === "room") showYou("Didn’t catch that. Try again, a little closer to the mic?", false);
      else if (!$("you").classList.contains("final")) showYou("", false);
      break;
    case "answer":
      onAnswer(m);
      break;
    case "audio":
      onAudio(m);
      break;
    case "audio_end":
      if (m.turn === S.turn) {
        S.audioEnded = true;
        if (!S.playing) playNext();   // plays what's left, in order, or finishes
      }
      break;
    case "error":
      console.warn(m.message);
      break;
  }
}

// ---- answers -------------------------------------------------------------------------------------------------------
function onAnswer(m) {
  stopPlayback(false);
  S.turn = m.turn;
  S.audioEnded = false;
  S.nextIndex = 0;
  S.spoken = m.sentences || [];
  S.hosts = m.hosts || null;      // the podcast: who says each sentence
  showYou(m.source === "voice" ? m.heard : m.heard, true, m.corrected);
  renderAssistant(-1);
  renderChips(m.chips || []);
  renderCall(m.call);
  if (m.kind === "answer") renderCard(m);
  if (!S.spoken.length) {
    S.audioEnded = true;
    finishSpeaking();
  } else {
    setState("thinking");
  }
}

function showYou(text, final, corrected) {
  const el = $("you");
  el.classList.toggle("final", !!final);
  el.textContent = text ? (final ? `“${text}”` : text) : "";
  if (corrected) {
    const note = document.createElement("span");
    note.className = "heard-as";
    note.textContent = `Heard as: ${corrected}`;
    el.appendChild(note);
  }
}

function renderAssistant(current) {
  const box = $("assistant");
  box.innerHTML = "";
  if (current < 0) return;
  const start = Math.max(0, current - 1);
  const said = S.spoken.slice(start, current + 1);
  said.forEach((text, i) => {
    const at = start + i;
    const span = document.createElement("span");
    span.className = i === said.length - 1 ? "now" : "done";
    const host = S.hosts && S.hosts[at];
    if (host && (i === 0 || S.hosts[at - 1] !== host)) span.appendChild(el("span", "host", host));
    span.appendChild(document.createTextNode(text + " "));
    box.appendChild(span);
  });
}

function renderChips(chips) {
  const box = $("chips");
  box.innerHTML = "";
  chips.forEach((chip) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.textContent = chip.label;
    b.onclick = () => ask(chip.ask, "chip");
    box.appendChild(b);
  });
}

function renderCall(call) {
  S.call = call;
  const banner = $("call-banner");
  clearInterval(S.callTimer);
  if (!call) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  const outcomes = call.outcomes === 1 ? "1 outcome" : `${call.outcomes} outcomes`;
  $("call-text").textContent = `On call · ${call.name} · ${outcomes}`;
  const started = new Date(call.started);
  const tick = () => {
    const seconds = Math.max(0, Math.floor((Date.now() - started.getTime()) / 1000));
    $("call-timer").textContent = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
  };
  tick();
  S.callTimer = setInterval(tick, 1000);
}

function renderCard(m) {
  const card = $("card");
  card.className = "card";
  card.innerHTML = "";
  void card.offsetWidth;   // restart the entrance animation
  card.className = "card";
  if (m.cards) {
    const c = m.cards;
    const head = el("div", "store-head");
    head.appendChild(el("div", "card-kicker", sectionLabel(m)));
    const h = el("h2", null, c.name);
    h.appendChild(el("span", "key", c.key));
    head.appendChild(h);
    head.appendChild(el("div", "meta", [c.sm, c.visit, c.range].filter(Boolean).join(" · ")));
    card.appendChild(head);
    const tiles = el("div", "tiles");
    c.tiles.forEach((t) => {
      const tile = el("div", `tile sev-${t.severity}`);
      tile.appendChild(el("div", "t", t.title));
      tile.appendChild(el("div", "h", t.headline));
      if (t.caption) tile.appendChild(el("div", "c", t.caption));
      if (t.lines.length) {
        const ul = el("ul");
        t.lines.slice(0, 8).forEach((line) => ul.appendChild(el("li", `sev-${line.severity}`, line.text)));
        if (t.lines.length > 8) ul.appendChild(el("li", "sev-0", `+${t.lines.length - 8} more`));
        tile.appendChild(ul);
      }
      tiles.appendChild(tile);
    });
    card.appendChild(tiles);
    if (c.checklist && c.checklist.length) {
      const box = el("div", "checklist");
      box.appendChild(el("div", "t", "This call's checklist"));
      const ol = el("ol");
      c.checklist.forEach((item) => ol.appendChild(el("li", null, item.text)));
      box.appendChild(ol);
      card.appendChild(box);
    }
  } else {
    card.appendChild(markdown(m.reply || ""));
  }
  const note = (m.reply || "").split("\n\n").filter((p) => /^_.*_$/.test(p.trim())).pop();
  if (note) card.appendChild(el("div", "note", note.trim().replace(/^_|_$/g, "")));
}

function sectionLabel(m) {
  const names = { callstart: "Call started", callopen: "On call", next: "Your next call" };
  if (names[m.status]) return names[m.status];
  const s = { Brief: "Full brief", Before: "Before you go in", Call: "Call sheet", Priorities: "Priorities",
    LastVisit: "Last visit", KPIs: "KPIs at this store", Talk: "Talking points", Tills: "product_a at the tills",
    CoreRange: "Core range", Sales: "Till sales", Gaps: "Distribution gaps" };
  return s[m.section] || "Brief";
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

// A small Markdown reader for the agent's replies: paragraphs, bullets, numbered lines, **bold**, _italics_, 🔴.
function markdown(text) {
  const box = el("div", "md");
  const paragraphs = text.split(/\n\n+/).filter((p) => p.trim() && !/^_.*_$/.test(p.trim()));
  paragraphs.forEach((p, i) => {
    const lines = p.split("\n");
    if (lines.every((l) => /^\s*-\s+/.test(l))) {
      const ul = el("ul");
      lines.forEach((l) => ul.appendChild(inline(el("li"), l.replace(/^\s*-\s+/, ""))));
      box.appendChild(ul);
    } else if (lines.every((l) => /^\s*\d+\.\s+/.test(l))) {
      const ol = el("ol");
      lines.forEach((l) => ol.appendChild(inline(el("li"), l.replace(/^\s*\d+\.\s+/, ""))));
      box.appendChild(ol);
    } else {
      box.appendChild(inline(el("p", i === 0 ? "title" : null), lines.join(" ")));
    }
  });
  return box;
}

function inline(node, text) {
  const parts = text.split(/(\*\*[^*]+\*\*|_[^_]+_|🔴)/u);
  parts.forEach((part) => {
    if (!part) return;
    if (part.startsWith("**")) node.appendChild(el("strong", null, part.slice(2, -2)));
    else if (/^_.+_$/.test(part)) node.appendChild(el("em", null, part.slice(1, -1)));
    else if (part === "🔴") node.appendChild(el("span", "red", "●"));
    else node.appendChild(document.createTextNode(part));
  });
  return node;
}

// ---- speaking ------------------------------------------------------------------------------------------------------
function base64ToBuffer(b64) {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes.buffer;
}

async function onAudio(m) {
  if (m.turn !== S.turn) return;
  ensureOutput();
  S.decoding += 1;
  let buffer;
  try {
    buffer = await S.outCtx.decodeAudioData(base64ToBuffer(m.wav));
  } finally {
    S.decoding -= 1;
  }
  if (m.turn !== S.turn) return;
  S.queue.push({ buffer, index: m.index });
  S.queue.sort((a, b) => a.index - b.index);
  if (!S.playing) playNext();
}

function playNext() {
  let item = S.queue[0];
  // Sentences sent together can finish decoding out of order: wait for the next one while any is still decoding.
  if (item && item.index !== S.nextIndex && (S.decoding || !S.audioEnded)) item = null;
  if (!item) {
    S.playing = null;
    if (S.audioEnded && !S.decoding && !S.queue.length) finishSpeaking();
    return;
  }
  S.queue.shift();
  S.nextIndex = item.index + 1;
  const source = S.outCtx.createBufferSource();
  source.buffer = item.buffer;
  source.connect(S.analyser);
  source.onended = () => {
    if (S.playing === source) {
      S.playing = null;
      playNext();
    }
  };
  S.playing = source;
  // The podcast: a breath between sentences, a longer one when the other host takes over.
  const hosts = S.hosts;
  const handover = hosts && item.index > 0 && hosts[item.index] !== hosts[item.index - 1];
  S.host = hosts ? hosts[item.index] : null;
  setState("speaking");
  renderAssistant(item.index);
  source.start(S.outCtx.currentTime + (hosts ? (handover ? 0.32 : 0.06) : 0));
}

function finishSpeaking() {
  S.guardUntil = performance.now() + 450;   // let the room's echo die away before listening again
  setState(S.handsFree ? "listening" : "idle");
}

function stopPlayback(tellServer) {
  S.queue = [];
  if (S.playing) {
    S.playing.onended = null;
    try { S.playing.stop(); } catch (e) { /* already stopped */ }
    S.playing = null;
  }
  if (tellServer) {
    send({ type: "stop" });
    S.turn = -1;
  }
}

function ensureOutput() {
  if (S.outCtx) return;
  S.outCtx = new AudioContext();
  S.analyser = S.outCtx.createAnalyser();
  S.analyser.fftSize = 1024;
  S.analyser.connect(S.outCtx.destination);
}

function chime(up) {
  if (!S.outCtx) return;
  const t = S.outCtx.currentTime;
  [0, 0.09].forEach((delay, i) => {
    const osc = S.outCtx.createOscillator();
    const gain = S.outCtx.createGain();
    osc.type = "sine";
    osc.frequency.value = up ? [660, 990][i] : [880, 660][i];
    gain.gain.setValueAtTime(0, t + delay);
    gain.gain.linearRampToValueAtTime(0.06, t + delay + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + delay + 0.18);
    osc.connect(gain).connect(S.outCtx.destination);
    osc.start(t + delay);
    osc.stop(t + delay + 0.2);
  });
}

// ---- listening -----------------------------------------------------------------------------------------------------
// While it listens the page streams the microphone to the server, which tells speech from noise (Silero) and says when
// a sentence starts and ends ("speech_start", "speech_dropped", "speech_end"). The page shows the level and the state.
async function startMic(deviceId) {
  ensureOutput();
  if (S.outCtx.state === "suspended") await S.outCtx.resume();
  if (S.capCtx && deviceId === undefined) {
    if (S.capCtx.state === "suspended") await S.capCtx.resume();
    return;
  }
  stopMic();
  // Edge's automatic gain control lifts the room between questions, bringing chatter to within 6-10 dB of the speaker
  // (a test on 9 Nov 2026, with people talking nearby); without it the gap stays as it is in the room, and the server
  // can tell them apart. Off unless ?agc=1 (remembered; ?agc=0 turns it off again).
  const query = new URLSearchParams(location.search).get("agc");
  if (query === "0" || query === "1") localStorage.setItem("hl.agc", query === "0" ? "off" : "on");
  const agc = localStorage.getItem("hl.agc") === "on";
  const audio = { echoCancellation: true, noiseSuppression: true, autoGainControl: agc, channelCount: 1 };
  const wanted = deviceId === undefined ? S.micId : deviceId;
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      audio: wanted ? { ...audio, deviceId: { exact: wanted } } : audio,
    });
  } catch (error) {
    if (!wanted) throw error;
    S.stream = await navigator.mediaDevices.getUserMedia({ audio });   // the chosen microphone is gone: the default
  }
  const track = S.stream.getAudioTracks()[0];
  S.micLabel = track ? track.label : "";
  S.capCtx = new AudioContext({ sampleRate: 16000 });
  await S.capCtx.audioWorklet.addModule("/static/capture-worklet.js");
  const source = S.capCtx.createMediaStreamSource(S.stream);
  S.node = new AudioWorkletNode(S.capCtx, "capture", { numberOfOutputs: 1 });
  const mute = S.capCtx.createGain();
  mute.gain.value = 0;
  source.connect(S.node).connect(mute).connect(S.capCtx.destination);
  S.node.port.onmessage = (event) => onFrame(event.data);
  $("mic-name").textContent = S.micLabel || "Microphone";
  $("mic-meter").hidden = false;
  listMics();
}

function stopMic() {
  if (S.streaming) {
    send({ type: "mute" });
    S.streaming = false;
  }
  S.pending = [];
  if (S.node) {
    S.node.port.onmessage = null;
    S.node.disconnect();
    S.node = null;
  }
  if (S.stream) {
    S.stream.getTracks().forEach((t) => t.stop());
    S.stream = null;
  }
  if (S.capCtx) {
    S.capCtx.close();
    S.capCtx = null;
  }
}

async function listMics() {
  const select = $("mic-device");
  const mics = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
  const track = S.stream && S.stream.getAudioTracks()[0];
  const current = track && track.getSettings ? track.getSettings().deviceId : "";
  select.innerHTML = "";
  mics.forEach((d) => {
    const o = document.createElement("option");
    o.value = d.deviceId;
    o.textContent = d.label || "Microphone";
    o.selected = d.deviceId === current;
    select.appendChild(o);
  });
}

function onFrame(frame) {
  let sum = 0;
  for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
  S.inLevel = S.inLevel * 0.6 + Math.sqrt(sum / frame.length) * 0.4;
  // Stream while listening and while the answer is found (and while speaking only with "Interrupt by talking", for a
  // headset), once the reply's echo has died away; the server hears everything in between and decides what was speech.
  const open = S.handsFree && S.ready && performance.now() >= S.guardUntil
    && (S.state === "listening" || S.state === "hearing" || S.state === "thinking"
      || (S.bargeIn && S.state === "speaking"));
  if (!open) {
    if (S.streaming) {
      send({ type: "mute" });
      S.streaming = false;
      S.pending = [];
    }
    return;
  }
  if (!S.streaming) {
    send({ type: "listen", mic: S.micLabel || S.micId || "" });
    S.streaming = true;
    S.pending = [];
  }
  S.pending.push(toPcm16(frame));
  if (S.pending.length >= SEND_FRAMES) flush();
}

function toPcm16(frame) {
  const out = new Int16Array(frame.length);
  for (let i = 0; i < frame.length; i++) {
    const v = Math.max(-1, Math.min(1, frame[i]));
    out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
  }
  return out;
}

function flush() {
  if (!S.pending.length || !S.ws || S.ws.readyState !== WebSocket.OPEN) {
    S.pending = [];
    return;
  }
  const total = S.pending.reduce((n, a) => n + a.length, 0);
  const joined = new Int16Array(total);
  let at = 0;
  S.pending.forEach((a) => { joined.set(a, at); at += a.length; });
  S.ws.send(joined.buffer);
  S.pending = [];
}

function micLevel() {
  // 0 to 1 on a decibel scale, so a quiet microphone still shows: -55 dBFS (a quiet room) to -15 dBFS (talking close).
  const db = 20 * Math.log10(Math.max(S.inLevel, 1e-5));
  return Math.max(0, Math.min(1, (db + 55) / 40));
}

async function micPressed() {
  try {
    if (!S.capCtx) {
      await startMic();
      S.handsFree = true;
      chime(true);
      setState("listening");
      return;
    }
    if (S.state === "hearing") {
      send({ type: "done" });     // finished speaking: send it now, without waiting for the room to go quiet
      return;
    }
    if (S.state === "speaking" || S.state === "thinking") {
      stopPlayback(true);
      S.handsFree = true;
      S.guardUntil = 0;
      setState("listening");
      chime(true);
      return;
    }
    S.handsFree = !S.handsFree;   // off: onFrame tells the server to stop listening, and a half-heard sentence is dropped
    if (S.handsFree) chime(true);
    setState(S.handsFree ? "listening" : "idle");
  } catch (error) {
    console.error(error);
    $("state-pill").textContent = "Microphone blocked: allow it in the address bar";
  }
}

function ask(text, source) {
  const t = String(text || "").trim();
  if (!t) return;
  ensureOutput();
  if (S.outCtx.state === "suspended") S.outCtx.resume();
  stopPlayback(true);
  showYou(t, true);
  setState("thinking");
  send({ type: "text", text: t, source: source || "typed" });
}

// ---- the orb -------------------------------------------------------------------------------------------------------
const orb = $("orb");
const ctx = orb.getContext("2d");
const wave = new Float32Array(1024);

function outputLevel() {
  if (!S.analyser || !S.playing) return 0;
  S.analyser.getFloatTimeDomainData(wave);
  let sum = 0;
  for (let i = 0; i < wave.length; i++) sum += wave[i] * wave[i];
  return Math.sqrt(sum / wave.length);
}

function draw(time) {
  const dpr = window.devicePixelRatio || 1;
  const w = orb.clientWidth * dpr;
  const h = orb.clientHeight * dpr;
  if (orb.width !== w || orb.height !== h) { orb.width = w; orb.height = h; }
  const t = time / 1000;
  const state = S.state;
  let target = 0;
  if (state === "speaking") target = Math.min(1, outputLevel() * 6);
  else if (state === "hearing" || state === "listening") target = micLevel();
  S.level += (target - S.level) * 0.18;
  if (S.capCtx) $("mic-level").style.width = `${Math.round(micLevel() * 100)}%`;
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;
  const half = Math.min(w, h) / 2;
  const base = half * 0.5;
  const breathe = state === "idle" || state === "offline" ? 0.025 * Math.sin(t * 1.3) : 0;
  const r = base * (1 + breathe + S.level * 0.22);
  let colours = {
    idle: [[48, 234, 3], [0, 150, 110], 0.55],
    listening: [[48, 234, 3], [0, 180, 130], 0.95],
    hearing: [[110, 255, 60], [0, 200, 150], 1],
    thinking: [[64, 224, 208], [48, 234, 3], 0.95],
    speaking: [[90, 255, 40], [0, 194, 168], 1],
    offline: [[169, 180, 194], [60, 72, 90], 0.5],
  }[state] || [[48, 234, 3], [0, 150, 110], 0.7];
  if (state === "speaking" && S.host === "Sam") colours = [[40, 226, 214], [0, 140, 210], 1];   // the podcast's second host
  const [a, b, strength] = colours;
  const rgba = (c, alpha) => `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;

  // soft glow behind, fading out before the canvas's edge
  const glow = ctx.createRadialGradient(cx, cy, r * 0.5, cx, cy, half);
  glow.addColorStop(0, rgba(a, 0.26 * strength));
  glow.addColorStop(0.6, rgba(a, 0.06 * strength));
  glow.addColorStop(1, "rgba(11,15,20,0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(cx, cy, half, 0, Math.PI * 2);
  ctx.fill();

  const blob = (scale, spin, amp, phase) => {
    ctx.beginPath();
    const points = 120;
    for (let i = 0; i <= points; i++) {
      const ang = (i / points) * Math.PI * 2;
      const wob = Math.sin(ang * 3 + spin + phase) * amp + Math.sin(ang * 5 - spin * 1.4 + phase * 2) * amp * 0.55
        + Math.sin(ang * 2 + t * 0.6 + phase) * amp * 0.45;
      const rr = r * scale * (1 + wob);
      const x = cx + Math.cos(ang) * rr;
      const y = cy + Math.sin(ang) * rr;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
  };
  const spin = state === "thinking" ? t * 2.4 : t * 0.55;
  const amp = (state === "thinking" ? 0.045 : 0.022) + S.level * 0.06;

  // main body
  blob(1, spin, amp, 0);
  const body = ctx.createRadialGradient(cx - r * 0.3, cy - r * 0.35, r * 0.05, cx, cy, r * 1.05);
  body.addColorStop(0, rgba([196, 255, 160], strength));
  body.addColorStop(0.45, rgba(a, 0.95 * strength));
  body.addColorStop(1, rgba(b, 0.9 * strength));
  ctx.fillStyle = body;
  ctx.fill();

  // a second, lighter skin drifting the other way
  ctx.globalCompositeOperation = "lighter";
  blob(0.86, -spin * 1.3, amp * 1.2, 1.7);
  const skin = ctx.createRadialGradient(cx + r * 0.25, cy + r * 0.2, r * 0.1, cx, cy, r);
  skin.addColorStop(0, rgba(b, 0.35 * strength));
  skin.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = skin;
  ctx.fill();
  ctx.globalCompositeOperation = "source-over";

  // a ring that follows the voice while listening or speaking
  if (state === "listening" || state === "hearing" || state === "speaking") {
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(half * 0.94, r * (1.16 + S.level * 0.2)), 0, Math.PI * 2);
    ctx.strokeStyle = rgba(a, 0.16 + S.level * 0.45);
    ctx.lineWidth = 2 * dpr;
    ctx.stroke();
  }
  requestAnimationFrame(draw);
}

// ---- settings and start-up -----------------------------------------------------------------------------------------
function dayLabel(iso) {
  if (!iso) return "";
  const d = new Date(`${iso}T12:00:00`);
  return d.toLocaleDateString("en-IE", { weekday: "short", day: "numeric", month: "short" });
}

function selectPersona(login) {
  const select = $("persona");
  [...select.options].forEach((o) => { o.selected = o.value.toLowerCase() === String(login).toLowerCase(); });
}

async function boot() {
  setState("offline");
  const config = await (await fetch("/api/config")).json();
  S.config = config;
  const select = $("persona");
  config.personas.forEach((p) => {
    const o = document.createElement("option");
    o.value = p.login;
    o.textContent = p.team && p.team !== "Owner" ? `${p.name} · ${p.team}` : p.name;
    select.appendChild(o);
  });
  if (!S.persona) S.persona = config.default;
  select.onchange = () => {
    S.persona = select.value;
    stopPlayback(true);
    renderCall(null);
    renderChips([]);
    showYou("", false);
    renderAssistant(-1);
    send({ type: "hello", persona: S.persona, today: S.today, voice: S.voice, speed: S.speed });
  };
  const voices = $("voice");
  S.voice = S.voice || config.defaultVoice || "bf_emma";   // the server's default until one is picked in Settings
  config.voices.forEach((v) => {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = (config.voiceLabels || {})[v] || v.replace("bf_", "British female · ").replace("bm_", "British male · ");
    o.selected = v === S.voice;
    voices.appendChild(o);
  });
  voices.onchange = () => {
    S.voice = voices.value;
    localStorage.setItem("hl.voice", S.voice);
    send({ type: "settings", voice: S.voice });
  };
  $("speed").value = S.speed;
  $("speed-out").textContent = S.speed.toFixed(2);
  $("speed").oninput = () => {
    S.speed = Number($("speed").value);
    $("speed-out").textContent = S.speed.toFixed(2);
    localStorage.setItem("hl.speed", String(S.speed));
    send({ type: "settings", speed: S.speed });
  };
  $("barge").checked = S.bargeIn;
  $("barge").onchange = () => { S.bargeIn = $("barge").checked; };
  $("mic-device").onchange = async () => {
    S.micId = $("mic-device").value;
    localStorage.setItem("hl.mic", S.micId);
    try {
      await startMic(S.micId);
    } catch (error) {
      console.error(error);
      $("state-pill").textContent = "Couldn't open that microphone";
    }
  };
  $("today-input").value = S.today;
  $("today-input").onchange = () => {
    S.today = $("today-input").value;
    send({ type: "hello", persona: S.persona, today: S.today, voice: S.voice, speed: S.speed });
  };
  $("settings-btn").onclick = () => $("settings").classList.toggle("hidden");
  $("settings-close").onclick = () => $("settings").classList.add("hidden");
  $("data-note").textContent = config.dataNote;
  $("mic").onclick = micPressed;
  document.querySelector(".orb-wrap").onclick = micPressed;
  $("call-end").onclick = () => ask("end call", "chip");
  $("ask-form").onsubmit = (event) => {
    event.preventDefault();
    ask($("ask").value, "typed");
    $("ask").value = "";
  };
  document.addEventListener("keydown", (event) => {
    if (event.target && event.target.tagName === "INPUT") return;
    if (event.code === "Space") {
      event.preventDefault();
      micPressed();
    } else if (event.code === "Escape") {
      stopPlayback(true);
      setState(S.handsFree ? "listening" : "idle");
    }
  });
  renderChips([
    { label: "My calls today", ask: "my calls today" },
    { label: "Next store", ask: "next store" },
    { label: "How am I doing?", ask: "how am I doing" },
    { label: "League table", ask: "league table" },
    { label: "Today's podcast", ask: "play my podcast" },
  ]);
  requestAnimationFrame(draw);
  connect();
}

boot();
