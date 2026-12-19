/* GestureFlow front end.
 * Camera -> MediaPipe Hands (in the browser) -> landmarks -> POST /api/predict -> letter.
 * Frames are mirrored before detection, like the data collector, so the
 * Left/Right labels match the ones the model was trained with.
 */
(() => {
  'use strict';

  const API = String(window.GF_API || '').replace(/\/+$/, '');   // set in config.js
  const WINDOW = 3;        // recent frames used to steady the letter
  const AGREE = 2;         // how many of them must agree
  const HOLD_MS = 350;     // hold a sign this long to add it to the word
  const MAX_FPS = 60;
  const RING_LEN = 565.5;
  const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

  const $ = (id) => document.getElementById(id);
  const el = {
    stage: $('stage'), view: $('view'), cam: $('cam'), startBtn: $('startBtn'), stopBtn: $('stopBtn'),
    camError: $('camError'), status: $('status'), letter: $('letter'), ring: $('ringFg'),
    message: $('message'), word: $('word'), conf: $('conf'), confFill: $('confFill'), confPct: $('confPct'),
  };
  const ctx = el.view.getContext('2d');
  const session = 's' + Math.random().toString(36).slice(2, 10);

  let health = null, hands = null, stream = null, running = false, busy = false, lastSent = 0;
  let history = [], heldLetter = null, heldSince = 0, locked = false, word = '';

  // ---- server ---------------------------------------------------------------
  async function loadHealth() {
    try {
      const res = await fetch(API + '/api/health', { cache: 'no-store' });
      if (!res.ok) throw new Error(res.status);
      health = await res.json();
      el.status.hidden = true;
    } catch (err) {
      health = null;
      showServerDown();
      setTimeout(loadHealth, 5000);   // a sleeping hosted server needs a moment: keep trying
    }
  }

  function showServerDown() {
    el.status.hidden = false;
    el.status.textContent = 'Can\u2019t reach the server (a hosted one may take a minute to wake up). Locally, start it with: Backend\\.venv\\Scripts\\python.exe Backend\\gesture_api.py';
  }

  function showCamError(text) {
    el.camError.hidden = !text;
    el.camError.textContent = text || '';
  }

  // ---- camera + MediaPipe -----------------------------------------------------
  function ensureHands() {
    if (hands) return hands;
    if (typeof Hands === 'undefined') throw new Error('hand tracking files did not load');
    hands = new Hands({ locateFile: (f) => 'vendor/mediapipe-hands/' + f });
    hands.setOptions({ maxNumHands: 2, modelComplexity: 0, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    hands.onResults(onResults);
    return hands;
  }

  async function startCamera() {
    showCamError('');
    el.startBtn.disabled = true;
    el.startBtn.textContent = 'Starting\u2026';
    try {
      const h = ensureHands();
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
      el.cam.srcObject = stream;
      await el.cam.play();
      el.view.width = el.cam.videoWidth || 640;
      el.view.height = el.cam.videoHeight || 480;
      await h.initialize();
      el.stage.classList.add('live');
      el.stopBtn.hidden = false;
      running = true;
      fetch(API + '/api/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session }) }).catch(() => {});
      loop();
    } catch (err) {
      stopCamera();
      const name = err && err.name;
      showCamError(name === 'NotAllowedError' || name === 'SecurityError' ? 'Camera access was blocked. Allow it in the address bar and try again.'
        : name === 'NotFoundError' ? 'No camera found.'
        : 'Could not start the camera: ' + (err && err.message ? err.message : err));
    } finally {
      el.startBtn.disabled = false;
      el.startBtn.textContent = 'Start camera';
    }
  }

  function stopCamera() {
    running = false;
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    el.cam.srcObject = null;
    el.stage.classList.remove('live');
    el.stopBtn.hidden = true;
    resetReading('');
  }

  async function loop() {
    if (!running) return;
    if (el.cam.readyState >= 2) {
      ctx.save();
      ctx.translate(el.view.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(el.cam, 0, 0, el.view.width, el.view.height);
      ctx.restore();
      try { await hands.send({ image: el.view }); } catch (e) { /* skip a bad frame */ }
    }
    requestAnimationFrame(loop);
  }

  // ---- results ----------------------------------------------------------------
  function drawHands(list) {
    const w = el.view.width, h = el.view.height;
    ctx.lineWidth = 3;
    list.forEach((lm) => {
      ctx.strokeStyle = 'rgba(255,250,240,.95)';
      ctx.beginPath();
      CONNECTIONS.forEach(([a, b]) => { ctx.moveTo(lm[a].x * w, lm[a].y * h); ctx.lineTo(lm[b].x * w, lm[b].y * h); });
      ctx.stroke();
      ctx.fillStyle = '#558a5f';
      lm.forEach((p) => { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, 4, 0, 6.2832); ctx.fill(); });
    });
  }

  const pts = (lm) => lm.map((p) => [+p.x.toFixed(6), +p.y.toFixed(6), +p.z.toFixed(6)]);

  function onResults(res) {
    const lms = res.multiHandLandmarks || [];
    drawHands(lms);
    if (!lms.length) { resetReading('Show your hand to the camera'); scheduleAutoSpeak(); return; }
    cancelAutoSpeak();

    const worlds = res.multiHandWorldLandmarks || [];
    const sides = res.multiHandedness || [];
    const now = performance.now();
    if (busy || now - lastSent < 1000 / MAX_FPS) return;

    const payload = { session, hands: [] };
    lms.forEach((lm, i) => {
      if (worlds[i] && sides[i]) payload.hands.push({ side: sides[i].label, landmarks: pts(lm), world: pts(worlds[i]) });
    });
    if (!payload.hands.length) return;

    busy = true; lastSent = now;
    fetch(API + '/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
      .then((r) => r.json())
      .then(showPrediction)
      .catch(showServerDown)
      .finally(() => { busy = false; });
  }

  function resetReading(msg) {
    history = []; heldLetter = null; locked = false;
    setLetter('?', true);
    el.message.className = 'message';
    el.message.textContent = msg || '\u00a0';
    setRing(0);
    setConf(null);
  }

  function setConf(p) {   // p = 0..1, or null when nothing is detected
    const has = typeof p === 'number';
    el.confPct.textContent = has ? Math.round(p * 100) + '%' : '--';
    el.confFill.style.width = has ? (p * 100).toFixed(1) + '%' : '0';
    el.conf.classList.toggle('low', has && p < 0.6);
  }

  function setLetter(l, idle) {
    if (el.letter.textContent !== l) {
      el.letter.textContent = l;
      el.letter.classList.add('pop');
      setTimeout(() => el.letter.classList.remove('pop'), 140);
    }
    el.letter.classList.toggle('idle', !!idle);
  }
  function setRing(f) { el.ring.style.strokeDashoffset = String(RING_LEN * (1 - Math.max(0, Math.min(1, f)))); }

  function showPrediction(r) {
    if (r.error) return;
    if (r.status === 'no_hand') return resetReading('Show your hand to the camera');
    if (r.status === 'not_ready') { el.message.textContent = 'Hold still\u2026'; return; }

    history.push(r.accepted ? { l: r.letter, p: r.confidence } : null);
    if (history.length > WINDOW) history.shift();
    const counts = {};
    history.forEach((h) => { if (h) counts[h.l] = (counts[h.l] || 0) + 1; });
    const best = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    const steady = best && best[1] >= Math.min(AGREE, history.length) ? best[0] : null;
    setConf(r.confidence);

    if (!r.accepted) {
      setLetter('?', true); setRing(0); heldLetter = null;
      const both = (r.expected_hands || []).includes('both');
      el.message.className = 'message warn';
      el.message.textContent = both ? 'Try that one with both hands' : 'Try that one with just your right hand';
      return;
    }

    el.message.className = 'message';
    // Show the letter the moment it is seen; the hold timer starts at once too.
    // Only adding it to the word waits for a steady reading.
    const current = steady || r.letter;
    setLetter(current, false);
    el.message.textContent = '\u00a0';

    const now = performance.now();
    if (current !== heldLetter) { heldLetter = current; heldSince = now; locked = false; }
    if (locked) { setRing(1); return; }
    const f = (now - heldSince) / HOLD_MS;
    setRing(f);
    if (f >= 1 && steady === current) { addLetter(current); locked = true; }
  }

  // ---- word -------------------------------------------------------------------
  function renderWord() { el.word.textContent = word; }
  function addLetter(l) { word += l; hint(''); renderWord(); cancelAutoSpeak(); }

  // Auto mode: the word is finished when the hand leaves the camera for a moment (or Space is pressed).
  // Then fix it if needed and say it. Showing the hand again before that cancels it.
  const AUTO_PAUSE_MS = 1500;
  let autoTimer = null;
  function cancelAutoSpeak() { clearTimeout(autoTimer); autoTimer = null; }
  function scheduleAutoSpeak() {
    if (autoTimer || !auto || !word.trim() || word.endsWith(' ')) return;
    autoTimer = setTimeout(() => { autoTimer = null; finishWord(); }, AUTO_PAUSE_MS);
  }

  // ---- voice: male Indian English first ---------------------------------------
  const MALE_IN = ['prabhat', 'ravi', 'rishi', 'hemant', 'madhur', 'kabir', 'arjun', 'aarav'];   // best first
  const FEMALE = /neerja|heera|veena|kalpana|priya|aditi|swara|shruti|lekha/i;
  let indianVoices = [], voice = null;

  const isIndian = (v) => /^en[-_]IN$/i.test(v.lang);

  function pickVoice(all) {
    const indian = all.filter(isIndian);
    const saved = localStorage.getItem('gf-voice');
    let male = null;
    for (const n of MALE_IN) {
      male = indian.find((v) => v.name.toLowerCase().includes(n) && !FEMALE.test(v.name));
      if (male) break;
    }
    return indian.find((v) => v.name === saved)   // the one you chose
      || male                                     // a male en-IN voice (Prabhat, then Ravi, ...)
      || indian[0]                                // any en-IN voice
      || null;                                    // browser default
  }

  function renderVoices() {
    $('voiceNote').textContent = 'Voice: ' + (voice ? voice.name : indianVoices.length ? '' : 'browser default (no Indian English voice found)');
    const list = $('voiceList');
    list.textContent = '';
    indianVoices.forEach((v) => {
      const b = document.createElement('button');
      b.type = 'button'; b.setAttribute('role', 'menuitemradio');
      b.setAttribute('aria-checked', String(v === voice));
      b.textContent = v.name.replace(/^Microsoft\s+/, '').replace(/\s*-\s*English \(India\)/, '');
      b.title = v.name;
      b.addEventListener('click', () => {
        voice = v; localStorage.setItem('gf-voice', v.name);
        renderVoices(); menu(false, true); speak('Hello');
      });
      list.appendChild(b);
    });
  }

  function loadVoices() {
    if (!('speechSynthesis' in window)) { $('voiceNote').textContent = 'Voice: speech not supported'; return; }
    const all = speechSynthesis.getVoices();
    indianVoices = all.filter(isIndian);
    voice = pickVoice(all);
    renderVoices();
  }
  if ('speechSynthesis' in window) {
    speechSynthesis.addEventListener('voiceschanged', loadVoices);   // voices arrive late in Chrome / Edge
    loadVoices();
  }

  function speak(text) {
    if (!text.trim() || !('speechSynthesis' in window)) return;
    const u = new SpeechSynthesisUtterance(text.trim().toLowerCase());
    u.lang = 'en-IN'; u.rate = 0.95; u.pitch = 1;
    try { if (voice) u.voice = voice; } catch (e) { /* fall back to lang en-IN */ }
    speechSynthesis.cancel(); speechSynthesis.speak(u);
  }

  // Local word lists (served with the page, no internet): English words + common names.
  let dictionary = null;
  let byLength = [];        // dictionary words grouped by length, for fast correction
  let rank = new Map();     // common words, most common first (breaks ties between fixes)
  Promise.all(['words.txt', 'names.txt', 'common.txt'].map((f) => fetch(f).then((r) => (r.ok ? r.text() : ''), () => '')))
    .then(([words, names, common]) => {
      const list = (words + '\n' + names).split(/\s+/).filter(Boolean);
      if (list.length < 1000) return;
      dictionary = new Set(list);
      dictionary.forEach((w) => { (byLength[w.length] = byLength[w.length] || []).push(w); });
      common.split(/\s+/).filter(Boolean).forEach((w, i) => { if (!rank.has(w)) rank.set(w, i); });
    });
  const isWord = (w) => !!dictionary && dictionary.has(w.trim().toLowerCase());

  // ---- auto-correct -----------------------------------------------------------
  // Letters the model tends to mix up are cheap to swap (half an edit).
  const CONFUSED = new Set(['mn', 'rt', 'uv', 'co', 'ef']);
  const subCost = (a, b) => (a === b ? 0 : CONFUSED.has(a < b ? a + b : b + a) ? 0.5 : 1);

  // Edit distance with insert / delete / swap-neighbours at 1, confusable swaps at 0.5.
  function distance(a, b, limit) {
    const n = a.length, m = b.length;
    let prev2 = null, prev = Array.from({ length: m + 1 }, (_, j) => j);
    for (let i = 1; i <= n; i++) {
      const cur = [i];
      let best = i;
      for (let j = 1; j <= m; j++) {
        let d = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + subCost(a[i - 1], b[j - 1]));
        if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d = Math.min(d, prev2[j - 2] + 1);
        cur[j] = d;
        if (d < best) best = d;
      }
      if (best > limit) return Infinity;
      prev2 = prev; prev = cur;
    }
    return prev[m];
  }

  // Closest real word within 1-2 edits, or null. Short words are left alone.
  function suggest(raw) {
    const w = raw.trim().toLowerCase();
    if (!dictionary || w.length < 3) return null;
    const limit = w.length >= 5 ? 2 : 1;
    let best = null;
    for (let len = Math.max(1, w.length - 2); len <= w.length + 2; len++) {
      for (const c of byLength[len] || []) {
        const d = distance(w, c, limit);
        if (d > limit) continue;
        const r = rank.has(c) ? rank.get(c) : 1e6;
        const key = [d, r, Math.abs(len - w.length)];
        if (!best || key[0] < best.key[0] || (key[0] === best.key[0] && (key[1] < best.key[1] || (key[1] === best.key[1] && key[2] < best.key[2])))) best = { word: c, key };
      }
    }
    return best ? best.word : null;
  }

  let hintTimer = null;
  function hint(text) {
    clearTimeout(hintTimer);
    $('hint').hidden = !text;
    $('hint').textContent = text || '';
    if (text) hintTimer = setTimeout(() => hint(''), 3000);
  }

  // Auto mode: a space finishes a word. Read it aloud only if it is a real word.
  let auto = localStorage.getItem('gf-speech') === 'auto';
  function setMode(isAuto) {
    auto = isAuto;
    cancelAutoSpeak();
    localStorage.setItem('gf-speech', auto ? 'auto' : 'manual');
    $('autoBtn').setAttribute('aria-checked', String(auto));
    $('manualBtn').setAttribute('aria-checked', String(!auto));
  }
  function menu(open, focusBack) {
    $('modeMenu').hidden = !open;
    $('modeBtn').setAttribute('aria-expanded', String(open));
    if (!open && focusBack) $('modeBtn').focus();
  }
  $('modeBtn').addEventListener('click', () => menu($('modeMenu').hidden));
  $('manualBtn').addEventListener('click', () => { setMode(false); menu(false, true); });
  $('autoBtn').addEventListener('click', () => { setMode(true); menu(false, true); });
  document.addEventListener('click', (e) => { if (!$('split').contains(e.target)) menu(false); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('modeMenu').hidden) menu(false, true); });
  setMode(auto);

  // Close the current word: swap in a close real word if it is misspelt, say it in Auto mode.
  function finishWord(addSpace) {
    cancelAutoSpeak();
    if (!word || word.endsWith(' ')) return;
    const parts = word.split(' ');
    let last = parts.pop();
    let spoken = null;
    hint('');
    if (!dictionary) {
      if (auto) hint('Word list not loaded, not spoken');
    } else if (isWord(last)) {
      spoken = last;
    } else {
      const fix = suggest(last);
      if (fix) {
        hint(`Fixed ${last} \u2192 ${fix.toUpperCase()}`);
        last = fix.toUpperCase(); spoken = last;
        word = parts.concat(last).join(' ');
      } else if (auto) {
        hint('Not a word, not spoken');
      }
    }
    if (auto && spoken) speak(spoken);
    if (addSpace !== false) word += ' ';
    renderWord();
  }
  $('spaceBtn').addEventListener('click', () => finishWord(true));
  $('backBtn').addEventListener('click', () => { cancelAutoSpeak(); word = word.slice(0, -1); hint(''); renderWord(); });
  $('clearBtn').addEventListener('click', () => { cancelAutoSpeak(); word = ''; hint(''); renderWord(); });
  $('speakBtn').addEventListener('click', () => speak(word));

  el.startBtn.addEventListener('click', startCamera);
  el.stopBtn.addEventListener('click', stopCamera);
  window.addEventListener('beforeunload', () => { if (stream) stream.getTracks().forEach((t) => t.stop()); });

  // for automated checks
  window.__gf = {
    get word() { return word; },
    set word(v) { word = v; renderWord(); },
    suggest, isWord, addLetter, get ready() { return !!dictionary; },
  };

  setRing(0);
  loadHealth();
  try { ensureHands().initialize().catch(() => {}); } catch (e) { /* loaded on Start camera instead */ }   // warm up so the camera starts detecting at once
})();
