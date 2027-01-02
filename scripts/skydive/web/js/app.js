'use strict';
const $ = (id) => document.getElementById(id);
const svg = (name) => '<svg aria-hidden="true"><use href="#i-' + name + '"></use></svg>';
document.querySelectorAll('[data-i]').forEach((i) => (i.outerHTML = svg(i.dataset.i)));
function localNotice(text) {
  return ui.notices && Object.hasOwn(ui.notices, text) ? ui.notices[text] : text;
}
function el(tag, text, klass) {
  const n = document.createElement(tag);
  if (klass) n.className = klass;
  if (text !== undefined) n.textContent = text;
  return n;
}
function btn(text, run, klass) {
  const n = el('button', text, klass);
  n.onclick = run;
  return n;
}
const fmt = (v, k = 1) => (Math.abs(v) < 0.5 * 10 ** -k ? (0).toFixed(k) : Number(v).toFixed(k));
const sign = (v) => (v >= 0.05 ? '+' : '') + fmt(v);
const vec = (v, fn = (x) => fmt(x)) => v.map(fn).join(' / ');
const phases = {
  accepted: ui.accepted,
  planning: ui.planning,
  executing: ui.executing,
  finishing: ui.scoring,
  done: ui.done,
  unknown: ui.unknown,
  failed: ui.failed,
  rejected: ui.rejected,
};
const modes = { offline: ui.offline, low: ui.low, medium: ui.medium, realtime: ui.realtime };
let state = null,
  mm = 10,
  deg = 5,
  sending = false,
  network = true,
  uncertain = null,
  revision = '',
  lastReceipt = '',
  shownRun = '',
  shownControls = '',
  localError = '',
  pictured = {},
  bigCam = null;
const editor = $('editor');
const starPrompt = $('starPrompt');
const starDismissed = 'ruabench.starDismissed';
try {
  if (sessionStorage.getItem(starDismissed)) starPrompt.remove();
} catch {
  // Storage can be disabled in the operator's browser.
}
starPrompt.querySelector('button').onclick = starPrompt.querySelector('a').onclick = () => {
  starPrompt.remove();
  try {
    sessionStorage.setItem(starDismissed, '1');
  } catch {
    // Dismissal still lasts for this page.
  }
};

function metrics(id, names, values) {
  const n = $(id);
  n.replaceChildren();
  values.forEach((x, i) => n.append(el('em', names[i]), fmt(x)));
}
function banner(text, kind = '', action = null) {
  const h = $('notice');
  h.hidden = !text;
  if (h.dataset.value === text) return;
  h.dataset.value = text;
  h.className = kind;
  h.replaceChildren(el('span', text));
  if (action) h.append(btn(ui.startEpisodeLabel, action, 'small'));
}

function taskTitle(s) {
  const chinese = document.documentElement.lang === 'zh-CN';
  return s.instruction || (chinese && s.task_label_zh) || s.task_label;
}
function display(s, images) {
  const controls = JSON.stringify([s.run, s.arm, s.commands, s.references, s.dual, s.planning_obstacles]);
  if (shownControls !== controls) {
    shownControls = controls;
    configureControls(s);
  }
  const samples = s.history.filter(r => r.arm === s.arm && r.data?.point_mm).slice(0, 3);
  const context = JSON.stringify([s.run, s.arm]);
  if (shownRun !== context) {
    setKeys(false);
    picked = null;
    selectedId = samples[0]?.id || '';
    if(shownRun) editor.value='';
    shownRun = context;
    lastReceipt = '';
    uncertain = null;
    pictured = {};
    hint();
    $('probeLabel').textContent = ui.pickHelp;
    for (const name of ['external', 'wrist']) {
      $(name).hidden = true;
      $(name + 'Stamp').textContent = ui.waitingForFrames;
    }
    if (bigCam) dismiss();
  }
  const ready = s.phase === 'ready',
    active = ready && !s.stale;
  document.querySelector('.taskid').textContent = s.task || ui.task;
  const heading = document.querySelector('.taskline h1');
  heading.textContent = heading.title = taskTitle(s) || ui.selectTask;
  $('mode').textContent = modes[s.mode];
  $('episode').textContent = s.episode ? ui.episode + s.episode.slice(0, 6) : ui.newSession;
  const ended = s.phase === 'ended';
  $('linkLabel').textContent = active
    ? ui.connected
    : s.phase === 'loading'
      ? ui.loading
      : ended
        ? ui.ended
        : ready
          ? ui.staleView
          : s.phase === 'idle'
            ? ui.idle
            : ui.disconnected;
  $('link').className = 'badge ' + (active ? 'good' : s.phase === 'error' || ready ? 'bad' : 'wait');
  $('phase').textContent = s.busy
    ? phases[s.history[0]?.phase] || ui.working
    : active
      ? s.mode === 'offline'
        ? ui.ready
        : ui.running
      : $('linkLabel').textContent;
  $('reset').lastChild.textContent = ['idle', 'ended', 'error'].includes(s.phase) ? ui.start : ui.reset;
  $('budget').textContent = s.budget ? '/ ' + s.budget + ' s' : 's';
  const remaining = Math.max(0,(s.budget || 0) - (s.pose?.sim_s || 0));
  $('remaining').hidden = !ready || !s.budget || s.mode === 'offline';
  $('remaining').textContent = ui.timeLeft + Math.ceil(remaining) + ' s';
  $('remaining').classList.toggle('urgent', remaining <= 25);
  $('sim').textContent = fmt(s.pose?.sim_s || 0, 2);
  $('sessionNote').textContent =
    ui.seedLabel +
    s.seed +
    '  /  ' +
    (s.mode === 'offline' ? ui.offlineClock : ui.continuousClock) +
    '  /  ' +
    (s.gpu != null ? 'GPU ' + s.gpu : ui.newSession);
  $('waypoints').textContent = ui.waypoints + (s.waypoints || []).join(' · ');
  let msg = s.message || '';
  if (s.phase === 'loading') msg += ui.waiting + Math.floor(Date.now() / 1000 - s.started) + ui.s;
  if (ended) {
    const st = s.status || {},
      r = s.report || {};
    msg =
      ui.episodeEnded +
      (r.valid === false ? ui.invalidEpisode : (r.success ?? st.success) ? ui.taskComplete : ui.taskIncomplete) +
      ' · ' +
      (r.outcome || st.outcome || ui.awaitingResult) +
      (r.valid !== false && (r.score ?? st.score) != null ? ui.score + (r.score ?? st.score) : '');
  }
  if (ready && s.stale) msg = ui.staleWarning;
  banner(msg, s.phase === 'error' || (ready && s.stale) ? 'bad' : '', s.phase === 'idle' ? reset : null);
  if (s.pose) {
    metrics('position', 'XYZ', s.pose.position_mm);
    metrics('orientation', 'RPY', s.pose.rpy_deg);
    $('gap').textContent = s.pose.hand_deg ? touchText(s.pose) : s.pose.gripper_mm != null ? fmt(s.pose.gripper_mm) : '—';
    $('gripRange').textContent = '0 – ' + s.max_width + ' mm';
    $('readPose').title = ui.stateSample + fmt(s.pose.sim_s, 3) + ' s';
  } else {
    $('position').textContent = 'X —　Y —　Z —';
    $('orientation').textContent = 'R —　P —　Y —';
    $('gap').textContent = '—';
  }
  paintPair(s, images);
  for (const name of ['external', 'wrist']) {
    const stamp = $(name + 'Stamp');
    if (pictured[name]) {
      const f = pictured[name],
        stale = s.stale || !ready;
      stamp.textContent = (stale ? ui.staleFrame : '') + '#' + f.frame + ' · ' + fmt(f.time, 2) + ' s';
      stamp.className = 'stamp ' + (stale ? 'bad' : '');
      stamp.title = ui.capturedAt + fmt(f.time, 3) + ui.sReceived + fmt(s.age || 0, 1) + ui.sAgo;
    }
  }
  if (samples.length && samples[0].id !== selectedId) {
    picked = samples[0];
    selectedId = picked.id;
  }
  const key = samples.map(r => r.id).join('|');
  const root = $('samples');
  if (root.dataset.key !== key) {
    root.dataset.key = key;
    root.replaceChildren();
    if (!samples.length) root.append(el('small',ui.pickFixed));
    for (const item of samples) {
      const d=item.data;
      const row = supports(s,'approach')?btn(undefined,()=>{picked=item;updateApproach()},'sample'):el('div',undefined,'sample');
      row.dataset.id=item.id;
      row.append(el('small',d.camera==='wrist'?ui.wrist:ui.global),
        el('code',d.point_mm.map(x => fmt(x,1)).join('   ')),
        el('small',fmt(d.captured_sim_s ?? d.pose.sim_s, 2)+' s'));
      root.append(row);
    }
  }
  $('inputStatus').textContent = ready && s.pose
    ? (s.pose.gripper_mm == null ? s.pose.tool+' · ' : ui.gripperLabelShort + fmt(s.pose.gripper_mm,1) + ' mm · ') + (s.busy ? ui.executing : s.stale ? ui.staleView : ui.readyLabel)
    : ui.baseHint;
  drawHand(s);
  receipt(s.history);
  lock();
}
async function poll() {
  try {
    const {s, parts} = await readView(revision);
    // Closing a simulation restores the idle phase but keeps the previous run ID.
    if (starPrompt.isConnected) {
      if (s.phase !== 'idle' || s.run !== 'idle') starPrompt.remove();
      else if (starPrompt.hidden) starPrompt.hidden = false;
    }
    s.message = localNotice(s.message);
    for (const item of s.history) if (item.error) item.error = localNotice(item.error);
    if (uncertain && s.episode === uncertain.ep) {
      try {
        await request('/action/' + uncertain.id);
        uncertain = null;
        hint();
      } catch (e) {
        if (e.rejected) hint(ui.unknownAction);
      }
    }
    const images = await decodeView(s, parts);
    try {
      state = s;
      network = true;
      display(s, images);
      revision = s.revision;
    } finally {
      images?.forEach(image => image.close());
    }
  } catch (e) {
    starPrompt.remove();
    network = false;
    revision = '';
    resetVideo();
    lock();
    banner(e.message === ui.codecError ? e.message : ui.serviceError, 'bad');
    $('linkLabel').textContent = ui.disconnectedLabel;
    $('link').className = 'badge bad';
    for (const name of ['external', 'wrist']) {
      $(name + 'Stamp').textContent = ui.oldFrame;
      $(name + 'Stamp').className = 'stamp bad';
    }
    if (!(e instanceof TypeError)) console.error(e);
  } finally {
    setTimeout(poll, network ? 0 : 1100);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  $('language').onclick = () => {
    const url = new URL(location.href);
    url.searchParams.set('lang', document.documentElement.lang === 'en' ? 'zh' : 'en');
    location.assign(url);
  };
  lock();
  poll();
});
