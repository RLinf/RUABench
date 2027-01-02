'use strict';
function sessionInfo() {
  if (!state) return;
  const n = show((state.task || ui.task) + ui.currentEpisode);
  n.append(
    el('h3', ui.taskObjective),
    el('p', taskTitle(state) || ui.awaitInstruction),
  );
  n.append(
    el('h3', ui.controls),
    el(
      'p',
      ui.axisHelp,
    ),
    el(
      'p',
      ui.modeHelp,
    ),
  );
  if (state.camera_sources) {
    const sources = state.camera_sources;
    const preview = state.preview === 'compact' ? ui.compact320240 : ui.standard640480;
    n.append(
      el('h3', ui.cameraSources),
      el('p', ui.globalCameraLabel + sources.external + ui.wristCameraLabel + sources.wrist + ' · ' + preview + ' · ' + [state.codec?.toUpperCase(), state.encoder].filter(Boolean).join(' / ')),
      el('p', ui.streamHelp),
    );
  }
  n.append(
    el('h3', ui.runDetails),
    el(
      'pre',
      JSON.stringify(
        {
          task: state.task,
          entry_id: state.entry_id,
          arm: state.arm,
          arms: state.arms,
          dual: state.dual,
          planning_obstacles: state.planning_obstacles,
          commands: state.commands,
          hand_names: state.hand_names,
          arm_names: state.arm_names,
          seed: state.seed,
          episode: state.episode,
          mode: state.mode,
          robot: state.robot,
          cameras: state.cameras,
          camera_sources: state.camera_sources,
          preview: state.preview,
          codec: state.codec,
          encoder: state.encoder,
          encoder_settings: state.encoder_settings,
          frame: state.frame,
          captured_sim_s: state.captured_sim_s,
          view_pose: state.view_pose,
          initial: state.initial,
          current: state.pose,
          waypoints: state.waypoints,
          report: state.report,
        },
        null,
        2,
      ),
    ),
  );
}
$('taskhelp').onclick = $('details').onclick = sessionInfo;
async function session(operation, mode, seed, run, task = state.task, tactile = state.tactile || false) {
  if (operation === 'start') starPrompt.remove();
  dismiss();
  hint();
  try {
    await request('/session', { operation, run, mode, seed, task, tactile });
    revision = '';
  } catch (e) {
    hint(e.message);
  }
}
function reset() {
  if (!state) return;
  const { mode, seed, run, phase } = state;
  if (['idle', 'error', 'ended'].includes(phase)) return $('setup').click();
  confirmAction(
    ui.resetThisEpisode,
    ui.resetWarning + seed + ui.restartWith + state.task + ui.period,
    ui.confirmReset,
    () => session('start', mode, seed, run),
  );
}
$('reset').onclick = reset;
$('setup').onclick = () => {
  const n = show(ui.session),
    run = state.run;
  const mode = el('select'),
    seed = el('input');
  Object.entries(modes).forEach(([k, v]) => mode.append(new Option(v, k)));
  mode.value = state.mode;
  seed.type = 'number';
  seed.min = 0;
  seed.max = 2147483647;
  seed.value = state.seed;
  const label = (text, control) => {
    const l = el('label', text);
    l.append(control);
    n.append(l);
  };
  const taskSelect = el('select'), search = el('input');
  search.type = 'search';
  search.placeholder = ui.searchByTaskNameOrId;
  label(ui.searchTasks, search);
  label(ui.task, taskSelect);
  const catalog = el('div'), status = el('p'), reload = btn(ui.refreshList, () => load(true), 'quiet');
  catalog.id = 'catalogRow';
  status.id = 'catalogStatus';
  catalog.append(status, reload);
  n.append(catalog);
  let tasks = [], selected = state.task;
  taskSelect.onchange = () => { selected = taskSelect.value; };
  function filter() {
    const term = search.value.trim().toLowerCase();
    const rows = tasks.filter(t => (t.id + ' ' + t.label).toLowerCase().includes(term));
    taskSelect.replaceChildren(...rows.map(t => new Option(t.id === t.label ? t.id : t.id + ' · ' + t.label, t.id)));
    if (rows.some(t => t.id === selected)) taskSelect.value = selected;
    taskSelect.disabled = !rows.length;
    status.textContent = rows.length ? ui.matchCount + rows.length + ' / ' + tasks.length + ui.configurations : ui.noMatchingTasks;
    a.lastChild.disabled = !rows.length || state.phase === 'loading' || run !== state.run;
  }
  search.oninput = filter;
  async function load(refresh) {
    reload.disabled = taskSelect.disabled = search.disabled = a.lastChild.disabled = true;
    status.textContent = ui.loadingTasks;
    try {
      tasks = await request('/tasks', { refresh });
      for (const entry of tasks) {
        if (document.documentElement.lang === 'zh-CN' && entry.label_zh) entry.label = entry.label_zh;
        if (entry.overlay) entry.label += ' · ' + ui.legacyHand;
      }
      search.disabled = false;
      filter();
    } catch (e) {
      status.textContent = e.message;
    } finally {
      reload.disabled = false;
    }
  }
  label(ui.mode, mode);
  label(ui.layoutSeed, seed);
  const touch = el('select');
  touch.append(new Option(ui.visionOption,'vision'),new Option(ui.touchOption,'touch'));
  touch.value=state.tactile?'touch':'vision';
  label(ui.handSensing,touch);
  const touchNote = el('p', ui.touchWarning);
  function showTouchNote() {
    touchNote.hidden = touch.value !== 'touch' || mode.value === 'offline';
  }
  touch.onchange = mode.onchange = showTouchNote;
  showTouchNote();
  n.append(touchNote);
  n.append(
    el(
      'p',
      ui.clockHelp,
    ),
    el('p', ui.idleHelp),
  );
  const a = el('div', undefined, 'dialogbuttons');
  if (['ready', 'loading'].includes(state.phase)) {
    a.append(
      btn(
        ui.stopSimulation,
        () =>
          confirmAction(ui.stopThisSimulation, ui.releaseWarning, ui.confirmStop, () =>
            session('close', null, null, run),
          ),
        'bad',
      ),
    );
  }
  a.append(
    btn(ui.cancel, dismiss),
    btn(
      ui.startEpisode,
      () => {
        if (!seed.value || !seed.checkValidity()) {
          seed.reportValidity();
          return;
        }
        const m = mode.value,
          s = Number(seed.value);
        const start = () => session('start', m, s, run, taskSelect.value,touch.value==='touch');
        if (state.phase === 'ready')
          confirmAction(
            ui.switchEpisodes,
            ui.changeWarning + taskSelect.value + ' ' + modes[m] + ui.seed + s + ui.period,
            ui.confirmStart,
            start,
          );
        else start();
      },
      'primary',
    ),
  );
  n.append(a);
  load(false);
};
