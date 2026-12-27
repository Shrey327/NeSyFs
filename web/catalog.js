(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const methods = {
    reactive: ['Reactive', 'Last action and outcome', 'None'],
    history: ['History', 'All actions and outcomes', 'None'],
    react: ['ReAct-style', 'History and rationales', 'None'],
    reflexion: ['Reflexion-style', 'History and a lesson from prior attempts', 'Retry with feedback'],
    graph_reflection: ['Graph + reflection', 'Retrieved facts', 'Vote, skip if rejected'],
    adaptive: ['NeSyFS (full)', 'Retrieved facts', 'Vote, plan if rejected']
  };
  const selected = new Set();
  let models = [], tasks = [], groups = [];
  function element(tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  }
  function link(text, url) {
    const a = element('a', text);
    a.href = url;
    return a;
  }
  function cell(row, value, header = false) {
    const td = element(header ? 'th' : 'td');
    if (header) td.scope = row.parentNode.tagName === 'THEAD' ? 'col' : 'row';
    td.append(value);
    row.append(td);
    return td;
  }
  function updateSelection() {
    const picks = models.filter(m => selected.has(m.id));
    $('configure').disabled = !picks.length;
    $('configure').textContent = picks.length ? 'Set up comparison (' + picks.length + ') →' : 'Set up comparison →';
    $('selection').textContent = picks.length
      ? 'Selected · ' + picks.map(m => m.name).join(' / ') + (picks.some(m => !m.ready) ? ' · Finish setup before running these models.' : '')
      : 'Select models to compare. You can review the tasks and cost warnings before starting a run.';
    for (const m of picks) if (m.note) $('selection').append(element('small', m.name + ' · ' + m.note));
    for (const box of $('models-body').querySelectorAll('input')) box.disabled = !box.checked && picks.length >= 3;
  }
  function renderModels() {
    const body = $('models-body');
    body.replaceChildren();
    const search = $('search').value.trim().toLowerCase();
    for (const m of models) {
      if (![m.name, m.repo, m.runtime].some(value => value?.toLowerCase().includes(search))) continue;
      if (($('runtime').value && $('runtime').value !== m.runtime) ||
          ($('architecture').value && $('architecture').value !== m.architecture) ||
          ($('focus').checked && !selected.has(m.id))) continue;
      const row = body.insertRow(), box = element('input');
      box.type = 'checkbox';
      box.setAttribute('aria-label', 'Compare ' + m.name);
      box.checked = selected.has(m.id);
      box.onchange = () => {
        if (box.checked) selected.add(m.id);
        else selected.delete(m.id);
        if ($('focus').checked) renderModels();
        else updateSelection();
      };
      const identity = element('div'), name = element('div');
      identity.className = 'identity';
      identity.append(box, name);
      if (m.repo) {
        const source = link(m.name + ' ↗', 'https://huggingface.co/' + m.repo);
        source.target = '_blank';
        source.rel = 'noopener';
        name.append(source);
      } else name.append(m.name);
      name.append(element('small', m.runtime));
      cell(row, identity, true);
      cell(row, m.architecture);
      cell(row, m.attention || '—');
      const size = m.parameters >= 1000 ? (m.parameters / 1000) + 'T' : m.parameters + 'B';
      const backbone = cell(row, m.parameters ? size : '—');
      if (m.note) backbone.title = m.note;
      cell(row, m.active ? m.active + 'B' : m.architecture === 'Dense' ? 'Full network' : '—');
      cell(row, m.context ? m.context.toLocaleString() : '—');
      const status = element('span', m.ready ? (m.remote ? 'Key set' : 'Detected') : m.remote ? 'Key needed' : 'Offline');
      status.className = m.ready ? 'available' : 'missing';
      status.title = m.detail;
      cell(row, status);
      cell(row, link('Studio →', '/?provider=' + encodeURIComponent(m.id)));
    }
    if (!body.rows.length) cell(body.insertRow(), 'No models match these filters.').colSpan = 8;
    updateSelection();
  }
  function renderResults() {
    const group = groups[$('group').value] || [], base = group[0], metric = $('metric').value;
    const table = $('matrix');
    table.replaceChildren();
    const head = table.createTHead().insertRow(), body = table.createTBody();
    for (const title of ['Agent', 'Memory', 'Decision check']) cell(head, title, true);
    $('conditions').textContent = base
      ? [base.action_budget + ' decisions', 'Repeats ' + base.repeats, 'Votes ' + base.settings.reflection_samples,
         'Particles ' + base.settings.particle_count, 'Horizon ' + base.settings.planning_horizon,
         base.graph_backend === 'memory' ? 'In-memory graph' : 'Neo4j',
         group.length === 1 ? 'One matching model. Select multiple models for a new comparison.' : ''].filter(Boolean).join(' · ')
      : 'Run all six agents in the lab to add measured results beside their architecture.';
    for (const run of group) {
      const model = models.find(m => m.id === run.provider && m.model === run.model);
      cell(head, link((model?.name || run.model.split('/').pop()) + ' ↗',
        '/evaluation.html?run=' + encodeURIComponent(run.run_id) + '#results'), true);
    }
    for (const [key, values] of Object.entries(methods)) {
      const row = body.insertRow();
      values.forEach((value, i) => cell(row, value, i === 0));
      for (const run of group) {
        const data = run.metrics[key];
        let label = '—';
        if (data.count && Number.isFinite(data[metric])) {
          label = metric === 'wins' ? data.wins + '/' + data.count + ' · ' + Math.round(100 * data.wins / data.count) + '%'
            : data[metric].toLocaleString(undefined, {maximumFractionDigits: 2}) + (metric === 'elapsed_seconds' ? ' s' : '');
        }
        const td = cell(row, label);
        if (metric === 'wins' && data.count) td.style.setProperty('--rate', (100 * data.wins / data.count) + '%');
        if (data.errors) td.append(element('small', data.errors + ' failed to evaluate'));
      }
    }
  }
  $('search').oninput = renderModels;
  $('configure').onclick = () => { location.href = '/evaluation.html?' + new URLSearchParams({models: [...selected].join(',')}) + '#run-form'; };
  for (const id of ['runtime', 'architecture', 'focus']) $(id).onchange = renderModels;
  $('group').onchange = $('metric').onchange = renderResults;
  async function load(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error('Unavailable');
    return response.json();
  }
  renderResults();
  load('/api/evaluation/config').then(config => {
    tasks = config.tasks;
    models = config.providers;
    renderModels();
    return load('/api/catalog').then(data => {
      groups = data.groups;
      groups.forEach(([run, ...rest], index) => {
        const names = run.task_ids.map(id => tasks.find(t => t.id === id)?.label || id);
        const count = rest.length + 1;
        const label = [names.join(', '), run.action_budget + ' steps', count + (count === 1 ? ' model' : ' models'),
          new Date(run.created_at).toLocaleString()].join(' · ');
        $('group').add(new Option(label, index));
      });
      if (!groups.length) $('group').add(new Option('No matched runs yet'));
      $('group').disabled = !groups.length;
      renderResults();
    }).catch(() => { $('conditions').textContent = 'Could not load saved results. Reload to retry.'; });
  }).catch(() => { $('selection').textContent = 'Could not load the model catalog. Check the showcase server and reload.'; });
})();
