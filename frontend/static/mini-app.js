import {buildContextQuery, emptyContext, groups, readContext, toggleOption} from './context-search.mjs';

const tg = window.Telegram?.WebApp;
const $ = id => document.getElementById(id);
const initData = tg?.initData || '';
const esc = value => String(value ?? '').replace(/[&<>'"]/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
})[char]);
const icon = name => `<svg class="icon" aria-hidden="true"><use href="/assets/icons.svg#${name}"/></svg>`;
const dateISO = date => [
  String(date.getFullYear()).padStart(4, '0'), String(date.getMonth() + 1).padStart(2, '0'),
  String(date.getDate()).padStart(2, '0'),
].join('-');
const today = () => dateISO(new Date());
function parseISO(value) {
  const [year, month, day] = value.split('-').map(Number);
  return new Date(year, month - 1, day, 12);
}
const dateLabel = value => parseISO(value).toLocaleDateString('ru-RU', {day: 'numeric', month: 'long', year: 'numeric'});

const state = {
  items: [], results: [], user: null, query: '', context: emptyContext(),
  selectedDate: today(), month: parseISO(today()), featured: null, screen: 'today',
};
const trackerPending = new Set();
const originalPending = new Set();
let storageKey, revision = 0, refreshSequence = 0, searchSequence = 0;
let searchComplete = false, saving = false, botLink = null;

async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {'X-Telegram-Init-Data': initData, ...options.headers}});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Error(data.error || 'Не удалось выполнить запрос');
  return data;
}

function readLocal(key) {
  try { return JSON.parse(localStorage.getItem(key) || 'null'); }
  catch { return null; }
}

function savePreferences() {
  if (!storageKey) return;
  const {query, selectedDate, context: {filters, wishes}} = state;
  try { localStorage.setItem(storageKey, JSON.stringify({query, selectedDate, filters, wishes})); }
  catch { /* Local storage may be unavailable in the WebView. */ }
}

function registerItem(item) {
  const index = state.items.findIndex(existing => existing.id === item.id);
  if (index < 0) state.items.unshift(item);
  else state.items[index] = item;
  state.results = state.results.map(existing => existing.id === item.id ? item : existing);
  return item;
}

async function refreshSaves() {
  const observed = revision, sequence = ++refreshSequence;
  const {saves} = await api('/api/saves');
  if (sequence !== refreshSequence || revision !== observed || trackerPending.size) return;
  state.items = saves;
  const current = new Map(saves.map(item => [item.id, item]));
  state.results = state.results.map(item => current.get(item.id)).filter(Boolean);
  render();
}

function writeTracker(id, fields) {
  return api(`/api/saves/${encodeURIComponent(id)}`, {
    method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(fields),
  });
}

async function importLocalCompletions(items, legacy) {
  for (const saved of items) {
    if (saved.tracker_initialized) continue;
    const matches = (legacy.items || []).filter(item => item.id === saved.id || Boolean(saved.url && item.url === saved.url));
    if (matches.length !== 1) continue;
    const completed = (legacy.done?.[matches[0].id] || []).find(date => typeof date === 'string');
    if (completed) await writeTracker(saved.id, {status: 'done', completed_date: completed, initialize: true});
  }
}

async function openSession() {
  try {
    const session = await api('/api/session');
    state.user = session.user;
    const key = session.user_key === 'dev' ? 'dev_browser' : `tg_${session.user_key}`;
    storageKey = `alive_mini_app_ui_${key}`;
    const legacy = readLocal(`alive_mini_app_v2_${key}`);
    const prefs = readLocal(storageKey) || legacy || {};
    state.query = typeof prefs.query === 'string' ? prefs.query : '';
    $('query').value = state.query;
    if (typeof prefs.selectedDate === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(prefs.selectedDate)
        && dateISO(parseISO(prefs.selectedDate)) === prefs.selectedDate) {
      state.selectedDate = prefs.selectedDate;
      state.month = parseISO(state.selectedDate);
    }
    state.context = readContext(prefs);
    await refreshSaves();
    if (legacy) {
      try { await importLocalCompletions(state.items, legacy); }
      finally { await refreshSaves(); }
    }
  } catch (error) {
    toast(error.message);
  }
}

function toast(text) {
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove('show'), 2600);
}

function feedback(id, message = '', error = false) {
  const el = $(id);
  el.textContent = message;
  el.classList.toggle('error', error);
}

const isDone = item => item.status === 'done' && Boolean(item.completed_date);
const doneOn = date => state.items.filter(item => isDone(item) && item.completed_date === date);
const plurals = new Intl.PluralRules('ru');
const countIdeas = count => `${count} ${{one: 'идея', few: 'идеи'}[plurals.select(count)] || 'идей'}`;

async function changeTracker(item, button) {
  if (trackerPending.has(item.id)) return;
  const undo = isDone(item);
  trackerPending.add(item.id);
  button.disabled = true;
  revision++;
  try {
    const fields = undo ? {status: 'saved'} : {status: 'done', completed_date: today()};
    registerItem(await writeTracker(item.id, fields));
    toast(undo ? 'Идея снова в сохранёнках' : 'Идея реализована');
  } catch (error) {
    toast(error.message);
  } finally {
    trackerPending.delete(item.id);
    button.disabled = false;
    revision++;
    render();
  }
}

function originalAction(item) {
  if (item.original === 'link' && /^https?:\/\//i.test(item.url)) {
    return `<a class="btn secondary" href="${esc(item.url)}" target="_blank" rel="noopener noreferrer">${icon('link')}Открыть оригинал</a>`;
  }
  if (item.original === 'telegram') {
    return `<button class="btn secondary" type="button" data-action="original" data-id="${esc(item.id)}"
      ${originalPending.has(item.id) ? 'disabled' : ''}>${icon('play')}Видео в чате</button>`;
  }
  return '<span class="hint">Оригинал недоступен</span>';
}

async function sendOriginal(item, button) {
  if (originalPending.has(item.id)) return;
  originalPending.add(item.id);
  button.disabled = true;
  try {
    await api(`/api/saves/${encodeURIComponent(item.id)}/original`, {method: 'POST'});
    toast('Видео отправлено в чат с ботом');
  } catch (error) {
    toast(error.message);
  } finally {
    originalPending.delete(item.id);
    button.disabled = false;
    render();
  }
}

function ideaCard(item, {featured = false, rotate = false} = {}) {
  const realized = isDone(item), id = esc(item.id);
  const titleTag = featured ? 'h2' : 'h3';
  const date = realized ? `<p class="hint">${icon('check')}Реализовано · ${esc(dateLabel(item.completed_date))}</p>` : '';
  return `<article class="card idea-card${featured ? ' featured' : ''}">
    ${featured ? `<p class="hint feature-label">${icon('sprout')}Идея дня</p>` : date}
    <${titleTag}>${esc(item.title)}</${titleTag}>
    ${item.summary ? `<p class="card-summary">${esc(item.summary)}</p>` : ''}
    <div class="actions">${originalAction(item)}
      <button class="btn ${realized ? 'text-button' : 'primary'}" type="button" data-action="tracker" data-id="${id}"
        ${trackerPending.has(item.id) ? 'disabled' : ''}>
        ${icon(realized ? 'undo-2' : 'check')}${realized ? 'Отменить отметку' : 'Сделано'}
      </button>
    </div>
    ${rotate ? `<div><button class="btn text-button" data-action="next" type="button">Другая идея ${icon('arrow-right')}</button></div>` : ''}
  </article>`;
}

function renderToday() {
  $('today-greeting').textContent = state.user?.first_name ? `Рада видеть, ${state.user.first_name}` : 'Что хочется воплотить?';
  const ideas = state.items.filter(item => !isDone(item));
  const featured = ideas.find(item => item.id === state.featured) || ideas[0];
  const library = state.items.filter(item => item.id !== featured?.id);
  const total = state.items.filter(isDone).length;
  $('today-content').innerHTML = `
    ${featured ? ideaCard(featured, {featured: true, rotate: ideas.length > 1}) : ''}
    ${state.items.length ? '<button class="btn secondary wide" data-filters type="button">Чем заняться?</button>' : `
      <div class="empty">
        ${icon('bookmark')}<h2>Сохрани первую идею</h2><p>Добавь Reels или отправь видео боту Alive</p>
        <div class="actions centered"><button class="btn primary" data-go="add" type="button">Добавить идею</button></div>
      </div>`}
    ${library.length ? `<section class="library"><h2>Мои сохранёнки</h2>${library.map(item => ideaCard(item)).join('')}</section>` : ''}
    <button class="garden-link" data-go="profile" type="button">
      ${icon('sprout')}<span><strong>Твой сад идей</strong><small class="hint">Реализовано: ${countIdeas(total)}</small></span>${icon('chevron-right')}
    </button>`;
}

function renderSearch() {
  $('search-results').innerHTML = state.results.length ? state.results.map(item => ideaCard(item)).join('') :
    searchComplete ? `<div class="empty">${icon('search')}<h2>Ничего подходящего не нашлось</h2><p>Попробуй изменить запрос</p></div>` : '';
}

async function runSearch(query) {
  const text = query.trim();
  if (!text) {
    feedback('search-status', 'Напиши, что хочешь найти', true);
    return;
  }
  const sequence = ++searchSequence;
  state.query = text;
  $('query').value = text;
  state.results = [];
  searchComplete = false;
  savePreferences();
  renderSearch();
  $('search-btn').disabled = true;
  feedback('search-status', 'Ищу подходящие сохранёнки…');
  try {
    const data = await api('/api/search', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query: text}),
    });
    if (sequence !== searchSequence) return;
    state.results = data.results.map(item => state.items.find(existing => existing.id === item.id) || registerItem(item));
    feedback('search-status', data.message || '');
    searchComplete = data.search_mode === 'reranked' && !data.message;
    renderSearch();
  } catch (error) {
    if (sequence === searchSequence) feedback('search-status', error.message, true);
  } finally {
    if (sequence === searchSequence) $('search-btn').disabled = false;
  }
}

async function processVideo() {
  if (saving) return;
  const input = $('reel-url'), url = input.value.trim();
  if (!url) {
    feedback('save-status', 'Вставь ссылку на Reels', true);
    input.focus();
    return;
  }
  saving = true;
  $('save-btn').disabled = true;
  input.readOnly = true;
  feedback('save-status', 'Видео добавлено в очередь…');
  try {
    const body = new FormData();
    body.append('url', url);
    const job = await api('/api/process', {method: 'POST', body});
    while (true) {
      await new Promise(resolve => setTimeout(resolve, 1400));
      const data = await api(`/api/jobs/${encodeURIComponent(job.job_id)}`);
      feedback('save-status', data.message || 'Обрабатываю…');
      if (data.status === 'error') throw Error(data.message);
      if (data.status !== 'done') continue;
      revision++;
      searchSequence++;
      searchComplete = false;
      $('search-btn').disabled = false;
      feedback('search-status');
      feedback('save-status');
      input.value = '';
      state.results = [registerItem(data.result)];
      navigate('find');
      toast('Идея сохранена');
      break;
    }
  } catch (error) {
    feedback('save-status', error.message, true);
  } finally {
    saving = false;
    $('save-btn').disabled = false;
    input.readOnly = false;
  }
}

async function openBot() {
  const button = $('open-bot');
  button.disabled = true;
  try {
    if (!botLink) {
      const {url} = await api('/api/bot-link');
      if (typeof url !== 'string' || !/^https:\/\/t\.me\/[a-z\d_]{5,32}$/i.test(url)) throw Error('Адрес чата недоступен');
      botLink = url;
    }
    if (tg?.openTelegramLink) tg.openTelegramLink(botLink);
    else window.location.assign(botLink);
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

function renderCalendar() {
  const year = state.month.getFullYear(), month = state.month.getMonth();
  const monthName = state.month.toLocaleDateString('ru-RU', {month: 'long'});
  const offset = (new Date(year, month, 1).getDay() + 6) % 7;
  const days = new Date(year, month + 1, 0).getDate();
  const currentDate = today(), selected = doneOn(state.selectedDate);
  const realized = new Set(state.items.filter(isDone).map(item => item.completed_date));
  const cells = Array.from({length: days}, (_, index) => {
    const date = dateISO(new Date(year, month, index + 1));
    const active = date === state.selectedDate, marked = realized.has(date);
    return `<button type="button" class="calendar-cell${active ? ' selected' : ''}${date === currentDate ? ' today' : ''}"
      data-date="${date}" aria-pressed="${active}" ${date === currentDate ? 'aria-current="date"' : ''}
      aria-label="${esc(dateLabel(date))}${marked ? ', есть реализованные идеи' : ''}">${index + 1}${marked ? '<span class="dot" aria-hidden="true"></span>' : ''}</button>`;
  });
  $('calendar-content').innerHTML = `
    <section class="card calendar" aria-label="Реализованные идеи по датам">
      <div class="calendar-head">
        <button class="icon-button" data-month="prev" type="button" aria-label="Предыдущий месяц">${icon('chevron-left')}</button>
        <h2>${esc(monthName)} ${year}</h2>
        <button class="icon-button" data-month="next" type="button" aria-label="Следующий месяц">${icon('chevron-right')}</button>
      </div>
      <div class="calendar-weekdays" aria-hidden="true">${['Пн','Вт','Ср','Чт','Пт','Сб','Вс'].map(day => `<span>${day}</span>`).join('')}</div>
      <div class="calendar-grid">${'<span aria-hidden="true"></span>'.repeat(offset)}${cells.join('')}</div>
      <div class="calendar-footer">
        <p><span class="dot" aria-hidden="true"></span>Реализованные идеи</p>
        <button class="btn text-button" data-month="today" type="button">Сегодня</button>
      </div>
    </section>
    <section class="day-details">
      <h2>${esc(dateLabel(state.selectedDate))}</h2>
      ${selected.length ? selected.map(item => ideaCard(item)).join('') :
        '<p class="muted">В этот день пока нет реализованных идей</p>'}
    </section>`;
}

function startOfWeek(date) {
  const monday = new Date(date);
  monday.setDate(monday.getDate() - (monday.getDay() + 6) % 7);
  return monday;
}

function streak(completed) {
  const weeks = new Set(completed.map(item => dateISO(startOfWeek(parseISO(item.completed_date)))));
  const monday = startOfWeek(new Date());
  let count = 0;
  while (weeks.has(dateISO(monday))) {
    count++;
    monday.setDate(monday.getDate() - 7);
  }
  return count;
}

function tree(stage) {
  const foliage = stage >= 3 ? '<circle cx="35" cy="52" r="18"/><circle cx="94" cy="54" r="18"/><circle cx="65" cy="35" r="23"/>' :
    stage === 2 ? '<circle cx="65" cy="50" r="18"/><circle cx="45" cy="65" r="13"/>' : '';
  const flowers = stage >= 4 ? '<g fill="#e9b9fd"><circle cx="48" cy="42" r="5"/><circle cx="84" cy="39" r="5"/><circle cx="66" cy="23" r="5"/></g>' : '';
  const trunk = stage ? '<path d="M65 107V64m0 22-18-15m18 7 19-16" fill="none" stroke="#ad88ee" stroke-width="3" stroke-linecap="round"/>' :
    '<ellipse cx="65" cy="99" rx="14" ry="7" fill="#cbb8ff" transform="rotate(-20 65 99)"/>';
  const shoot = stage === 1 ? '<path d="M65 81C43 81 36 66 40 56c15 1 24 11 25 25Zm0-3c0-18 12-29 26-30 3 14-8 26-26 30Z" fill="#b791fb"/>' : '';
  return `<svg viewBox="0 0 130 130" aria-hidden="true">
    <circle cx="65" cy="64" r="53" fill="none" stroke="#644c81" stroke-width=".8" stroke-dasharray="2 5"/>
    <ellipse cx="65" cy="109" rx="28" ry="3" fill="#765a98" opacity=".58"/>
    <g fill="#9370d3" opacity=".85">${foliage}</g>${shoot}${trunk}${flowers}
  </svg>`;
}

function renderProfile() {
  const completed = state.items.filter(isDone), total = completed.length;
  const stage = total >= 30 ? 4 : total >= 15 ? 3 : total >= 5 ? 2 : total >= 1 ? 1 : 0;
  const threshold = [1, 5, 15, 30].find(target => total < target);
  const names = ['Семечко', 'Росток', 'Молодое растение', 'Дерево', 'Цветущее дерево'];
  const monday = startOfWeek(new Date());
  const activity = Array.from({length: 7}, (_, index) => {
    const day = new Date(monday.getFullYear(), monday.getMonth(), monday.getDate() + index);
    return {day, realized: doneOn(dateISO(day)).length > 0};
  });
  const week = activity.filter(day => day.realized).length;
  const achievements = [
    ['sprout', 'Первый росток', 'Реализовать 1 идею', total >= 1],
    ['leaf', 'Набираю темп', 'Реализовать 5 идей', total >= 5],
    ['sun', 'Активная неделя', '3 дня одной недели', week >= 3],
    ['trophy', 'В ритме', '4 недели подряд', streak(completed) >= 4],
  ];
  $('profile-content').innerHTML = `
    <section class="card profile-hero">
      <div class="tree">${tree(stage)}</div><h2>${names[stage]}</h2>
      <p class="hint">${threshold ? `До следующего этапа: ${countIdeas(threshold - total)}` : 'Сад полностью расцвёл'}</p>
      <div class="progress" aria-hidden="true"><span style="width:${threshold ? total / threshold * 100 : 100}%"></span></div>
      <dl class="stats">
        <div><dt>Реализовано</dt><dd>${total}</dd></div>
        <div><dt>Дней за неделю</dt><dd>${week}</dd></div>
        <div><dt>Сохранено</dt><dd>${state.items.length}</dd></div>
      </dl>
    </section>
    <section class="profile-section">
      <h2>Активность</h2>
      <div class="activity">${activity.map(({day, realized}) => `<div class="activity-day" aria-label="${esc(dateLabel(dateISO(day)))}${realized ? ', есть реализация' : ''}">
        <span>${esc(day.toLocaleDateString('ru-RU', {weekday: 'short'}))}</span><span class="activity-dot${realized ? ' done' : ''}" aria-hidden="true"></span>
      </div>`).join('')}</div>
    </section>
    <section class="profile-section">
      <h2>Достижения</h2>
      <div class="achievements">${achievements.map(([glyph, title, description, unlocked]) => `<button class="achievement${unlocked ? '' : ' locked'}"
          type="button" data-ach="${esc(title)}" data-unlocked="${unlocked}" aria-label="${esc(`${title}, ${unlocked ? 'открыто' : 'закрыто'}`)}">
        ${icon(unlocked ? glyph : 'lock')}<span><strong>${esc(title)}</strong><small>${esc(description)}</small></span>
      </button>`).join('')}</div>
    </section>
    ${completed.length ? `<section class="library"><h2>Реализованные идеи</h2>
      ${completed.slice(0, 10).map(item => ideaCard(item)).join('')}</section>` : ''}`;
}

const dialog = $('filters-modal');
function renderFilters() {
  const {filters} = state.context;
  $('filter-groups').innerHTML = groups.map(({name, options, multiple}) => `
    <fieldset class="filter-group"><legend>${esc(name)}</legend><div class="chips">
      ${options.map(option => {
        const selected = multiple ? filters[name]?.includes(option) : filters[name] === option;
        return `<button class="chip" data-group="${esc(name)}" data-option="${esc(option)}" type="button"
          aria-pressed="${Boolean(selected)}">${esc(option)}</button>`;
      }).join('')}
    </div></fieldset>`).join('');
}

function openFilters() {
  renderFilters();
  $('wishes').value = state.context.wishes;
  dialog.showModal();
  dialog.scrollTop = 0;
  document.body.classList.add('sheet-open');
  syncBackButton();
}

function syncBackButton() {
  if (dialog.open || state.screen !== 'today') tg?.BackButton?.show?.();
  else tg?.BackButton?.hide?.();
}

function render() {
  if (state.screen === 'today') renderToday();
  if (state.screen === 'find') renderSearch();
  if (state.screen === 'calendar') renderCalendar();
  if (state.screen === 'profile') renderProfile();
}

function navigate(screen) {
  state.screen = screen;
  for (const el of document.querySelectorAll('[data-screen]')) el.hidden = el.dataset.screen !== screen;
  for (const button of document.querySelectorAll('.nav-item')) {
    if (button.dataset.go === screen) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
  render();
  syncBackButton();
  window.scrollTo(0, 0);
}

$('query').addEventListener('input', event => { state.query = event.target.value; savePreferences(); });
$('search-form').addEventListener('submit', event => { event.preventDefault(); runSearch($('query').value); });
$('save-form').addEventListener('submit', event => { event.preventDefault(); processVideo(); });
$('open-bot').addEventListener('click', openBot);
$('close-filters').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
dialog.addEventListener('close', () => { document.body.classList.remove('sheet-open'); syncBackButton(); });
$('wishes').addEventListener('input', event => { state.context.wishes = event.target.value; savePreferences(); });
$('filter-groups').addEventListener('click', event => {
  const chip = event.target.closest('[data-group]');
  if (!chip) return;
  const {group, option} = chip.dataset;
  state.context.filters = toggleOption(state.context.filters, group, option);
  for (const button of chip.closest('fieldset').querySelectorAll('[data-option]')) {
    const value = state.context.filters[group];
    button.setAttribute('aria-pressed', Array.isArray(value) ? value.includes(button.dataset.option) : value === button.dataset.option);
  }
  savePreferences();
});
$('reset-filters').addEventListener('click', () => {
  state.context = emptyContext();
  $('wishes').value = '';
  renderFilters();
  savePreferences();
});
$('filters-form').addEventListener('submit', event => {
  event.preventDefault();
  const query = buildContextQuery(state.context);
  dialog.close();
  navigate('find');
  runSearch(query);
});

document.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  const {go, month, date, action, id, ach, unlocked} = button.dataset;
  if (go) return navigate(go);
  if (button.hasAttribute('data-filters')) return openFilters();
  if (month) {
    if (month === 'today') {
      state.selectedDate = today();
      state.month = parseISO(state.selectedDate);
      savePreferences();
    } else {
      state.month = new Date(state.month.getFullYear(), state.month.getMonth() + (month === 'prev' ? -1 : 1), 1);
    }
    renderCalendar();
    document.querySelector(`[data-month="${month}"]`)?.focus({preventScroll: true});
  }
  if (date) {
    state.selectedDate = date;
    savePreferences();
    renderCalendar();
    document.querySelector(`[data-date="${date}"]`)?.focus({preventScroll: true});
  }
  if (action === 'next') {
    const ideas = state.items.filter(item => !isDone(item));
    const index = ideas.findIndex(item => item.id === (state.featured || ideas[0]?.id));
    state.featured = ideas[(index + 1) % ideas.length]?.id;
    renderToday();
  }
  const item = id && state.items.find(saved => saved.id === id);
  if (item && action === 'tracker') changeTracker(item, button);
  if (item && action === 'original') sendOriginal(item, button);
  if (ach) toast(unlocked === 'true' ? `Открыто: ${ach}` : 'Достижение пока не открыто');
});

function updateViewport() {
  const viewport = window.visualViewport;
  const height = viewport?.height || window.innerHeight;
  const inset = Math.max(0, window.innerHeight - height - (viewport?.offsetTop || 0));
  const root = document.documentElement;
  root.style.setProperty('--visible-height', `${height}px`);
  root.style.setProperty('--keyboard-inset', `${inset}px`);
  root.classList.toggle('keyboard-open', inset > 90);
}

function updateSafeArea() {
  const root = document.documentElement;
  for (const edge of ['top', 'bottom']) {
    root.style.setProperty(`--tg-${edge}`, `${tg?.safeAreaInset?.[edge] || 0}px`);
    root.style.setProperty(`--tg-content-${edge}`, `${tg?.contentSafeAreaInset?.[edge] || 0}px`);
  }
}

tg?.ready?.();
tg?.expand?.();
tg?.onEvent?.('safeAreaChanged', updateSafeArea);
tg?.onEvent?.('contentSafeAreaChanged', updateSafeArea);
tg?.BackButton?.onClick?.(() => {
  if (dialog.open) dialog.close();
  else navigate('today');
});
window.visualViewport?.addEventListener('resize', updateViewport);
window.visualViewport?.addEventListener('scroll', updateViewport);
window.addEventListener('resize', updateViewport);
document.addEventListener('visibilitychange', () => {
  if (storageKey && document.visibilityState === 'visible') refreshSaves().catch(error => toast(error.message));
});
updateSafeArea();
updateViewport();
render();
openSession();
