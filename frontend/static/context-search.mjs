export const groups = [
  {name: 'Время', options: ['До 15 минут', 'До часа', '1–3 часа', 'Весь день']},
  {name: 'Место', options: ['Дома', 'Вне дома', 'Неважно']},
  {name: 'Компания', options: ['Наедине', 'Вдвоём', 'С друзьями', 'С семьёй']},
  {name: 'Настроение', multiple: true, options: [
    'Отдохнуть', 'Вдохновиться', 'Попробовать новое', 'Активно провести время', 'Уютный вечер', 'Сделать что-то полезное',
  ]},
  {name: 'Бюджет', options: ['Бесплатно', 'До 1 000 ₽', 'До 3 000 ₽', 'Неважно']},
];

export function emptyContext() {
  return {filters: {}, wishes: ''};
}

export function readContext(prefs = {}) {
  const {filters, wishes} = emptyContext();
  for (const {name, multiple, options} of groups) {
    const saved = prefs.filters?.[name];
    if (multiple) {
      filters[name] = Array.isArray(saved) ? options.filter(option => saved.includes(option)) : [];
    } else {
      const current = name === 'Компания' && saved === 'Один' ? 'Наедине' : saved;
      if (options.includes(current)) filters[name] = current;
    }
  }
  return {filters, wishes: typeof prefs.wishes === 'string' ? prefs.wishes.slice(0, 1000) : wishes};
}

export function toggleOption(filters, name, option) {
  const group = groups.find(item => item.name === name);
  if (!group || !group.options.includes(option)) return filters;
  if (group.multiple) {
    const selected = filters[name] ?? [];
    return {...filters, [name]: selected.includes(option) ? selected.filter(value => value !== option) : [...selected, option]};
  }
  const next = {...filters};
  if (next[name] === option) delete next[name];
  else next[name] = option;
  return next;
}

const moodPhrases = new Map([
  ['Отдохнуть', 'отдохнуть'], ['Вдохновиться', 'вдохновиться'],
  ['Попробовать новое', 'попробовать новое'], ['Активно провести время', 'активно провести время'],
  ['Уютный вечер', 'провести уютный вечер'], ['Сделать что-то полезное', 'сделать что-то полезное'],
]);

export function buildContextQuery(context) {
  const {filters, wishes} = readContext(context);
  const moods = (filters['Настроение'] ?? []).map(option => moodPhrases.get(option));
  const company = filters['Компания']?.toLowerCase();
  const place = {'Дома': 'дома', 'Вне дома': 'вне дома'}[filters['Место']];
  const setting = [company, place].filter(Boolean).join(' ');
  const action = moods.length ? new Intl.ListFormat('ru').format(moods) : setting ? 'провести время' : '';
  const opening = action ? `Подбери идею из моих сохранёнок, чтобы ${[action, setting].filter(Boolean).join(' ')}.` :
    'Подбери идею из моих сохранёнок.';
  const time = {
    'До 15 минут': 'Есть до 15 минут свободного времени.',
    'До часа': 'Есть до часа свободного времени.',
    '1–3 часа': 'Есть от одного до трёх часов свободного времени.',
    'Весь день': 'В распоряжении весь день.',
  }[filters['Время']];
  const cost = {
    'Бесплатно': 'Хочется бесплатный вариант.',
    'До 1 000 ₽': 'Бюджет до 1 000 рублей.',
    'До 3 000 ₽': 'Бюджет до 3 000 рублей.',
  }[filters['Бюджет']];
  const extra = wishes.trim().replace(/\s+/gu, ' ');
  return [opening, time, cost, extra && `Дополнительные пожелания: ${extra}`].filter(Boolean).join(' ');
}
