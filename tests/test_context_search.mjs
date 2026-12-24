import assert from 'node:assert/strict';
import test from 'node:test';
import {buildContextQuery, emptyContext, readContext, toggleOption} from '../frontend/static/context-search.mjs';

test('selected constraints become readable search text', () => {
  const filters = {
    'Время': 'До часа', 'Место': 'Дома', 'Компания': 'Вдвоём', 'Настроение': ['Уютный вечер'], 'Бюджет': 'До 1 000 ₽',
  };
  assert.equal(buildContextQuery({filters, wishes: ' Не хочется готовить. '}), (
    'Подбери идею из моих сохранёнок, чтобы провести уютный вечер вдвоём дома. ' +
    'Есть до часа свободного времени. Бюджет до 1 000 рублей. Дополнительные пожелания: Не хочется готовить.'
  ));
});

test('wishes alone reach the query, with line breaks normalized', () => {
  assert.equal(buildContextQuery({wishes: '  Что-то необычное,\n но не на улице  '}), (
    'Подбери идею из моих сохранёнок. Дополнительные пожелания: Что-то необычное, но не на улице'
  ));
});

test('empty selection and Неважно have no inferred restrictions', () => {
  const generic = 'Подбери идею из моих сохранёнок.';
  assert.equal(buildContextQuery(emptyContext()), generic);
  assert.equal(buildContextQuery({filters: {'Бюджет': 'Неважно', 'Место': 'Неважно'}, wishes: ' '}), generic);
});

test('single choice replaces, mood combines, a repeated selection clears', () => {
  let filters = toggleOption({}, 'Время', 'До часа');
  filters = toggleOption(filters, 'Время', '1–3 часа');
  assert.equal(filters['Время'], '1–3 часа');
  filters = toggleOption(filters, 'Время', '1–3 часа');
  filters = toggleOption(filters, 'Настроение', 'Отдохнуть');
  filters = toggleOption(filters, 'Настроение', 'Вдохновиться');
  assert.equal(buildContextQuery({filters}), 'Подбери идею из моих сохранёнок, чтобы отдохнуть и вдохновиться.');
  filters = toggleOption(filters, 'Настроение', 'Отдохнуть');
  assert.deepEqual(filters, {'Настроение': ['Вдохновиться']});
});

test('reset clears both groups and wishes, including restored preferences', () => {
  const old = readContext({filters: {'Компания': 'Один', 'Место': 'У моря'}, wishes: 'С видом на реку'});
  assert.deepEqual(old, {filters: {'Компания': 'Наедине', 'Настроение': []}, wishes: 'С видом на реку'});
  assert.deepEqual(emptyContext(), {filters: {}, wishes: ''});
  assert.equal(buildContextQuery(emptyContext()), 'Подбери идею из моих сохранёнок.');
});
