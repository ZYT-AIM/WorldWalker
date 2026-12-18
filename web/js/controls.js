
import { el, within, labelRow, select } from './util.js';
import { CFG, S, onStatus } from './store.js';
import { cmd } from './api.js';
import { emit } from './bus.js';
import { updateModelOptions } from './model-options.js';

const descOf = (list) => Object.fromEntries(list.map((x) => [x.key, x.desc || '']));
const setOf = (key) => CFG.assets.find((a) => a.key === key);
const assetOf = (scene) => CFG.scene_of[scene];
export function assetDisplayLabel(asset) {
  const legacy = {
    'R2R / MP3D (habitat)': 'R2R-CE / Val Unseen',
    'RxR / MP3D (habitat)': 'RxR-CE / Val Unseen / Guide',
    'R2R-CE / Train (MP3D)': 'R2R-CE / Train',
    'RxR-CE / Train Guide (MP3D)': 'RxR-CE / Train / Guide',
    'RxR-CE / Train Follower (MP3D)': 'RxR-CE / Train / Follower',
  };
  return legacy[asset.label] || asset.label;
}

let epDirty = false;
let curScene = '';
let curEp = '';
let capabilityItems = [];
let modelSelectionPending = false;
let reactMode = 'think';

function activeDimension() {
  const key = root && q('assets') ? q('assets').value : '';
  return capabilityItems.length && hasCapabilityForSet(key) && q('capability')
    ? q('capability').value : '';
}

function hasCapabilityForSet(key) {
  const set = setOf(key);
  return !!((set && set.scenes) || []).some(([scene]) =>
    Object.keys((CFG.episode_dimensions || {})[scene] || {}).length);
}

function episodeDimension(scene, episodeId) {
  return ((CFG.episode_dimensions || {})[scene] || {})[episodeId] || '';
}

function episodeLanguage(scene, episodeId) {
  return ((CFG.episode_languages || {})[scene] || {})[episodeId] || '';
}

function activeLanguage() {
  return root && q('row-language') && !q('row-language').hidden
    ? q('language').value : '';
}

function fillLanguages(key) {
  const previous = q('language').value;
  const counts = {};
  for (const [scene] of (setOf(key)?.scenes || [])) {
    for (const id of CFG.episodes[scene] || []) {
      const language = episodeLanguage(scene, id);
      if (language) counts[language] = (counts[language] || 0) + 1;
    }
  }
  const labels = { 'en-US': '英语（美国）', 'en-IN': '英语（印度）',
                   'hi-IN': '印地语', 'te-IN': '泰卢固语' };
  q('row-language').hidden = !Object.keys(counts).length;
  q('language').replaceChildren(
    el('option', { value: '', text: '全部语言' }),
    ...Object.keys(counts).sort().map((key) => el('option', {
      value: key, text: (labels[key] || key) + ' (' + counts[key] + ')',
    })),
  );
  if (counts[previous]) q('language').value = previous;
}

function episodeIds(scene) {
  const dimension = activeDimension();
  const language = activeLanguage();
  return (CFG.episodes[scene] || []).filter((id) =>
    (!dimension || episodeDimension(scene, id) === dimension) &&
    (!language || episodeLanguage(scene, id) === language));
}

let root = null;
const q = (id) => within(root, id);

function fillEps(scene, keep) {
  const ids = episodeIds(scene);
  const epSelect = q('ep');
  epSelect.replaceChildren(...ids.map((id) => {
    const language = episodeLanguage(scene, id);
    return el('option', { value: id, text: id + (language ? ' / ' + language : '') });
  }));
  if (keep && ids.includes(keep)) epSelect.value = keep;
  updateEpisodeTitle();
}

function updateEpisodeTitle() {
  const ep = q('ep');
  ep.title = Array.from(ep.options).find((item) => item.value === ep.value)?.textContent || '';
}

function fillScenes(key, keep) {
  const set = setOf(key);
  fillLanguages(key);
  if (q('row-capability')) q('row-capability').hidden = !hasCapabilityForSet(key);
  const allScenes = set?.scenes || [];
  const sel = q('scene');
  const scenes = allScenes.filter(([id]) => episodeIds(id).length);
  sel.replaceChildren(...scenes.map(([id, label]) => {
    const n = episodeIds(id).length;
    const text = activeDimension() || activeLanguage() ? label + ' / ' + n : label;
    return el('option', { value: id, text });
  }));
  if (keep && scenes.some(([id]) => id === keep)) sel.value = keep;
  q('asset-desc').textContent = (set && set.desc) || '';
  fillEps(sel.value, sel.value === curScene ? curEp : null);
}

function epPicked() {
  epDirty = q('scene').value !== curScene || q('ep').value !== curEp;
  markPending(epDirty);
}

function markPending(on) {
  q('load-hint').hidden = !on;
  q('load').className = on ? 'b-load pend' : 'b-load';
}

function applyModel() {
  const mk = q('model').value;
  q('model-desc').textContent = descOf(CFG.models)[mk] || '';
  q('mode').value = reactMode;
  q('mode-desc').textContent = descOf(CFG.modes)[reactMode] || '';
  emit('cfg');
}

export function build() {
  const c = CFG.cur;
  reactMode = c.mode || 'think';
  capabilityItems = (CFG.capability_dimensions || []).map((d) => ({
    key: d.key, label: d.label + ' (' + d.count + ')',
  }));
  const box = el('div.dk-pane.dk-pad');
  root = box;
  const currentAsset = assetOf(c.scene) || c.set;
  const assetSelect = select('assets', [], '');
  const groups = new Map();
  for (const asset of CFG.assets) {
    let parent = assetSelect;
    if (asset.group) {
      if (!groups.has(asset.group)) {
        const group = el('optgroup', { label: asset.group });
        groups.set(asset.group, group);
        assetSelect.appendChild(group);
      }
      parent = groups.get(asset.group);
    }
    const option = el('option', {
      value: asset.key, text: assetDisplayLabel(asset) + '（' + asset.scenes.length + ' 场景）',
    });
    option.selected = asset.key === currentAsset;
    parent.appendChild(option);
  }

  box.append(
    labelRow('资产集', assetSelect),
    el('div.hint', { id: 'asset-desc' }),
    el('div', { id: 'row-language', hidden: true }, [
      labelRow('语言', select('language', [], '')),
    ]),
    el('div', { id: 'row-capability', hidden: !capabilityItems.length }, [
      labelRow(CFG.dimension_label || '能力维度', select('capability', capabilityItems,
                                  c.capability || (capabilityItems.length
                                    ? capabilityItems[0].key : ''))),
    ]),
    el('div.row', {}, [
      el('label', { text: '场景' }),
      select('scene', [], ''),
      el('label.narrow', { text: '回合' }),
      el('select', { id: 'ep' }),
      el('button.b-load', { id: 'load', text: '⟳ 加载' }),
    ]),
    el('div.hint.warn', { id: 'load-hint', hidden: true,
                          text: '选择已更改，点击加载后切换。' }),
    labelRow('模型', select('model', CFG.models, c.model)),
    el('div.hint', { id: 'model-desc' }),
    labelRow('模式', select('mode', CFG.modes, c.mode)),
    el('div.hint', { id: 'mode-desc' }),
    el('div.row', {}, [
      el('label', {
        text: '工具预算',
        title: '每回合最多调用的 ReAct 工具次数，每批执行后会告知模型剩余次数。',
      }),
      el('input', { type: 'number', id: 'maxtools', min: CFG.maxtools.min,
                    max: CFG.maxtools.max, value: c.maxtools }),
      el('label.narrow', { text: '温度' }),
      el('input', { type: 'text', id: 'temp', value: 'auto',
                    title: 'auto 使用模式默认值（思考 1.0 / 非思考 0.7）' }),
    ]),
  );

  q('assets').addEventListener('change', () => {
    fillScenes(q('assets').value, curScene);
    epPicked();
  });
  q('language').addEventListener('change', () => {
    fillScenes(q('assets').value, q('scene').value);
    epPicked();
  });
  if (capabilityItems.length) q('capability').addEventListener('change', () => {
    fillScenes(q('assets').value, q('scene').value);
    epPicked();
  });
  q('scene').addEventListener('change', () => { fillEps(q('scene').value); epPicked() });
  q('ep').addEventListener('change', () => { updateEpisodeTitle(); epPicked(); });
  q('load').addEventListener('click', () => {
    cmd('switch', { scene: q('scene').value, episode_id: q('ep').value });
  });

  q('mode').addEventListener('change', () => {
    reactMode = q('mode').value;
    q('mode-desc').textContent = descOf(CFG.modes)[reactMode] || '';
    cmd('set_mode', { mode: reactMode });
  });
  q('model').addEventListener('change', async () => {
    const previous = S.model || CFG.cur.model;
    const selected = q('model').value;
    modelSelectionPending = true;
    q('model').disabled = true;
    try {
      const response = await cmd('set_model', { model: selected });
      const result = response ? await response.text() : '切换模型失败';
      if (result !== 'ok') throw new Error(result);
      S.model = selected;
      applyModel();
    } catch (error) {
      q('model').value = previous;
      applyModel();
      q('model-desc').textContent = error.message || '切换模型失败';
    } finally {
      modelSelectionPending = false;
      q('model').disabled = false;
    }
  });
  q('maxtools').addEventListener('change', () => {
    cmd('set_maxtools', { n: q('maxtools').value }); emit('cfg');
  });
  q('temp').addEventListener('change', () => cmd('set_temp', { t: q('temp').value }));

  fillScenes(currentAsset, c.scene);
  updateModelOptions(q('model'), CFG.models, CFG.model_availability);
  applyModel();

  onStatus(sync);
  return box;
}

function sync(s) {
  updateModelOptions(q('model'), CFG.models, s.model_availability);
  curScene = s.scene;
  curEp = s.episode_id;
  if (!epDirty) {
    const family = assetOf(s.scene);
    const set = family;
    const dimension = episodeDimension(s.scene, s.episode_id);
    if (dimension && q('capability') && q('capability').value !== dimension) {
      q('capability').value = dimension;
      fillScenes(set || q('assets').value, s.scene);
    }
    if (set && q('assets').value !== set) { q('assets').value = set; fillScenes(set, s.scene) }
    if (activeLanguage() && episodeLanguage(s.scene, s.episode_id) !== activeLanguage()) {
      q('language').value = '';
      fillScenes(set || q('assets').value, s.scene);
    }
    if (q('scene').value !== s.scene) { q('scene').value = s.scene; fillEps(s.scene, s.episode_id) }
    if (q('ep').value !== s.episode_id) {
      q('ep').value = s.episode_id;
      updateEpisodeTitle();
    }
    markPending(false);
  } else if (q('scene').value === s.scene && q('ep').value === s.episode_id) {
    epDirty = false;
    markPending(false);
  }
  let changed = false;
  if (!modelSelectionPending && s.model && q('model').value !== s.model) { q('model').value = s.model; changed = true; }
  if (s.mode && reactMode !== s.mode) { reactMode = s.mode; changed = true; }
  if (changed) applyModel();
}

export function modelLabel() {
  const m = CFG.models.find((x) => x.key === (q('model') ? q('model').value : ''));
  return (m && m.label) || S.model || '-';
}
