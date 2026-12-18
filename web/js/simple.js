// 精简页面复用同一个会话、场景切换、流式画面和终端，不另建导航流程。
import { $, el } from './util.js';
import { CFG, S, onStatus, startPolling } from './store.js';
import { getJSON, cmd } from './api.js';
import { copyInstruction } from './panels/instr.js';
import { initTheme } from './theme.js';
import { initLock } from './lock.js';
import { Dock } from './dock.js';
import * as controls from './controls.js';
import * as view from './panels/view.js';
import * as multiView from './panels/four-view.js';
import { initViewMode, viewTitles } from './view-mode.js';
import * as map from './panels/map.js';
import * as terminal from './panels/terminal.js';
import { applySceneLabels } from './scene-labels.js';
import { makeMinimapDraggable } from './minimap.js';
import { defaultViewAspect } from './simple-aspect.js';
import { bindKeyboard, createManualDriver } from './panels/manual.js';

export const LAYOUT_KEY = 'vln.simple.layout.v2';
export const DEFAULT = {
  t: 'split', dir: 'row', sizes: [60, 40], kids: [
    { t: 'tabs', ids: ['view'], active: 0 },
    { t: 'split', dir: 'col', sizes: [18, 18, 64], kids: [
      { t: 'tabs', ids: ['scenes'], active: 0 },
      { t: 'tabs', ids: ['task'], active: 0 },
      { t: 'tabs', ids: ['agent'], active: 0 },
    ] },
  ],
};
let dock = null;
const labels = { idle: '空闲', running: '运行中', loading: '加载场景中', manual: '手动移动', done: '已完成', stopped: '已停止', error: '出错' };
let referenceKey = '';
export function renderTask(status) {
  $('episode-instruction').textContent = status.instruction || '此回合没有默认导航指令';
  $('episode-status').textContent = '回合 ' + status.episode_id + ' · ' + status.step + ' 步';
  $('state').textContent = labels[status.status] || status.status;
  $('state').className = 'pill s-' + status.status;
  $('episode-reference').hidden = !status.react_reference?.episode_reference;
  const key = JSON.stringify([status.backend, status.scene, status.episode_id, status.episode_generation]);
  if (key === referenceKey) return;
  referenceKey = key;
  $('episode-copy-text').hidden = true;

}

getJSON('/config.json').then(async (cfg) => {
  await applySceneLabels(cfg);
  Object.assign(CFG, cfg);
  initTheme($('btn-theme'));
  initLock($('btn-lock'), cmd);
  bindKeyboard(createManualDriver());
  const scenes = controls.build();
  // 同步资产、场景、回合及适用的语言和能力筛选。
  for (const child of scenes.children) {
    if (['model', 'mode', 'maxtools'].some(id => child.querySelector('#' + id))
        || ['model-desc', 'mode-desc'].includes(child.id)) {
      child.classList.add('advanced-settings');
    }
  }
  scenes.classList.add('simple-scenes');
  const reset = el('button.b-plain', { id: 'episode-reset', text: '回到起点',
    onclick: () => cmd('reset') });
  const viewSetting = initViewMode();
  const copyText = el('textarea', { id: 'episode-copy-text', readonly: true, hidden: true,
    'aria-label': '可复制的导航指令' });
  const copy = el('button.b-plain', { text: '复制指令', type: 'button' });
  copy.addEventListener('click', async () => {
    if (!S.instruction) return;
    try {
      const prompt = S.instruction;
      copyText.hidden = false;
      copyText.value = prompt;
      const copied = await copyInstruction(copyText, prompt);
      copyText.hidden = copied;
      copy.textContent = copied ? '已复制' : '按 Ctrl+C / ⌘C';
    } catch (error) {
      copy.textContent = error.message;
    }
    setTimeout(() => { copy.textContent = '复制指令'; }, 2500);
  });
  const task = el('div.dk-pane.task-content', {}, [
    el('p.subtle', { id: 'episode-status' }),
    el('p.subtle', { text: '默认导航指令' }),
    el('p.task-text', { id: 'episode-instruction', text: '加载中…' }),
    el('div.row', {}, [copy, el('a', { id: 'episode-reference', href: '/react-reference.jpg',
      target: '_blank', rel: 'noopener', text: '打开参考图', hidden: true })]),
    copyText,
  ]);
  const agent = terminal.build({ sessionLabels: true, viewSetting });
  for (const button of agent.tools) button.classList.add('session-tool');
  const vision = viewSetting ? multiView.build(viewSetting) : view.build();
  const mini = el('aside.simple-minimap', { 'aria-label': '平面图' });
  const enlarge = el('button.b-plain', { id: 'minimap-size', text: '放大',
    'aria-expanded': 'false', onclick: () => {
      const expanded = !mini.classList.contains('is-expanded');
      mini.classList.toggle('is-expanded', expanded);
      enlarge.textContent = expanded ? '缩小' : '放大';
      enlarge.setAttribute('aria-expanded', String(expanded));
    } });
  const mapHandle = el('div.minimap-heading', { title: '拖动标题或地图图片可移动小地图' }, [el('span', { text: '平面图' }), enlarge]);
  mini.append(mapHandle, map.build());
  const visionStage = vision.querySelector('.pv-stage');
  const workbench = $('simple-workbench');
  const front = vision.querySelector('#rgb').parentNode;
  workbench.appendChild(mini);
  dock = new Dock($('dock'), [
    { id: 'view', title: viewTitles[viewSetting], el: vision },
    { id: 'scenes', title: '场景与回合', el: scenes },
    { id: 'task', title: '导航指令', el: task, tools: [reset] },
    { id: 'agent', title: 'nav-agent', el: agent.el, tools: agent.tools },
  ], DEFAULT, { storageKey: viewSetting ? LAYOUT_KEY + ".multi-view" : LAYOUT_KEY });
  dock.render();
  const aspect = defaultViewAspect(dock, visionStage, viewSetting ? 1 : 4 / 3);
  makeMinimapDraggable(mini, workbench, front);
  $('btn-layout').addEventListener('click', () => {
    if (confirm('把窗口布局恢复成默认？')) { dock.reset(); aspect.reset(); }
  });
  onStatus(renderTask);
  startPolling(250);
}).catch((error) => {
  console.error('[simple] boot failed', error);
  $('state').textContent = '连接失败';
  $('dock').replaceChildren(el('p', { text: '页面加载失败：' + error.message }));
});
