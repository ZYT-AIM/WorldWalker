// 展示导航工具和手动操作的实测位移与转角。
import { el } from '../util.js';
import { onStatus } from '../store.js';

export function build() {
  const sum = el('div.trail-sum', { text: '尚未执行动作' });
  const chips = el('div.chips');
  const pane = el('div.dk-pane.dk-pad', {}, [sum, chips]);

  onStatus((s) => measured(sum, chips, s));
  return pane;
}

function measured(sum, chips, s) {
  const mv = s.moves || [];
  const m = s.motion || { dist: 0, yaw: 0, steps: 0 };
  if (!mv.length && !m.steps) return empty(sum, chips);
  sum.innerHTML = '累计前进 <b>' + m.dist.toFixed(2) + '</b> m · 净转向 <b>'
    + m.yaw.toFixed(0) + '</b>° · 仿真步 <b>' + m.steps + '</b> · '
    + (s.manual ? '操作' : '工具')
    + ' <b>' + mv.length + '</b> 次';
  chips.innerHTML = mv.map((x) => x.kind === 'fwd'
    ? '<span class="chip ' + (x.blocked ? 'c0' : 'c1') + '">前进 ' + x.m.toFixed(2) + 'm</span>'
    : x.kind === 'back'
    ? '<span class="chip ' + (x.blocked ? 'c0' : 'c4') + '">后退 ' + x.m.toFixed(2) + 'm</span>'
    : x.kind === 'point' || x.kind === 'bbox'
    ? '<span class="chip ' + (x.blocked ? 'c0' : 'c1') + '">'
      + (x.kind === 'point' ? '点导航 ' : '框导航 ') + x.m.toFixed(2) + 'm</span>'
    : '<span class="chip ' + (x.dir === 'left' ? 'c2' : 'c3') + '">'
      + (x.dir === 'left' ? '左转 ' : '右转 ') + x.deg.toFixed(0) + '°</span>').join(' ');
}

function empty(sum, chips) {
  sum.textContent = '尚未执行动作';
  chips.replaceChildren();
}
