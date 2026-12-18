import { el } from '../util.js';
import { cmd } from '../api.js';
import { blocked } from '../lock.js';
import { pictureRect } from './view.js';

const fourDirections = [['front', '前'], ['left', '左'], ['back', '后'], ['right', '右']];
const sourceKey = (state) => JSON.stringify([
  state.scene, state.episode_id, state.episode_generation, state.seq,
]);

export function build(setting) {
  const four = setting === 'four-view';
  const directions = four ? fourDirections : fourDirections.filter(([view]) => view !== 'back');
  const title = four ? '四视角' : '三视角';
  const hint = '双击任一视角的有效深度点，可直接执行点导航';
  const note = el('span', { text: '正在加载' + title + '…' });
  let source;
  let cursor = -1;
  const images = [];
  const tiles = directions.map(([view, title]) => {
    const image = el('img', { id: view === 'front' ? 'rgb' : 'rgb-' + view, alt: title + '视角' });
    images.push(image);
    image.addEventListener('dblclick', async (event) => {
      const selected = source;
      if (!selected || blocked('four-view point move')) return;
      const rect = pictureRect(image);
      if (!rect.width || !rect.height) return;
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      if (x < 0 || x > 1 || y < 0 || y > 1) return;
      try {
        const snapshot = await fetch('/four-view-snapshot?setting=' + setting).then(response => response.json());
        if (!snapshot.ok) throw new Error(snapshot.err || '当前画面没有可用深度');
        if (sourceKey(snapshot.source) !== sourceKey(selected)) throw new Error('画面已更新，请在新画面上选点');
        const response = await cmd('view_point_move', {
          ...selected, setting, view, x: Math.round(x * 1000), y: Math.round(y * 1000),
        });
        const result = response && await response.text();
        note.textContent = result === 'ok' ? hint : result || '移动请求失败';
      } catch (error) {
        note.textContent = error.message;
      }
    });
    return el('div.four-view-tile.four-view-' + view, {}, [
      image, el('span.four-view-label', { text: title }),
    ]);
  });
  if (!four) tiles.splice(2, 0, el('div.four-view-tile.four-view-back', { 'aria-hidden': 'true' }));
  const stage = el('div.pv-stage.four-view-stage', {}, [
    el('div.four-view-grid', { 'aria-label': directions.map(([, label]) => label).join('、') + title }, tiles),
  ]);
  async function watch() {
    while (true) {
      try {
        const response = await fetch('/four-view-preview?setting=' + setting + '&after=' + cursor);
        const data = await response.json();
        if (!response.ok || !data.ok) throw new Error(data.err || title + '加载失败');
        if (!data.views) continue;
        if (data.hfov !== 90 || data.views.length !== directions.length ||
            data.views.some((item, index) => item.view !== directions[index][0])) {
          throw new Error(title + '图像顺序无效');
        }
        await Promise.all(data.views.map(({ image_data }) => {
          const image = el('img', { src: image_data });
          return image.decode?.();
        }));
        data.views.forEach((item, index) => { images[index].src = item.image_data; });
        cursor = data.cursor;
        source = data.selectable ? data.source : undefined;
        note.textContent = source ? hint : '正在更新画面…';
      } catch (error) {
        source = undefined;
        note.textContent = error.message;
        await new Promise(resolve => setTimeout(resolve, 500));
      }
    }
  }
  watch();
  return el('div.dk-pane', {}, [stage, el('div.pv-foot', {}, [note])]);
}
