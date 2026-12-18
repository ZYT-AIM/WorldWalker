// Drag anywhere on the map; unmoved clicks retain the existing double-click action.
import { ls } from './util.js';

export function makeMinimapDraggable(mini, stage, anchor) {
  const positionKey = 'vln.simple.minimap.position.v2';
  let position = null;
  try {
    const saved = JSON.parse(ls.get(positionKey, 'null'));
    if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) position = saved;
  } catch (_) {}
  let drag = null;
  let suppressClickUntil = 0;
  const clamp = (value, max) => Math.max(0, Math.min(Math.max(0, max), value));
  function dimensions() {
    const area = stage.getBoundingClientRect();
    const box = mini.getBoundingClientRect();
    return { area, box, maxX: Math.max(0, area.width - box.width), maxY: Math.max(0, area.height - box.height) };
  }
  function place(x, y) {
    const { maxX, maxY } = dimensions();
    const left = clamp(x, maxX), top = clamp(y, maxY);
    mini.style.left = left + 'px'; mini.style.top = top + 'px';
    mini.style.right = 'auto'; mini.style.bottom = 'auto';
    return { x: maxX ? left / maxX : 0, y: maxY ? top / maxY : 0 };
  }
  function restore() {
    if (drag) return;
    const { area, box, maxX, maxY } = dimensions();
    if (position) {
      place(position.x * maxX, position.y * maxY);
    } else {
      const home = anchor.getBoundingClientRect();
      if (home.width && home.height) {
        place(home.right - area.left - box.width - 16, home.bottom - area.top - box.height - 16);
      }
    }
  }
  const image = mini.querySelector('img');
  if (image) image.draggable = false;
  mini.addEventListener('dragstart', (event) => event.preventDefault());
  mini.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || event.isPrimary === false || event.target.closest('button')) return;
    const { area, box } = dimensions();
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY,
      left: box.left - area.left, top: box.top - area.top, moved: false };
    event.preventDefault();
    event.stopPropagation();
  });
  window.addEventListener('pointermove', (event) => {
    if (!drag || event.pointerId !== drag.id) return;
    if (!drag.moved) {
      if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) return;
      drag.moved = true;
      mini.setPointerCapture(event.pointerId);
      mini.classList.add('is-dragging');
    }
    event.preventDefault();
    position = place(drag.left + event.clientX - drag.x, drag.top + event.clientY - drag.y);
  });
  function finish(event) {
    if (!drag || event.pointerId !== drag.id) return;
    const moved = drag.moved;
    drag = null; mini.classList.remove('is-dragging');
    if (moved) {
      suppressClickUntil = performance.now() + 400;
      if (position) ls.set(positionKey, JSON.stringify(position));
    }
    if (mini.hasPointerCapture(event.pointerId)) mini.releasePointerCapture(event.pointerId);
  }
  window.addEventListener('pointerup', finish);
  window.addEventListener('pointercancel', finish);
  mini.addEventListener('lostpointercapture', finish);
  for (const type of ['click', 'dblclick']) mini.addEventListener(type, (event) => {
    if (performance.now() < suppressClickUntil && !event.target.closest('button')) {
      event.preventDefault(); event.stopImmediatePropagation();
    }
  }, true);
  window.addEventListener('resize', restore);
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(restore);
    observer.observe(stage);
    observer.observe(anchor);
    observer.observe(mini);
  }
  requestAnimationFrame(restore);
}
