import { ls } from './util.js';

// Fit only the default arrangement. Dock drag/resize remains unconstrained.
export function defaultViewAspect(dock, stage, aspect = 4 / 3) {
  const marker = dock.storageKey + '.default-4x3';
  const legacy = JSON.stringify(dock.def);
  let fittedGroup;
  const isDefault = () => {
    const saved = ls.get(dock.storageKey, '');
    return !saved || saved === legacy || saved === ls.get(marker, '');
  };
  const clearSize = () => {
    if (!fittedGroup) return;
    fittedGroup.style.height = '';
    fittedGroup.style.alignSelf = '';
  };
  function fit() {
    if (!isDefault() || dock.maxed) return false;
    const tree = dock.tree;
    const group = dock.find('view')?.node;
    if (tree.t !== 'split' || tree.dir !== 'row' || tree.kids.length !== 2 || tree.kids[0] !== group) return false;
    const sash = [...tree._el.children].find(node => node.classList.contains('dk-sash'));
    if (!sash) return false;
    // A second measurement accounts for footer wrapping after the width changes.
    for (let pass = 0; pass < 2; pass++) {
      const outer = tree._el.getBoundingClientRect();
      const box = group._el.getBoundingClientRect();
      const picture = stage.getBoundingClientRect();
      const width = outer.width - sash.getBoundingClientRect().width;
      const chromeWidth = box.width - picture.width;
      const chromeHeight = box.height - picture.height;
      const imageWidth = Math.min((outer.height - chromeHeight) * aspect, width - 320 - chromeWidth);
      if (picture.height <= 0 || imageWidth < 120) return false;
      const left = imageWidth + chromeWidth;
      tree.sizes = [left / width * 100, (width - left) / width * 100];
      group._el.style.flex = `0 0 ${left}px`;
      group._el.style.height = `${imageWidth / aspect + chromeHeight}px`;
      group._el.style.alignSelf = 'flex-start';
      tree.kids[1]._el.style.flex = '1 1 0px';
      fittedGroup = group._el;
    }
    dock.save();
    ls.set(marker, ls.get(dock.storageKey, ''));
    return true;
  }
  let pending = false;
  const schedule = () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; fit(); });
  };
  window.addEventListener('resize', schedule);
  dock.root.addEventListener('dblclick', event => {
    if (event.target.closest('.dk-tab')) schedule();
  });
  window.addEventListener('pointerup', () => requestAnimationFrame(() => {
    if (!isDefault()) { clearSize(); ls.del(marker); }
  }));
  schedule();
  return { fit, reset: () => { ls.del(marker); schedule(); } };
}
