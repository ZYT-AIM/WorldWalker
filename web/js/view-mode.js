const modes = { 1: '', 3: 'three-view', 4: 'four-view' };
export const viewTitles = { '': '第一视角', 'three-view': '三视角', 'four-view': '四视角' };

export function initViewMode() {
  const url = new URL(window.location.href);
  const select = document.getElementById('view-mode');
  const mode = url.searchParams.get('view');
  select.value = Object.hasOwn(modes, mode) ? mode : '1';
  select.addEventListener('change', () => {
    if (select.value === '1') url.searchParams.delete('view');
    else url.searchParams.set('view', select.value);
    window.location.assign(url.href);
  });
  for (const link of document.querySelectorAll('#top nav a[href="/"], #top nav a[href="/static/simple.html"]')) {
    if (select.value !== '1') {
      const target = new URL(link.href);
      target.searchParams.set('view', select.value);
      link.href = target.href;
    }
  }
  return modes[select.value];
}
