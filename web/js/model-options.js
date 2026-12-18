// Shared by both console pages. Unknown/stale status fails closed.
export function updateModelOptions(select, models, availability = {}) {
  for (const option of select.options) {
    const model = models.find(item => item.key === option.value);
    const state = availability[option.value];
    const disabled = state?.available !== true;
    const label = (model?.label || option.value) + (disabled ? '（不可用）' : '');
    if (option.disabled !== disabled) option.disabled = disabled;
    if (option.textContent !== label) option.textContent = label;
    option.title = disabled ? state?.reason || '正在检测模型服务' : '';
  }
}
