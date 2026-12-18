import fs from 'node:fs';
import { configureHttpDispatcher } from '../../../third_party/pi-agent/packages/coding-agent/dist/core/http-dispatcher.js';

export function modelHttpSettings(provider, modelId, settings) {
  let timeoutMs = settings.retry?.provider?.timeoutMs ?? settings.httpIdleTimeoutMs;
  if (provider === 'sglang-local') {
    const profiles = JSON.parse(fs.readFileSync(new URL('../../../serving/model-profiles.json', import.meta.url), 'utf8'));
    const profile = Object.values(profiles).find(item => item.model_id === modelId);
    timeoutMs = profile?.request_timeout_ms ?? timeoutMs;
  }
  if (timeoutMs === undefined) return settings;
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0) throw new Error('invalid model request timeout');
  configureHttpDispatcher(timeoutMs);
  return { ...settings, httpIdleTimeoutMs: timeoutMs,
    retry: { ...settings.retry, provider: { ...settings.retry?.provider, timeoutMs } } };
}
