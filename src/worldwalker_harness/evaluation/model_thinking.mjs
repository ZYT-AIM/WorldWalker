import { getSupportedThinkingLevels } from '../../../third_party/pi-agent/packages/ai/dist/models.js';
export function requireThinkingLevel(model, level) {
  if (!model) throw new Error('Model is not registered');
  const supported = getSupportedThinkingLevels(model);
  if (!supported.includes(level)) {
    throw new Error(`${model.provider}/${model.id} does not support thinking ${level}; supported: ${supported.join(', ')}`);
  }
  return supported;
}
