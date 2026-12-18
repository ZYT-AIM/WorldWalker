import { installContextLimit } from './context_limit.mjs';
import { requireThinkingLevel } from './model_thinking.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager }
  from '../../../third_party/pi-agent/packages/coding-agent/dist/index.js';
import projectModels from '../../../configs/pi/project-models.ts';
import registerWorldWalkerSystemPrompt, { customizeDefaultPiPrompt }
  from '../../../configs/pi/WorldWalker/extensions/worldwalker-system-prompt.ts';
import { installToolBudget } from './tool_budget.mjs';
import { createIsolatedTools, logicalWorkspace } from './isolated_tools.mjs';
import { modelHttpSettings } from './model_http_timeout.mjs';

const cwd = process.cwd();
const runtime = path.join(cwd, '.runtime');
const controller = process.env.PI_VLN_URL;
const modelUrl = process.env.VLN_BATCH_MODEL_URL;
const modelProvider = process.env.VLN_BATCH_MODEL_PROVIDER || 'sglang-local';
const modelId = process.env.VLN_BATCH_MODEL_ID || 'qwen3.6-35b-a3b';
const toolSetting = process.env.VLN_BATCH_TOOL_SETTING || 'single-view';
const isolation = process.env.VLN_BATCH_ISOLATION || 'workspace-public-https-v3';
if (!['single-view', 'three-view', 'four-view'].includes(toolSetting)) throw new Error('unknown batch tool setting: ' + toolSetting);
if (isolation !== 'workspace-public-https-v3') throw new Error(toolSetting + ' requires strict tool isolation');
const {default: registerViewTools} = await import(`../../../configs/pi/${toolSetting}/tools.ts`);
if (!controller || (!modelUrl && !['remote-models', 'remote-api'].includes(modelProvider))) throw new Error('explicit per-episode controller and model URLs required');
const projectSettings = modelHttpSettings(modelProvider, modelId,
  JSON.parse(fs.readFileSync(path.join(cwd, '.pi/settings.json'), 'utf8')));
const rawFetch = globalThis.fetch;
globalThis.fetch = (input, options = {}) => {
  const url = typeof input === 'string' || input instanceof URL ? String(input) : input.url;
  if (new URL(url).origin === new URL(controller).origin) {
    const headers = new Headers(options.headers);
    headers.set('X-VLN-Batch-Token', process.env.VLN_BATCH_TOKEN);
    options = { ...options, headers };
  }
  return rawFetch(input, options);
};
fs.mkdirSync(runtime, { recursive: true });
fs.mkdirSync(path.join(runtime, 'tmp'), { recursive: true });
process.env.TMPDIR = path.join(runtime, 'tmp');
const agentsContent = fs.readFileSync(path.join(cwd, 'AGENTS.md'), 'utf8');
fs.writeFileSync(path.join(runtime, 'AGENTS.loaded.md'), agentsContent);
fs.writeFileSync(path.join(runtime, 'http-timeouts.json'), JSON.stringify({
  modelProvider, modelId, httpIdleTimeoutMs: projectSettings.httpIdleTimeoutMs ?? null,
  providerTimeoutMs: projectSettings.retry?.provider?.timeoutMs ?? null,
}));
const sandbox = await createIsolatedTools(cwd);
fs.writeFileSync(path.join(runtime, 'isolation.json'), JSON.stringify(sandbox.receipt));
const isolatedVln = pi => registerViewTools(pi, { cwd: logicalWorkspace, filesystem: sandbox.filesystem, enableMap: false });
const settingsManager = SettingsManager.inMemory({ ...projectSettings,
  packages: [], extensions: [], skills: [], prompts: [], themes: [] });
const modelRuntime = await ModelRuntime.create({ authPath: path.join(runtime, 'auth.json'),
  modelsPath: null, modelsStorePath: path.join(runtime, 'models-store'), refreshOnCreate: false });
const registerModels = (pi) => projectModels({ ...pi, registerProvider(name, config) {
  pi.registerProvider(name, modelUrl && name === modelProvider ? { ...config,
    models: config.models.map(model => model.id === modelId ? { ...model, baseUrl: modelUrl } : model),
  } : config);
} });
registerModels({ registerProvider: (name, config) => modelRuntime.registerProvider(name, config) });
const loader = new DefaultResourceLoader({ cwd, agentDir: runtime, settingsManager,
  noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
  agentsFilesOverride: () => ({ agentsFiles: [{ path: path.join(logicalWorkspace, 'AGENTS.md'),
    content: agentsContent }] }),
  skillsOverride: base => ({ ...base, skills: base.skills.map(skill => ({
    ...skill, promptPath: path.relative(cwd, skill.filePath),
  })) }),
  additionalSkillPaths: [path.join(cwd, '.pi/skills/vln-visual-reference')],
  extensionFactories: [isolatedVln, registerModels, registerWorldWalkerSystemPrompt],
});
await loader.reload();
if (loader.getSkills().skills.map(skill => skill.name).join(',') !== 'vln-visual-reference') {
  throw new Error(toolSetting + ' must load the visual reference skill');
}
const selectedModel = modelRuntime.getModel(modelProvider, modelId);
const selectedThinking = process.env.VLN_BATCH_THINKING_LEVEL || 'medium';
requireThinkingLevel(selectedModel, selectedThinking);
const sessionManager = SessionManager.create(cwd, path.join(runtime, 'sessions'));
const { session } = await createAgentSession({ cwd: logicalWorkspace, agentDir: runtime, settingsManager, modelRuntime,
  model: selectedModel, thinkingLevel: selectedThinking,
  resourceLoader: loader, sessionManager, customTools: sandbox.customTools });
if (process.env.VLN_BATCH_THINKING_LEVEL && session.thinkingLevel !== process.env.VLN_BATCH_THINKING_LEVEL) {
  throw new Error('model changed the requested thinking level: ' + session.thinkingLevel);
}
fs.writeFileSync(path.join(runtime, 'system-prompt.txt'),
  customizeDefaultPiPrompt(session.systemPrompt, loader.getSystemPrompt()));
const activeTools = session.getActiveToolNames();
if (!activeTools.includes('vln_observe') || !activeTools.includes('vln_move') ||
    activeTools.includes('vln_map')) {
  throw new Error('batch tool registration mismatch: ' + JSON.stringify({ toolSetting, activeTools }));
}
fs.writeFileSync(path.join(runtime, 'tool-registration.json'),
  JSON.stringify({ toolSetting, activeTools, isolation, thinkingLevel: session.thinkingLevel,
    contextWindow: selectedModel.contextWindow, maxTokens: selectedModel.maxTokens,
    compaction: settingsManager.getCompactionSettings() }));
const maxToolCalls = Number(process.env.VLN_BATCH_MAX_TOOL_CALLS || 100);
const budget = installToolBudget(session, maxToolCalls);
const contextLimit = installContextLimit(session, settingsManager);
let turns = 0;
let retries = 0;
let termination = 'error';
let lastStopReason = null;
try {
  session.subscribe((event) => {
    if (event.type === 'auto_retry_start') retries++;
    if (['message_end', 'tool_execution_end', 'auto_retry_start', 'auto_retry_end'].includes(event.type)) {
      process.stdout.write(JSON.stringify(event) + '\n');
    }
    if (event.type === 'turn_end') turns++;
    if (event.type === 'message_end' && event.message.role === 'assistant') lastStopReason = event.message.stopReason;
  });
  if (process.env.VLN_BATCH_DRY_RUN === '1') {
    console.log(JSON.stringify({ initialized: true, context: loader.getAgentsFiles().agentsFiles.map(x => x.path),
      model: modelId, provider: modelProvider, toolSetting, tools: activeTools,
      thinkingLevel: session.thinkingLevel,
      skills: loader.getSkills().skills.map(x => x.name),
      modelMaxTokens: modelRuntime.getModel(modelProvider, modelId).maxTokens,
      compaction: settingsManager.getCompactionSettings() }));
    termination = 'dry_run';
  } else {
    try {
      await session.prompt(process.env.VLN_BATCH_INSTRUCTION);
    } catch (error) {
      if (!budget.reached && !contextLimit.reached) throw error;
    }
    termination = contextLimit.reached ? 'context_length' : budget.reached ? 'tool_limit' : lastStopReason === 'stop' ? 'normal' : (lastStopReason || 'incomplete');
  }
} finally {
  fs.writeFileSync(path.join(runtime, 'agent-result.json'), JSON.stringify({ termination, lastStopReason, toolCalls: budget.calls, maxToolCalls, turns, retries, toolSetting, activeTools, session: sessionManager.getSessionFile() }));
  session.dispose();
  if (sandbox) await sandbox.dispose();
}
