import { createInstructionsProbe } from './probe_instructions.mjs';
import { requireThinkingLevel } from './model_thinking.mjs';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
import { ModelRuntime } from '../../../third_party/pi-agent/packages/coding-agent/dist/index.js';
import projectModels from '../../../configs/pi/project-models.ts';
const [provider, id, output, url = '', thinking = 'medium', multiViewObservation, viewSetting] = process.argv.slice(2);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'vln-provider-probe-'));
try {
  const runtime = await ModelRuntime.create({authPath:path.join(temp,'auth.json'),modelsPath:null,
    modelsStorePath:path.join(temp,'models'),refreshOnCreate:false});
  projectModels({registerProvider(name, config) {
    runtime.registerProvider(name, name === provider && url ? {...config,
      models:config.models.map(m => m.id === id ? {...m,baseUrl:url} : m)} : config);
  }});
  const model = runtime.getModel(provider,id);
  assert(model, 'model must be registered');
  requireThinkingLevel(model, thinking);
  const isGpt6 = ['remote-models', 'remote-api'].includes(provider) && ['gpt-6-astra', 'gpt-6.1-sol'].includes(id);
  const messages = [{role:'user',timestamp:Date.now(), content: provider === 'sglang-local'
    ? 'What is 17 times 23? Give a brief answer.' : 'Reply with a short greeting.'}];
  const instructionProbe = createInstructionsProbe(provider);
  const payloads = [];
  const options = {fetch:instructionProbe.fetch, maxTokens: 2048, reasoning:thinking,
    signal:AbortSignal.timeout(600000),
    onPayload(payload) { instructionProbe.onPayload?.(payload); payloads.push(structuredClone(payload)); }};
  const reply = await runtime.completeSimple(model, {systemPrompt:instructionProbe.systemPrompt,messages}, options);
  fs.writeFileSync(output,JSON.stringify({provider,id,baseUrl:model.baseUrl,reply},null,2));
  assert(reply.stopReason === 'stop' && reply.content.some(c => c.type === 'text' && c.text.trim()),
    'registered provider did not return a complete text response');
  if (isGpt6) {
    const sent = payloads.at(-1);
    assert(sent?.reasoning?.effort === thinking && sent.reasoning.summary === 'detailed',
      'GPT-6 must request the selected reasoning level with detailed summaries');
    fs.writeFileSync(output, JSON.stringify({provider,id,baseUrl:model.baseUrl,reply,
      request_reasoning:sent.reasoning, effective_instructions:await instructionProbe.verify?.()},null,2));
  }
  if (provider === 'sglang-local') {
    const thoughts = reply.content.filter(c => c.type === 'thinking').map(c => c.thinking).join('\n');
    const enabled = thinking !== 'off';
    assert(enabled ? thoughts.trim() : !thoughts.trim(), 'response thinking does not match requested mode');
    messages.push(reply, {role:'user',timestamp:Date.now(),content:'Now add one to that answer.'});
    const followup = await runtime.completeSimple(model, {messages}, {...options, signal:AbortSignal.timeout(600000)});
    const sent = payloads.at(-1);
    assert(payloads.every(p => p.chat_template_kwargs?.enable_thinking === enabled), 'request thinking does not match requested mode');
    const preserveThinking = model.compat.chatTemplateKwargs.preserve_thinking;
    assert(typeof preserveThinking === 'boolean', 'explicit history setting required');
    assert(sent.chat_template_kwargs?.preserve_thinking === preserveThinking, 'wrong history setting');
    if (enabled) assert(sent.messages.some(m => m.role === 'assistant' && m.reasoning_content === thoughts),
      'previous reasoning missing from the next request');
    assert(followup.stopReason === 'stop' && followup.content.some(c => c.type === 'text' && c.text.trim()),
      'followup response incomplete');
    assert(followup.content.some(c => c.type === 'thinking' && c.thinking.trim()) === enabled,
      'followup thinking does not match requested mode');
    fs.writeFileSync(output, JSON.stringify({provider,id,baseUrl:model.baseUrl,reply,followup,
      thinking_enabled:enabled, history_reasoning_sent:enabled, preserve_thinking:preserveThinking,
      request_thinking:payloads.map(p => p.chat_template_kwargs),
      history_reasoning_chars:thoughts.length},null,2));
  }
  if (multiViewObservation) {
    const count = {'single-view': 1, 'three-view': 3, 'four-view': 4}[viewSetting];
    assert(count);
    const {default: registerMultiView} = await import(`../../../configs/pi/${viewSetting}/tools.ts`);
    const tools = [];
    registerMultiView({registerTool({name, description, parameters}) { tools.push({name, description, parameters}); }},
      {enableMap: false});
    const content = JSON.parse(fs.readFileSync(multiViewObservation, 'utf8'));
    const images = content.filter(block => block.type === 'image');
    assert.equal(images.length, count);
    const call = { type: 'toolCall', id: 'call_four_view_probe', name: 'vln_observe',
      arguments: {} };
    const observationMessages = [
      { role: 'user', timestamp: Date.now(), content: '先调用 vln_observe，随后直接用一句话回答画面中一个可辨认的物体。' },
      { ...reply, stopReason: 'toolUse', content: [call] },
      { role: 'toolResult', timestamp: Date.now(), toolCallId: call.id, toolName: call.name, content, isError: false },
    ];
    const seen = await runtime.completeSimple(model, {systemPrompt:instructionProbe.systemPrompt, messages:observationMessages, tools},
      {...options, signal:AbortSignal.timeout(600000)});
    assert(seen.stopReason === 'stop' && seen.content.some(block => block.type === 'text' && block.text.trim()),
      'provider did not complete the four-view tool result');
    const sent = payloads.at(-1);
    if (provider === 'sglang-local') {
      assert.equal(sent.chat_template_kwargs?.enable_thinking, thinking !== 'off');
      assert.deepEqual(sent.tools.map(tool => tool.function.name), ['vln_observe', 'vln_move']);
      const sentImages = sent.messages.flatMap(message => Array.isArray(message.content)
        ? message.content.filter(block => block.type === 'image_url').map(block => block.image_url.url) : []);
      assert.deepEqual(sentImages, images.map(image => 'data:image/jpeg;base64,' + image.data));
    }
    const receipt = JSON.parse(fs.readFileSync(output, 'utf8'));
    fs.writeFileSync(output, JSON.stringify({...receipt, four_view_tool_result: {images: images.length, reply: seen}}, null, 2));
  }
} finally { fs.rmSync(temp,{recursive:true,force:true}); }
