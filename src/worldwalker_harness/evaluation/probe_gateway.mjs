import { createInstructionsProbe } from './probe_instructions.mjs';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ModelRuntime } from '../../../third_party/pi-agent/packages/coding-agent/dist/index.js';
import registerViewTools from '../../../configs/pi/single-view/tools.ts';
import projectModels from '../../../configs/pi/project-models.ts';

const [provider, id, output, url = '', thinking = 'high'] = process.argv.slice(2);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'vln-gateway-probe-'));
const receipt = { passed: false, provider, id, thinking, toolSetting: 'single-view', requests: [], replies: [] };
try {
  const runtime = await ModelRuntime.create({ authPath: path.join(temp, 'auth.json'), modelsPath: null,
    modelsStorePath: path.join(temp, 'models'), refreshOnCreate: false });
  projectModels({ registerProvider(name, config) {
    runtime.registerProvider(name, name === provider && url ? { ...config, baseUrl: url } : config);
  } });
  const model = runtime.getModel(provider, id);
  assert(model && model.thinkingLevelMap?.[thinking] === thinking, 'requested thinking must not be clamped');
  const tools = [];
  registerViewTools({ registerTool({name, description, parameters}) {
    tools.push({name, description, parameters});
  } }, {enableMap: false});
  const imageFor = text => ({ type: 'image', mimeType: 'image/jpeg',
    data: execFileSync('python3', ['-c',
      'from PIL import Image,ImageDraw,ImageFont; import io,base64,sys; im=Image.new("RGB",(768,384),"white"); ImageDraw.Draw(im).text((60,120),sys.argv[1],fill="black",font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",100)); b=io.BytesIO(); im.save(b,format="JPEG"); print(base64.b64encode(b.getvalue()).decode())', text],
      { encoding: 'utf8', timeout: 60000 }).trim() });
  const firstImage = imageFor('NAV 472');
  const lastImage = imageFor('NAV 815');
  const messages = [{ role: 'user', timestamp: Date.now(), content:
    'This is a tool protocol test. First call vln_observe with save_dir observation/probe. Do not answer yet.' }];
  const instructionProbe = createInstructionsProbe(provider);
  const call = async () => {
    const reply = await runtime.completeSimple(model, { systemPrompt:instructionProbe.systemPrompt, messages, tools }, { reasoning: thinking, fetch:instructionProbe.fetch,
      signal: AbortSignal.timeout(600000), onPayload(payload) {
        instructionProbe.onPayload?.(payload);
        if (model.api === 'openai-responses') {
          assert.equal(payload.reasoning?.effort, thinking);
          receipt.requests.push({model:payload.model, reasoning:payload.reasoning,
            tools:payload.tools, history_reasoning:payload.input.filter(m => m.type === 'reasoning')});
        } else {
          assert.equal(payload.reasoning_effort, thinking);
          const assistant = payload.messages.filter(m => m.role === 'assistant');
          receipt.requests.push({ model: payload.model, reasoning_effort: payload.reasoning_effort,
            enable_thinking: payload.enable_thinking, thinking: payload.thinking,
            max_tokens: payload.max_tokens, max_completion_tokens: payload.max_completion_tokens,
            tools: payload.tools.map(t => t.function),
            history_reasoning_chars: assistant.map(m => (m.reasoning_content || '').length) });
        }
      } });
    receipt.replies.push(reply);
    assert(!['error', 'aborted', 'length'].includes(reply.stopReason), reply.errorMessage || reply.stopReason);
    messages.push(reply);
    return reply;
  };
  const first = await call();
  const observeCall = first.content.find(c => c.type === 'toolCall' && c.name === 'vln_observe');
  assert(observeCall, 'observe tool call missing');
  assert.deepEqual(observeCall.arguments, { save_dir: 'observation/probe' });
  messages.push({ role: 'toolResult', toolCallId: observeCall.id, toolName: observeCall.name,
    timestamp: Date.now(), isError: false, content: [{ type: 'text', text:
      'Fixture observation saved to observation/probe/front.jpg.' }, firstImage] });
  messages.push({ role: 'user', timestamp: Date.now(), content:
    'Continue the protocol test: call vln_move once with instruction 向左转90度。 Omit point. This fixture performs no real movement.' });
  const second = await call();
  const move = second.content.find(c => c.type === 'toolCall' && c.name === 'vln_move');
  assert(move, 'move tool call missing');
  assert(move.arguments.instruction.includes('90'), 'rotation instruction missing');
  assert.deepEqual(Object.keys(move.arguments), ['instruction'], 'rotation added visual arguments');
  messages.push({ role: 'toolResult', toolCallId: move.id, toolName: move.name, timestamp: Date.now(),
    isError: false, content: [{ type: 'text', text: 'Fixture completed.' }, lastImage] });
  messages.push({ role: 'user', timestamp: Date.now(), content: [
    { type: 'text', text: 'Transcribe exactly all text printed in the most recent observation image returned by vln_move. No commentary or tools.' }] });
  const final = await call();
  assert.equal(final.stopReason, 'stop');
  assert(final.content.some(c => c.type === 'text' && /NAV\s*815/.test(c.text)), 'vision did not identify latest observation');
  for (let i = 1; i < receipt.requests.length; i++) {
    if (model.api === 'openai-responses') {
      const previous = receipt.replies.slice(0, i).flatMap(r => r.content
        .filter(c => c.type === 'thinking' && c.thinkingSignature).map(c => JSON.parse(c.thinkingSignature)));
      for (const item of previous) assert(receipt.requests[i].history_reasoning
        .some(sent => JSON.stringify(sent) === JSON.stringify(item)), 'Responses history reasoning missing');
    } else {
      const previous = receipt.replies.slice(0, i).map(r => r.content.filter(c => c.type === 'thinking').map(c => c.thinking).join(''));
      previous.forEach((s, j) => { if (s.length) assert.equal(receipt.requests[i].history_reasoning_chars[j], s.length); });
    }
  }
  receipt.effective_instructions = await instructionProbe.verify?.();
  receipt.passed = true;
  receipt.vision = true;
  receipt.tools = true;
  receipt.checkedAt = new Date().toISOString();
} catch (error) {
  receipt.error = String(error);
  process.exitCode = 1;
} finally {
  fs.writeFileSync(output, JSON.stringify(receipt, null, 2) + '\n');
  fs.rmSync(temp, { recursive: true, force: true });
}
console.log(JSON.stringify({ passed: receipt.passed, id, thinking, error: receipt.error }));
