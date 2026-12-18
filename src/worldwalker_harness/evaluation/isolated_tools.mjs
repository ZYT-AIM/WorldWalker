import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import { createReadToolDefinition, createWriteToolDefinition, createEditToolDefinition,
  createBashToolDefinition } from '../../../third_party/pi-agent/packages/coding-agent/dist/index.js';

export const logicalWorkspace = '/opt/worldwalker/workspace';

export async function createIsolatedTools(workspace) {
  const process = spawn('python3', ['-B', '-m',
    'worldwalker_harness.evaluation.tool_sandbox', '--workspace', workspace],
    { stdio: ['pipe', 'pipe', 'pipe'] });
  let nextId = 0;
  const pending = new Map();
  let stderr = '';
  let readyResolve;
  let readyReject;
  const ready = new Promise((resolve, reject) => { readyResolve = resolve; readyReject = reject; });
  const lines = readline.createInterface({ input: process.stdout });
  process.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-10000); });
  const fail = error => {
    readyReject(error);
    for (const item of pending.values()) item.reject(error);
    pending.clear();
  };
  process.on('error', fail);
  process.on('exit', (code, signal) => fail(new Error(`tool sandbox exited (${code ?? signal}): ${stderr}`)));
  lines.on('line', line => {
    let message;
    try { message = JSON.parse(line); } catch { fail(new Error('invalid sandbox response')); return; }
    if (message.ready) { readyResolve(message); return; }
    const item = pending.get(message.id);
    if (!item) return;
    if (message.chunk) { item.onData?.(Buffer.from(message.chunk, 'base64')); return; }
    pending.delete(message.id);
    if (message.error) item.reject(Object.assign(new Error(message.error), { code: message.code }));
    else item.resolve(message.result);
  });
  const timer = setTimeout(() => { process.kill(); fail(new Error('tool sandbox startup timed out')); }, 180000);
  let receipt;
  try { receipt = await ready; } finally { clearTimeout(timer); }
  if (receipt.pid !== 1 || receipt.isolation !== 'workspace-public-https-v3') {
    process.kill();
    throw new Error('tool sandbox PID/isolation mismatch');
  }
  function rpc(op, data, onData) {
    return new Promise((resolve, reject) => {
      const id = ++nextId;
      pending.set(id, { resolve, reject, onData });
      process.stdin.write(JSON.stringify({ id, op, ...data }) + '\n', error => {
        if (error) { pending.delete(id); reject(error); }
      });
    });
  }
  function toolPath(value) {
    if (typeof value !== 'string') throw new Error('workspace path required');
    let absolute = path.resolve(logicalWorkspace, value);
    if (absolute === workspace || absolute.startsWith(workspace + path.sep)) {
      absolute = logicalWorkspace + absolute.slice(workspace.length);
    }
    if (absolute !== logicalWorkspace && !absolute.startsWith(logicalWorkspace + path.sep)) {
      throw new Error('path is outside the tool workspace');
    }
    return absolute;
  }
  const filesystem = {
    readFile: async value => Buffer.from(await rpc('read', { path: toolPath(value) }), 'base64'),
    writeFile: async (value, data, options) => rpc('write', { path: toolPath(value),
      data: Buffer.from(data).toString('base64'), exclusive: options?.flag === 'wx' }),
    mkdir: async (value, options) => rpc('mkdir', { path: toolPath(value), recursive: options?.recursive ?? true }),
    unlink: async value => rpc('unlink', { path: toolPath(value) }),
    rmdir: async value => rpc('rmdir', { path: toolPath(value) }),
    readdir: async value => rpc('readdir', { path: toolPath(value) }),
    realpath: async value => rpc('realpath', { path: toolPath(value) }),
    access: async value => rpc('access', { path: toolPath(value) }),
  };
  const read = createReadToolDefinition(logicalWorkspace, { operations: { ...filesystem,
    detectImageMimeType: async value => {
      const bytes = await filesystem.readFile(value);
      if (bytes.subarray(0, 3).equals(Buffer.from([255, 216, 255]))) return 'image/jpeg';
      if (bytes.subarray(0, 8).equals(Buffer.from([137,80,78,71,13,10,26,10]))) return 'image/png';
      if (bytes.subarray(0, 3).toString() === 'GIF') return 'image/gif';
      if (bytes.subarray(0, 2).toString() === 'BM') return 'image/bmp';
      if (bytes.subarray(0, 4).toString() === 'RIFF' && bytes.subarray(8, 12).toString() === 'WEBP') return 'image/webp';
      return null;
    } } });
  const originalRead = read.execute;
  read.execute = (id, args, ...rest) => originalRead(id, { ...args, path: toolPath(args.path) }, ...rest);
  const bash = createBashToolDefinition(logicalWorkspace, { operations: {
    exec: async (command, _cwd, options) => {
      if (options.signal?.aborted) throw new Error('Operation aborted');
      const abort = () => process.kill();
      options.signal?.addEventListener('abort', abort, { once: true });
      try { return await rpc('bash', { command, timeout: options.timeout }, options.onData); }
      finally { options.signal?.removeEventListener('abort', abort); }
    },
  } });
  const originalBash = bash.execute;
  bash.execute = async (...args) => {
    const result = await originalBash(...args);
    const fullOutput = result.details?.fullOutputPath;
    if (!fullOutput) return result;
    const published = path.join(logicalWorkspace, '.tool-tmp', path.basename(fullOutput));
    await filesystem.writeFile(published, await fs.readFile(fullOutput), { flag: 'wx' });
    await fs.unlink(fullOutput);
    return { ...result, details: { ...result.details, fullOutputPath: published },
      content: result.content.map(item => item.type === 'text'
        ? { ...item, text: item.text.replaceAll(fullOutput, published) } : item) };
  };
  return { receipt, filesystem,
    customTools: [read, bash, createEditToolDefinition(logicalWorkspace, { operations: filesystem }),
      createWriteToolDefinition(logicalWorkspace, { operations: filesystem })],
    async dispose() {
      process.stdin.end();
      if (process.exitCode !== null || process.signalCode !== null) return;
      await new Promise(resolve => {
        const timer = setTimeout(() => { process.kill(); resolve(); }, 5000);
        process.once('exit', () => { clearTimeout(timer); resolve(); });
      });
    },
  };
}
