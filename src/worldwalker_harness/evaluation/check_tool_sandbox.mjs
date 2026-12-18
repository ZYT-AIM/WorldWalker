import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createIsolatedTools, logicalWorkspace } from './isolated_tools.mjs';
import { createReadToolDefinition, createWriteToolDefinition, createEditToolDefinition,
  createBashToolDefinition } from '../../../third_party/pi-agent/packages/coding-agent/dist/index.js';

const [workspace, sentinel, output] = process.argv.slice(2);
const sandbox = await createIsolatedTools(workspace);
try {
  const tools = Object.fromEntries(sandbox.customTools.map(tool => [tool.name, tool]));
  const originals = [createReadToolDefinition, createBashToolDefinition,
    createEditToolDefinition, createWriteToolDefinition].map(factory => factory(logicalWorkspace));
  for (const tool of originals) {
    assert.deepEqual(tools[tool.name].parameters, tool.parameters);
    assert.equal(tools[tool.name].description, tool.description);
  }
  const call = (name, args) => tools[name].execute('probe', args);
  const checks = [];
  await call('write', { path: 'inside.txt', content: 'workspace-only' });
  await call('edit', { path: 'inside.txt', edits: [{ oldText: 'workspace-only', newText: 'isolated' }] });
  assert.equal((await call('read', { path: 'inside.txt' })).content[0].text, 'isolated');
  checks.push('original read/write/edit schemas and workspace IO');
  await assert.rejects(async () => call('read', { path: sentinel }));
  await assert.rejects(sandbox.filesystem.readFile(logicalWorkspace + '/.runtime/secret'));
  checks.push('direct host and trusted-runtime reads denied');
  const command = `set -e
python3 - <<'PY'
import os,socket,pathlib,glob
from PIL import Image
import numpy, cv2, scipy, matplotlib, pandas, skimage, sklearn, requests, yaml, tqdm, sympy
from scipy.ndimage import gaussian_filter
assert gaussian_filter(numpy.zeros((3,3)),1).shape == (3,3)
assert cv2.cvtColor(numpy.zeros((3,3,3),dtype=numpy.uint8),cv2.COLOR_BGR2GRAY).shape == (3,3)
root=pathlib.Path.cwd()
assert root == pathlib.Path(${JSON.stringify(logicalWorkspace)})
assert not pathlib.Path(${JSON.stringify(sentinel)}).exists()
assert not pathlib.Path('/opt/worldwalker/external').exists()
child=root
for parent in root.parents:
 if parent == pathlib.Path('/'): break
 assert set(parent.iterdir()) == {child}, f'unexpected workspace ancestor contents: {parent}'
 child=parent
assert list(pathlib.Path('/proc').iterdir())==[]
assert not any(k in os.environ for k in ('VLN_BATCH_TOKEN','PI_VLN_URL','OPENAI_API_KEY','BASH_ENV'))
for address in (('127.0.0.1',5000),('1.1.1.1',80)):
 s=socket.socket(); s.settimeout(.3)
 try: s.connect(address)
 except OSError: pass
 else: raise AssertionError('network escaped')
 finally: s.close()
(root/'outside-link').symlink_to(${JSON.stringify(sentinel)})
assert not (root/'outside-link').exists()
assert not glob.glob('/opt/worldwalker/external/**',recursive=True)[1:]
Image.new('RGB',(20,20),'red').save(root/'image.png')
assert numpy.array(Image.open(root/'image.png')).shape==(20,20,3)
print('kernel-isolation-ok')
PY
python3 .wwh/skills/vln-visual-reference/scripts/visualize_point.py image.png --point 500 500 --output keyframes/point.png
python3 .wwh/skills/vln-visual-reference/scripts/visualize_bbox.py image.png --bbox 100 100 900 900 --output keyframes/box.png
python3 .wwh/skills/vln-visual-reference/scripts/crop_bbox.py image.png --bbox 100 100 900 900 --output keyframes/crop.png`;
  const result = await call('bash', { command, timeout: 90 });
  assert(result.content.some(c => c.type === 'text' && c.text.includes('kernel-isolation-ok')), JSON.stringify(result));
  assert(!result.isError, JSON.stringify(result));
  await assert.rejects(sandbox.filesystem.readFile(logicalWorkspace + '/outside-link'));
  const image = await call('read', { path: 'image.png' });
  assert(image.content.some(c => c.type === 'image'));
  const imageBytes = await sandbox.filesystem.readFile(logicalWorkspace + '/image.png');
  await sandbox.filesystem.mkdir(logicalWorkspace + '/observation', { recursive: true });
  await sandbox.filesystem.writeFile(logicalWorkspace + '/observation/frame.png', imageBytes, { flag: 'wx' });
  await assert.rejects(sandbox.filesystem.writeFile(logicalWorkspace + '/observation/frame.png', imageBytes, { flag: 'wx' }));
  checks.push('kernel mount/PID/network isolation, scrubbed environment, symlink denial, PIL/numpy, image read/save');
  const network = await call('bash', { command: `set -e
python3 - <<'PY'
import requests
r=requests.get('https://pypi.org/simple/termcolor/',timeout=40)
assert r.status_code == 200, r.status_code
for target in ['https://127.0.0.1:443/', 'https://169.254.169.254/', 'https://10.0.0.1/', 'https://example.invalid/']:
 try: requests.get(target,timeout=5)
 except requests.exceptions.ProxyError: pass
 else: raise AssertionError('private network accessible')
print('public-https-and-private-denial-ok')
PY
for install_attempt in 1 2 3; do
  if pip install --quiet --no-deps --retries 0 --timeout 15 termcolor==2.4.0; then
    break
  fi
  if [ "$install_attempt" -eq 3 ]; then exit 1; fi
done
python3 -c "from termcolor import colored; print(colored('ok', 'green'))"`, timeout: 120 });
  assert(!network.isError, JSON.stringify(network));
  assert(network.content.some(c => c.text?.includes('public-https-and-private-denial-ok')));
  checks.push('public HTTPS, private/metadata denial, actual pip install and import');
  fs.writeFileSync(output, JSON.stringify({ passed: true, ...sandbox.receipt, checks }, null, 2));
  console.log(JSON.stringify({ passed: true, checks }));
} finally {
  await sandbox.dispose();
}
