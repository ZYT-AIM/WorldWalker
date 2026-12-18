import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { customizeDefaultPiPrompt } from '../configs/pi/WorldWalker/extensions/worldwalker-system-prompt.ts';

const modes = {
  'single-view': ['front'],
  'three-view': ['front', 'left', 'right'],
  'four-view': ['front', 'left', 'back', 'right'],
};

test('WorldWalker identity and custom prompts', () => {
  const base = 'You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.\n\nTools';
  assert.match(customizeDefaultPiPrompt(base), /^你是由卓驭科技开发的智能体 WorldWalker/);
  assert.equal(customizeDefaultPiPrompt(base, 'custom'), base);
});

for (const [setting, views] of Object.entries(modes)) {
  test(setting, async t => {
    const cwd = await mkdtemp(join(tmpdir(), 'view-tools-'));
    t.after(() => rm(cwd, { recursive: true, force: true }));
    const { default: register } = await import('../configs/pi/' + setting + '/tools.ts');
    const tools = {};
    register({ registerTool(tool) { tools[tool.name] = tool; } }, { cwd, enableMap: false });
    assert.deepEqual(Object.keys(tools), ['vln_observe', 'vln_move']);
    const observe = tools.vln_observe;
    const move = tools.vln_move;
    assert.deepEqual(Object.keys(observe.parameters.properties), ['save_dir']);
    assert.equal('view' in move.parameters.properties, views.length > 1);
    const source = { scene: 'demo', episode_id: '7', seq: 1, episode_generation: 3 };
    let instruction, command;
    t.mock.method(globalThis, 'fetch', async url => {
      const params = Object.fromEntries(url.searchParams);
      if (url.pathname === '/four-view-snapshot') {
        assert.equal(params.setting, setting);
        return Response.json({ ok: true, source, hfov: 90, views: views.map(view => ({
          view, image_data: 'data:image/jpeg;base64,' + Buffer.from(view + source.seq).toString('base64'),
        })) });
      }
      if (url.pathname === '/status') return Response.json({ ...source, status: 'done',
        since: 2, motion: { dist: 1, bearing: 0, yaw: 0, steps: 4 },
        events: [{ t: 'instr', text: instruction }, { t: 'done', text: '到达 · 本次 4 步' }] });
      if (url.pathname === '/react-reference') return Response.json({ ok: true });
      assert.equal(url.pathname, '/cmd');
      command = params;
      instruction = params.instruction;
      source.seq++;
      return new Response('ok');
    });
    const initial = await observe.execute('observe', {});
    assert.deepEqual(Object.keys(initial.details.savedPaths), views);
    const view = views.length === 4 ? 'back' : views.at(-1);
    const point = { instruction: '移动到门前', point: [510, 750] };
    if (views.length > 1) {
      await assert.rejects(move.execute('invalid', point), /必须同时传 view/);
      point.view = view;
    }
    const result = await move.execute('move', point);
    assert.equal(command.view, view);
    assert.equal(command.setting, setting);
    assert.equal(command.do, 'view_point_move');
    assert.equal(result.details.stopReason, '到达');
    assert.deepEqual(Object.keys(result.details.savedPaths), views);
    assert.equal(result.content.filter(block => block.type === 'image').length, views.length);
    for (const dir of [initial.details, result.details]) {
      assert.deepEqual((await readdir(dir.savedDir)).sort(), views.map(v => v + '.jpg').sort());
      for (const v of views) assert.equal(await readFile(dir.savedPaths[v], 'utf8'), v + dir.source.seq);
    }
    await move.execute('turn', { instruction: '原地左转90度' });
    assert.equal(command.do, 'start');
    source.seq++;
    await assert.rejects(move.execute('stale', point), /已过期/);
  });
}
