// 预览 ReAct 首轮消息。编辑时保留输入框中的草稿。
import { el } from '../util.js';
import { onStatus } from '../store.js';
import { prompt as fetchPrompt, postSysPrompt } from '../api.js';
import { on } from '../bus.js';
import { params } from '../params.js';

export function build() {
  const meta = el('span.pv-meta');
  const cust = el('span');
  const editBtn = el('button.b-sm', { text: '✎ 编辑' });
  const text = el('pre.pv-text.mono', { text: '加载中…' });
  const box = el('textarea.mono', { id: 'pv-sys', spellcheck: 'false' });
  const msg = el('span.hint.flat');
  const note = el('div.hint');

  const edit = el('div.pv-edit', { hidden: true }, [
    box,
    el('div.row.btns', {}, [
      el('button.b-go', { text: '✓ 保存并生效', onclick: () => save(box.value) }),
      el('button.b-plain', { text: '↺ 恢复默认', onclick: () => save('', true) }),
      msg,
    ]),
    el('div.hint', {
      html: '改的是 system prompt（不含下面那条 user prompt）。保存后<b>正在跑的回合不受影响</b>，'
        + '下一次「开始」生效；重启控制台也还在。<br>末尾 <code>&lt;tools&gt;</code> 那段是工具说明，'
        + '<b>删掉模型就不会调用工具</b>了。参考图/红框说明由系统按附件自动追加，不写入编辑框。'
        + '想恢复点「恢复默认」。',
    }),
  ]);

  const pane = el('div.dk-pane.dk-pad', {}, [
    el('div.pv-head', {}, [
      el('div', {}, ['发送给模型的完整提示词 ', meta, ' ', cust]),
      editBtn,
    ]),
    text, edit, note,
  ]);

  let lastSys = '';
  let editing = false;
  let sig = null;         // what the preview was rendered for

  const load = () => {
    sig = signature();
    fetchPrompt(params()).then((p) => {
      text.textContent = p.text;
      meta.textContent = p.label + ' · 每轮最多 ' + p.max_calls_per_turn
        + ' 个工具调用 · 预算 ' + p.maxtools + ' 次';
      // The full preview may include a runtime visual-context suffix. Keep that
      // out of the editor or saving once would accidentally make it permanent.
      lastSys = p.sys_edit_text || p.sys_text || '';
      cust.textContent = p.sys_custom
        ? (p.sys_tools ? '· 自定义 system prompt' : '· 自定义 system prompt（⚠ 无工具说明）')
        : '';
      cust.className = p.sys_custom && !p.sys_tools ? 'warn' : 'cust';
    }).catch(() => { text.textContent = '加载失败' });
  };

  const toggleEdit = () => {
    editing = !editing;
    // Prefilled with the prompt currently in force (default or saved custom) --
    // an empty box would invite writing a prompt with no tool schemas in it.
    if (editing) box.value = lastSys;
    edit.hidden = !editing;
    text.hidden = editing;
    editBtn.textContent = editing ? '✕ 取消编辑' : '✎ 编辑';
    msg.textContent = '';
  };
  editBtn.addEventListener('click', toggleEdit);

  const save = (body, refill) => postSysPrompt(body).then((j) => {
    msg.textContent = j.custom
      ? '已生效（' + j.len + ' 字）' + (j.saved ? '' : '　⚠ 没写进磁盘：' + j.err)
        + (j.tools ? '' : '　⚠ 没有工具说明')
      : '已恢复默认';
    load();
    // 恢复默认 should leave the editor showing what is in force, not the
    // discarded text -- but the server has to answer first for lastSys to be new.
    if (refill && editing) setTimeout(() => { if (editing) box.value = lastSys }, 300);
  }).catch(() => { msg.textContent = '保存失败' });

  note.textContent = '每批工具执行完后，模型会收到新的画面。';
  editBtn.title = '修改 ReAct 系统提示词，下次开始导航时生效。';
  on('cfg', () => { if (visible(pane)) load() });

  onStatus(() => {
    if (!visible(pane)) return;
    const now = signature();
    if (now !== sig) load();
  });

  return pane;
}

/** A tab that is not on top is display:none, and so has no layout boxes. */
const visible = (n) => n.isConnected && !n.hidden && n.offsetParent !== null;

/** Everything outside this panel that changes the rendered prompt. */
function signature() {
  const p = params();
  return [p.maxtools, p.instruction, p.reference_kind].join('|');
}
