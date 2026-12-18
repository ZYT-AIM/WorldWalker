import { FrameBuffer } from './buffer.js';
import { readImages } from './images.js';

const $ = id => document.getElementById(id);
const api = (route, params = {}) => '/replay/api/' + route + '?' + new URLSearchParams(params);
async function json(route, params, signal) {
  const r = await fetch(api(route, params), {signal});
  const data = await r.json();
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}
function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function time(seconds) {
  return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
}
function showError(error) { $('error').textContent = error.message || String(error); $('error').hidden = false; }
function tags(entry, target) {
  target.replaceChildren(element('span', entry.model, 'tag'), element('span', entry.map ? '有地图' : '无地图', 'tag map'));
}
let offset = 0, total = 0, selected = '', listGeneration = 0, loadGeneration = 0;
let listAbort, episodeAbort, plan, buffer, cursor = 0, playing = false, cards = [];
let cacheTimer, buffering = false, diskState = null;
let lastDrawCursor = -1;
let lastClock = 0, fractional = 0, lastImage = -2, lastPose = -1;

async function list() {
  const generation = ++listGeneration;
  listAbort?.abort(); listAbort = new AbortController();
  $('count').textContent = '正在读取…';
  try {
    const data = await json('episodes', {dataset:$('dataset').value, model:$('model').value,
      map:$('map').value, q:$('search').value, offset, limit:30}, listAbort.signal);
    if (generation !== listGeneration) return;
    total = data.total; $('count').textContent = `${total.toLocaleString()} 条回合`;
    $('page').textContent = total ? `${Math.floor(offset/30)+1} / ${Math.ceil(total/30)}` : '0 / 0';
    $('prev').disabled = offset === 0; $('next').disabled = offset+30 >= total;
    $('episodes').replaceChildren();
    for (const entry of data.episodes) {
      const button = element('button', null, 'episode-item' + (entry.id === selected ? ' selected' : ''));
      button.dataset.id = entry.id;
      const labels = element('div', null, 'tags'); tags(entry, labels);
      button.append(labels, element('p', entry.instruction), element('span', `${entry.scene} · #${entry.episode_id}`, 'subtle'));
      button.addEventListener('click', () => load(entry.id));
      $('episodes').append(button);
    }
    if (!total) $('episodes').append(element('p', '当前标签组合下没有回合。', 'empty'));
  } catch (e) { if (e.name !== 'AbortError') showError(e); }
}

async function load(id) {
  const generation = ++loadGeneration;
  clearTimeout(cacheTimer); diskState=null; $('disk-cache').textContent = '正在准备磁盘缓存…';
  episodeAbort?.abort(); episodeAbort = new AbortController();
  buffer?.close(); buffer = null; plan = null; playing = false; buffering = false; cursor = 0;
  fractional = 0; lastImage = -2; lastPose = -1; lastDrawCursor = -1; selected = id;
  $('view-label').textContent = '轨迹重渲染';
  $('play').disabled = $('restart').disabled = $('scrub').disabled = true;
  $('play').textContent = '▶ 播放'; $('error').hidden = true;
  $('stage-status').hidden = false; $('stage-status').textContent = '正在读取轨迹和模型输出…';
  $('messages').replaceChildren(); $('original').hidden = true; $('original').removeAttribute('src');
  $('original-empty').hidden = false;
  $('view').getContext('2d').clearRect(0, 0, $('view').width, $('view').height);
  document.querySelectorAll('.episode-item').forEach(n => n.classList.toggle('selected', n.dataset.id === id));
  try {
    const data = await json('episode', {id}, episodeAbort.signal);
    if (generation !== loadGeneration) return;
    plan = data;
    if ($('dataset').value !== plan.entry.dataset) {
      $('dataset').value = plan.entry.dataset;
      offset=0; list();
    }
    const url = new URL(location.href); url.searchParams.set('id', id); history.replaceState(null, '', url);
    tags(plan.entry, $('tags'));
    const success = plan.result.navigation_success;
    if (typeof success === 'boolean') $('tags').append(element('span', success ? '原回合成功' : '原回合未成功', success ? 'tag score' : 'tag failure'));
    $('instruction').textContent = plan.entry.instruction;
    $('metadata').textContent = `${plan.entry.scene} · 回合 ${plan.entry.episode_id} · ${plan.recorded_poses} 个记录位姿 · ${plan.path_length_m.toFixed(2)} m`;
    $('camera').textContent = `归档相机：${plan.camera.width} × ${plan.camera.height}，水平视场角 ${plan.camera.hfov_deg}°，高度 ${plan.camera.camera_height_m} m。`;
    $('warnings').textContent = plan.warnings.join(' ');
    $('view').width = plan.camera.width; $('view').height = plan.camera.height;
    $('scrub').max = plan.frames.length-1; $('scrub').value = 0;
    $('scrub').disabled = $('restart').disabled = $('play').disabled = false;
    createMessages();
    cacheProgress(id, generation);
    buffer = new FrameBuffer(plan, async (pose, signal) => {
      const response = await fetch(api('frame', {id, revision:data.revision, pose}), {signal});
      if (!response.ok) {
        const error = await response.json(); throw new Error(error.error || `渲染失败 ${response.status}`);
      }
      return createImageBitmap(await response.blob());
    }, () => { if (generation === loadGeneration) draw(); }, async (poses, signal, accept) => {
      const response = await fetch(api('frames', {id, revision:data.revision, poses:poses.join(',')}), {signal});
      if (!response.ok) { const error=await response.json(); throw new Error(error.error || '批量取帧失败'); }
      await readImages(response, createImageBitmap, accept);
      return new Map();
    }, Number($('cache-budget').value)*1024**2);
    buffer.seek(0); draw();
  } catch (error) {
    if (error.name !== 'AbortError' && generation === loadGeneration) {
      showError(error); $('stage-status').textContent = '此回合暂不可回放，请查看错误或选择其他回合。';
    }
  }
}

async function cacheProgress(id, generation) {
  try {
    const state = await json('cache', {id});
    if (generation !== loadGeneration) return;
    diskState=state;
    const gib = bytes => (bytes/1024**3).toFixed(2);
    $('disk-cache').textContent = `磁盘缓存 ${state.cached} / ${state.total} 帧 · 总占用 ${gib(state.bytes)} / ${gib(state.limit_bytes)} GiB` +
      (state.error ? ` · 预缓存暂停：${state.error}` : state.cached >= state.total ? ' · 已就绪' : state.active ? ' · 后台准备中' : '');
  } catch (error) {
    if (generation !== loadGeneration) return;
    $('disk-cache').textContent = '暂时无法读取缓存进度';
  }
  if (generation === loadGeneration && buffering) draw();
  if (generation === loadGeneration) cacheTimer = setTimeout(() => cacheProgress(id, generation), 2000);
}

function createMessages() {
  cards = plan.messages.map((message, index) => {
    const card = element('article', null, 'message' + (message.role === 'toolResult' ? ' tool-result' : ''));
    const label = message.role === 'assistant' ? plan.entry.model : message.role === 'user' ? '导航任务' : `工具返回 · ${message.tool || ''}`;
    card.hidden = true;
    const title = element('button', null, 'message-title');
    title.append(element('span', label), element('span', time(message.frame/plan.fps)));
    title.addEventListener('click', () => seek(message.frame)); card.append(title);
    const body = element('div', null, 'message-body');
    const blockViews = message.blocks.map(block => {
      const container = element('div', null, block.type === 'thinking' ? 'thinking' : '');
      if (block.type === 'thinking') container.append(element('span', '思考', 'block-label'));
      if (block.type === 'toolCall') container.append(element('span', `调用 ${block.name}`, 'block-label'));
      const text = element(block.type === 'toolCall' ? 'pre' : 'span', ''); container.append(text); body.append(container);
      container.hidden = true;
      return {container, text, full:block.text};
    });
    card.append(body); $('messages').append(card);
    return {card, blockViews, last:-1, message, index};
  });
}

function transcript() {
  let active = -1, image = plan.initial_image;
  for (const item of cards) {
    const m = item.message;
    const visible = cursor >= m.frame;
    if (visible && m.image != null) image = m.image;
    const fraction = !visible ? 0 : m.role !== 'assistant' ? 1 : Math.min(1, (cursor-m.frame)/Math.max(1, m.end_frame-m.frame));
    const length = item.blockViews.reduce((n, b) => n+b.full.length, 0);
    let remaining = Math.floor(length*fraction);
    if (remaining !== item.last) {
      item.last = remaining;
      for (const block of item.blockViews) {
        const n = Math.min(block.full.length, Math.max(0, remaining));
        block.text.textContent = block.full.slice(0,n);
        block.container.hidden = !block.text.textContent.trim();
        remaining -= block.full.length;
      }
    }
    item.card.hidden = !visible || !item.blockViews.some(block => !block.container.hidden);
    if (!item.card.hidden) active = item.index;
    item.card.classList.toggle('current', !item.card.hidden && cursor <= m.end_frame);
  }
  const followKey = active < 0 ? '' : `${active}:${cards[active].last}`;
  if (active >= 0 && $('follow').checked && $('messages').dataset.active !== followKey) {
    const box = $('messages'), card = cards[active].card;
    box.scrollTop = Math.max(0, card.offsetTop-box.offsetTop-18,
                            card.offsetTop-box.offsetTop+card.offsetHeight-box.clientHeight+18);
    box.dataset.active = followKey;
  }
  if (image !== lastImage) {
    lastImage = image;
    $('original').hidden = image == null; $('original-empty').hidden = image != null;
    if (image != null) {
      $('original').src = api('image', {id:plan.id, index:image});
      $('original-label').textContent = plan.images[image].label;
    }
  }
}

function trail() {
  const canvas = $('trail'), ctx = canvas.getContext('2d'), poses = plan.anchors;
  const positions = poses.map(a => a.position), current = plan.poses[plan.frames[cursor]];
  const xs = positions.map(p => p[0]), zs = positions.map(p => p[2]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), z0 = Math.min(...zs), z1 = Math.max(...zs);
  const scale = Math.min((canvas.width-40)/Math.max(.5,x1-x0), (canvas.height-36)/Math.max(.5,z1-z0));
  const xy = p => [canvas.width/2+(p[0]-(x0+x1)/2)*scale, canvas.height/2+(p[2]-(z0+z1)/2)*scale];
  ctx.clearRect(0,0,canvas.width,canvas.height);
  function line(points, color, width) {
    ctx.beginPath(); points.forEach((p,i) => { const [x,y] = xy(p); i ? ctx.lineTo(x,y) : ctx.moveTo(x,y); });
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  }
  line(positions, '#85959d44', 1.5);
  line([...poses.filter(a => a.frame<=cursor).map(a => a.position),current.position], '#26865b', 2.5);
  const [x,y] = xy(current.position), [w,qx,qy,qz] = current.rotation_wxyz;
  const dx = -2*(qx*qz+w*qy), dz = -(1-2*(qx*qx+qy*qy));
  ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fillStyle='#0969da';ctx.fill();
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+dx*14,y+dz*14);ctx.strokeStyle='#0969da';ctx.lineWidth=2;ctx.stroke();
}

function draw() {
  if (!plan || !buffer) return;
  const image = buffer.image(cursor), error = buffer.error(cursor);
  const pose = plan.frames[cursor];
  if (image && pose !== lastPose) {
    $('view').getContext('2d').drawImage(image,0,0,$('view').width,$('view').height); lastPose = pose;
    $('view-label').textContent = '轨迹重渲染';
  }
  $('stage-status').hidden = !!image && !error && !buffering;
  $('stage-status').textContent = error || '正在加载场景与预渲染画面…';
  if (buffering) {
    const state = buffer.readiness();
    $('stage-status').textContent = state.error || `浏览器已收到 ${state.ready} / ${state.total} 帧${diskState ? ` · 服务器已缓存 ${diskState.cached} / ${diskState.total} 帧` : ''}，备齐后自动继续…`;
    if (state.error) { playing=false; buffering=false; $('play').textContent='▶ 播放'; showError(state.error); }
  }
  if (error) { playing=false; $('play').textContent='▶ 播放'; showError(new Error(error)); }
  $('scrub').value = cursor;
  $('clock').textContent = `${time(cursor/plan.fps)} / ${time(plan.duration)}`;
  $('buffer').textContent = `前方可播 ${(buffer.readyFrames(cursor)/plan.fps/Number($('speed').value)).toFixed(1)} 秒 · 内存 ${buffer.cache.size} 帧 / ${(buffer.cache.size*buffer.frameBytes/1024**2).toFixed(0)} MiB`;
  if (lastDrawCursor !== cursor) { transcript(); trail(); lastDrawCursor = cursor; }
}

function seek(frame) {
  if (!plan) return;
  cursor = Math.max(0, Math.min(plan.frames.length-1, Math.round(frame)));
  fractional=0; buffer.seek(cursor); buffering=playing && $('wait-cache').checked; draw();
}
function tick(now) {
  const dt = Math.min(.1,(now-lastClock)/1000); lastClock=now;
  if (playing && plan && buffer && buffering) {
    const state = buffer.readiness();
    if (state.error) { draw(); }
    else if (!$('wait-cache').checked || state.complete) { buffering=false; fractional=0; draw(); }
    // Waiting time never becomes a jump in the replay clock.
    requestAnimationFrame(tick); return;
  }
  if (playing && plan && buffer) {
    fractional += dt*plan.fps*Number($('speed').value);
    const advance = Math.floor(fractional);
    if (advance > 0) {
      const next = Math.min(plan.frames.length-1, cursor+advance);
      if (buffer.image(next)) { cursor=next; fractional-=advance; buffer.seek(cursor); draw(); }
      else {
        fractional=0; buffer.seek(next); buffering=$('wait-cache').checked;
        if (buffering) draw();
        if (!buffering) { $('stage-status').hidden=false; $('stage-status').textContent=buffer.error(next)||'正在缓冲重渲染画面…'; }
        if (buffer.error(next)) { playing=false; $('play').textContent='▶ 播放'; showError(new Error(buffer.error(next))); }
      }
      if (cursor === plan.frames.length-1) { playing=false; $('play').textContent='↺ 重新播放'; }
    }
  }
  requestAnimationFrame(tick);
}

for (const id of ['dataset','model','map']) $(id).addEventListener('change', () => {offset=0;list();});
let searchTimer;
$('search').addEventListener('input', () => {clearTimeout(searchTimer);searchTimer=setTimeout(() => {offset=0;list();},250);});
$('prev').onclick = () => {offset=Math.max(0,offset-30);list();};
$('next').onclick = () => {offset+=30;list();};
$('play').onclick = () => {
  if (!plan) return;
  if (cursor===plan.frames.length-1) seek(0);
  playing=!playing; fractional=0; buffering=playing && $('wait-cache').checked; $('play').textContent=playing?'Ⅱ 暂停':'▶ 播放';
  draw();
};
$('wait-cache').onchange = () => { buffering=playing && $('wait-cache').checked; fractional=0; draw(); };
$('cache-budget').value = matchMedia('(max-width:700px)').matches ? '256' : '1024';
try { const saved=localStorage.getItem('vln.replay.cacheMiB'); if (['256','512','1024','2048'].includes(saved)) $('cache-budget').value=saved; } catch(e) {}
$('cache-budget').onchange = () => {
  const value=$('cache-budget').value;
  try { localStorage.setItem('vln.replay.cacheMiB',value); } catch(e) {}
  buffer?.setBudget(Number(value)*1024**2); draw();
};
$('restart').onclick = () => seek(0);
$('scrub').oninput = () => seek(Number($('scrub').value));
$('fullscreen').onclick = () => $('view').parentElement.requestFullscreen?.().catch(showError);
$('theme').onclick = () => {
  const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';
  document.documentElement.dataset.theme=theme;
  try {localStorage.setItem('vln.theme',theme);} catch(e) {}
};
$('error').onclick=()=>$('error').hidden=true;
$('original').onload=()=>{
  if(plan && cursor===0 && lastImage===plan.initial_image && !buffer?.image(0)) {
    $('view').getContext('2d').drawImage($('original'),0,0,$('view').width,$('view').height);
    $('view-label').textContent='归档首帧 · 重渲染加载中';
  }
};
window.addEventListener('pagehide',()=>{clearTimeout(cacheTimer);buffer?.close();episodeAbort?.abort();listAbort?.abort();});
requestAnimationFrame(tick);

try {
  const catalog = await json('catalog');
  for (const d of catalog.datasets) {
    const option=element('option',`${d.label} · ${d.count.toLocaleString()}`); option.value=d.id; $('dataset').append(option);
  }
  for (const model of new Set(catalog.variants.map(source=>source.model))) {
    const option=element('option',model); option.value=model; $('model').append(option);
  }
  $('total').textContent=`6 个数据集 · ${catalog.total.toLocaleString()} 条回合`;
  if (catalog.errors.length) showError(new Error(catalog.errors.map(e=>e.source+': '+e.error).join('\n')));
  await list();
  const id=new URL(location.href).searchParams.get('id');
  if (id) await load(id);
} catch(error) { showError(error); $('total').textContent='数据目录加载失败'; }
