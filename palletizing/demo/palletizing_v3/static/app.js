import {View3D} from './view3d.js';

const $ = id => document.getElementById(id);
let variant = 'T3';
let state = null;
let loading = false;
// The worker picks up a reset asynchronously, so polls keep returning the *previous* ready
// scene for up to a second. Without this, accept() would re-enable the buttons on that stale
// state and a click would carry the old run_id, which the worker then silently discards.
let pendingRun;
let commandError = '';
const view = new View3D({canvas: $('view3d'), status: $('view3d-status'), caption: $('view3d-label'),
  reset: $('view3d-reset'), fit: $('view3d-fit'), auto: $('view3d-auto'),
  display: Object.fromEntries(['grid', 'axes', 'zones', 'labels', 'transparent'].map(name => [name, $(`view3d-${name}`)])),
  viewpoints: Object.fromEntries(['top', 'front', 'side'].map(name => [name, $(`view3d-${name}`)])),
  onSelect: value => { $('selection').textContent = value ? JSON.stringify(value, null, 2) : '点击 3D 中的箱件或托盘。'; }});
window.v3view = view;

function table(id, headers, rows) {
  const element = document.createElement('table');
  const head = document.createElement('thead');
  const row = document.createElement('tr');
  for (const name of headers) {
    const cell = document.createElement('th'); cell.textContent = name; row.appendChild(cell);
  }
  head.appendChild(row); element.appendChild(head);
  const body = document.createElement('tbody');
  for (const values of rows) {
    const entry = document.createElement('tr');
    for (const value of values) {
      const cell = document.createElement('td'); cell.textContent = String(value); entry.appendChild(cell);
    }
    body.appendChild(entry);
  }
  if (!rows.length) {
    const entry = document.createElement('tr'); const cell = document.createElement('td');
    cell.colSpan = headers.length; cell.textContent = '等待箱件进入场景'; entry.appendChild(cell); body.appendChild(entry);
  }
  element.appendChild(body); $(id).replaceChildren(element);
}

function error(message) {
  $('error').textContent = message; $('error').hidden = !message;
}

async function command(name, data = {}) {
  try {
    const response = await fetch(`./api/${name}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '操作失败');
    commandError = ''; error(''); return true;
  } catch (exception) {
    commandError = exception.message; error(commandError); return false;
  }
}

async function reset() {
  const data = {variant, seed: Number($('seed').value), driver: $('driver').value};
  const chunkRaw = $('n_exec').value;
  if (chunkRaw !== '') data.n_exec = Number(chunkRaw);
  const countRaw = $('count').value;
  if (countRaw !== '') data.count = Number(countRaw);
  if (['T1', 'T3'].includes(variant)) data.sku = $('sku').value;
  if ($('manifest').value !== '') data.manifest_index = Number($('manifest').value);
  pendingRun = state ? state.run_id : '';
  loading = true; $('start').disabled = true; $('step').disabled = true; $('pause').disabled = true;
  const accepted = await command('reset', data);
  if (!accepted) { loading = false; pendingRun = undefined; }
}

let manifestEpisodes = [];
async function loadManifest() {
  try {
    const response = await fetch('./api/manifest');
    if (!response.ok) throw new Error('清单接口不可用');
    manifestEpisodes = (await response.json()).episodes;
    for (const name of ['T1', 'T2', 'T3', 'T4']) {
      const rows = manifestEpisodes.filter(entry => entry.variant === name);
      if (!rows.length) continue;
      const group = document.createElement('optgroup');
      group.label = name;
      for (const entry of rows) {
        const option = document.createElement('option');
        option.value = String(entry.index);
        const shape = entry.sku || `S${entry.mix.S}M${entry.mix.M}L${entry.mix.L}`;
        option.textContent = `${entry.seed} · ${entry.group} · ${entry.count}箱 ${shape}` +
          (entry.suction_scale < 1 ? ` · 吸力${entry.suction_scale}` : '');
        group.appendChild(option);
      }
      $('manifest').appendChild(group);
    }
  } catch (exception) {
    $('manifest').title = exception.message;
  }
}
loadManifest();

$('manifest').addEventListener('change', () => {
  const entry = manifestEpisodes.find(item => String(item.index) === $('manifest').value);
  if (entry) {
    variant = entry.variant;
    $('seed').value = entry.seed;
    $('count').value = '';
    if (entry.sku) $('sku').value = entry.sku;
  }
  reset();
});
$('driver').addEventListener('change', reset);
for (const id of ['seed', 'count', 'sku']) {
  $(id).addEventListener('input', () => { $('manifest').value = ''; });
}

$('controls').addEventListener('submit', event => {event.preventDefault(); reset();});
for (const button of document.querySelectorAll('[data-variant]')) {
  button.addEventListener('click', () => {
    variant = button.dataset.variant;
    $('sku').disabled = !['T1', 'T3'].includes(variant);
    $('manifest').value = '';
    reset();
  });
}
$('start').addEventListener('click', () => command('run', {record: $('record').checked, collect: $('collect').checked, run_id: state.run_id}));
$('pause').addEventListener('click', () => command('pause', {run_id: state.run_id}));
$('step').addEventListener('click', () => command('step', {run_id: state.run_id}));
$('download-video').addEventListener('click', event => {
  if ($('download-video').getAttribute('aria-disabled') === 'true') event.preventDefault();
});
$('speed').addEventListener('change', () => command('speed', {speed: Number($('speed').value)}));
for (const name of ['overview', 'head', 'wrist']) {
  $(name).addEventListener('load', () => {$(name).hidden = false; $(`${name}-placeholder`).hidden = true;});
}

function accept(next) {
  const changedRun = state?.run_id !== next.run_id;
  state = next;
  if (changedRun) {
    $('record').checked = false;
    $('collect').checked = false;
    $('selection').textContent = '点击 3D 中的箱件或托盘。';
    for (const name of ['overview', 'head', 'wrist']) {$(name).hidden = true; $(`${name}-placeholder`).hidden = false;}
  }
  if (pendingRun !== undefined && next.run_id !== pendingRun) pendingRun = undefined;
  if (next.mode === 'loading') loading = false;
  if (next.ready && pendingRun === undefined) loading = false;
  const modes = {loading: '初始化', paused: '就绪 / 暂停', running: '运行中', complete: next.success ? '成功' : '失败', error: '错误'};
  $('connection').textContent = modes[next.mode] || '连接中';
  $('connection').dataset.tone = next.error || next.failure ? 'bad' : next.ready ? 'good' : 'idle';
  $('connection').dataset.runId = next.run_id || '';
  $('start').disabled = !next.ready || next.done || next.running || loading;
  $('pause').disabled = !next.running;
  $('step').disabled = !next.ready || next.done || next.running || loading;
  $('record').disabled = !next.ready || Boolean(next.record_option_locked) || Boolean(next.done) || loading;
  if (next.record_option_locked) $('record').checked = Boolean(next.record_enabled);
  const driver = next.driver || 'expert';
  if (!loading) $('driver').value = driver;
  $('driver').disabled = loading || !next.driver_available;
  $('driver').querySelector('[value="model"]').disabled = !next.driver_available;
  $('manifest').disabled = loading;
  $('start').textContent = driver === 'model' ? '开始推理' : '开始示范';
  $('driver-note').textContent = driver === 'model'
    ? 'π0.5 模型驱动：与闭环评测同一桥接、同一 interp-6 协议'
    : '专家示范，不代表模型推理成绩';
  $('collect').disabled = !next.ready || Boolean(next.collect_option_locked) || Boolean(next.done) || loading || driver === 'model';
  if (driver === 'model') $('collect').checked = false;
  if (next.collect_option_locked) $('collect').checked = Boolean(next.collect_enabled);
  const recording = next.recording || {status: 'idle', frame_count: 0};
  const recordingLabels = {idle: '未录制', recording: next.running ? '录制中' : '录制暂停',
    finalizing: '视频保存中', ready: recording.partial ? '部分视频已保存' : '视频已保存', error: '录像失败'};
  $('recording-status').textContent = `${recordingLabels[recording.status] || '未录制'}${recording.frame_count ? ` · ${recording.frame_count} 帧` : ''}${recording.error ? ` · ${recording.error}` : ''}`;
  $('recording-status').dataset.tone = recording.error ? 'bad' : 'idle';
  const video = recording.video_ready ? recording : next.last_video?.video_ready ? next.last_video : null;
  $('download-video').setAttribute('aria-disabled', String(!video));
  if (video) {
    $('download-video').href = `./api/result.mp4?run_id=${encodeURIComponent(video.run_id)}`;
    $('download-video').textContent = video.run_id === next.run_id ? '下载总览 MP4' : '下载上一段 MP4';
    $('video-note').textContent = `${video.partial ? '部分录像' : '总览录像'}：${video.frame_count} 帧，${video.fps} fps${video.run_id !== next.run_id ? '（上一回合）' : ''}。`;
  } else {
    $('download-video').removeAttribute('href');
    $('video-note').textContent = recording.error ? `录制失败：${recording.error}。仿真可继续。` :
      recording.status === 'recording' ? '演示结束或重建场景后可下载视频；暂停时不写入重复画面。' :
      '勾选“视频录制”后开始示范，结束后可下载 MP4。';
  }
  const collection = next.collection || {status: 'idle', rows: 0};
  const collectionLabels = {idle: '未采集', collecting: next.running ? '采集中' : '采集暂停',
    finalizing: '轨迹保存中', publishing: 'native 发布中', ready: '轨迹已保存',
    partial: '部分轨迹已保留', error: '采集失败'};
  const collectHint = collection.suggested_seed !== null && collection.suggested_seed !== undefined
    ? ` · 建议 seed ${collection.suggested_seed}` : '';
  $('collection-status').textContent = `${collectionLabels[collection.status] || '未采集'}${collection.rows ? ` · ${collection.rows} 步` : ''}${collectHint}${collection.error ? ` · ${collection.error}` : ''}`;
  $('collection-status').dataset.tone = collection.error ? 'bad' : 'idle';
  const shownCollection = collection.status !== 'idle' ? collection : next.last_collection;
  if (shownCollection && shownCollection.status === 'ready' && shownCollection.native) {
    $('collection-note').textContent = `已采集 ${shownCollection.variant} seed=${shownCollection.seed}：${shownCollection.rows} 控制步 / ${shownCollection.camera_frames} 相机帧；native ${shownCollection.native.hdf5}`;
  } else if (shownCollection && shownCollection.status === 'partial') {
    $('collection-note').textContent = `部分轨迹已保留（${shownCollection.reason}）：${shownCollection.raw_path || 'raw 目录'}；不进训练 manifest，不发布 native。`;
  } else if (shownCollection && shownCollection.error) {
    $('collection-note').textContent = `采集失败：${shownCollection.error}${collectHint}。仿真可继续。`;
  } else if (collection.status === 'collecting' || collection.status === 'finalizing' || collection.status === 'publishing') {
    $('collection-note').textContent = '演示结束或重建场景后收尾落盘；暂停不写重复行，单步按 tick 写入。';
  } else {
    $('collection-note').textContent = '勾选“轨迹数据采集”后开始示范，raw 与 native 产物落入 data/palletizing_v3/，与脚本采集同目录同格式。';
  }
  $('reset').disabled = next.mode === 'loading';
  for (const button of document.querySelectorAll('[data-variant]')) {
    button.disabled = next.mode === 'loading';
    button.setAttribute('aria-pressed', String(button.dataset.variant === (next.variant || variant)));
  }
  if (next.variant) variant = next.variant;
  $('sku').disabled = !['T1', 'T3'].includes(variant);
  $('episode').textContent = next.variant ? `${next.variant} / seed ${next.seed} / ${next.count} 箱` : '场景初始化中';
  $('verdict').textContent = modes[next.mode] || '—';
  $('stage').textContent = next.phase || '—';
  $('ticks').textContent = next.tick !== undefined ? `${next.tick} / ${(next.tick / 60).toFixed(2)} s` : '—';
  $('counts').textContent = next.counts ? `${next.count} / ${next.counts.S}:${next.counts.M}:${next.counts.L}` : '—';
  $('cups').textContent = next.robot ? `${next.robot.active_cups.reduce((a, b) => a + b, 0)} / 12` : '—';
  $('dimensions').textContent = next.pallet_mm ? `托盘 ${next.pallet_mm.slice(0, 2).join(' × ')} mm · 统一缩放 ${next.scale}` : '';
  error(commandError || next.error || (next.failure ? JSON.stringify(next.failure) : ''));
  view.update(next.view3d, next.run_id, next.mode, next.instance);
  if (!next.ready) return;
  for (const name of ['overview', 'head', 'wrist']) $(name).src = `./api/frame/${name}?run=${next.run_id}&t=${Date.now()}`;
  table('boxes', ['箱件', '箱型', '实际中心 (仿真 m)'], (next.view3d?.boxes || []).map(box => [box.id, box.sku, box.position.map(n => n.toFixed(3)).join(', ')]));
  table('slots', ['箱件', '支撑层', '目标中心 (仿真 m)'], (next.slots || []).map(row => [row.id, row.layer + 1, row.position.map(n => n.toFixed(3)).join(', ')]));
  table('catalog', ['箱型', '颜色', '原尺寸 mm', '仿真质量 kg'], Object.entries(next.catalog || {}).map(([sku, item]) => [sku, {S: '白色 white', M: '青绿色 turquoise', L: '原木色 goldenrod'}[sku], item.size_mm.join(' × '), item.mass_kg]));
  $('robot').textContent = JSON.stringify({关节角_rad: next.robot.qpos.map(n => Number(n.toFixed(3))), TCP: next.robot.tcp_pose.slice(0, 3).map(n => Number(n.toFixed(3))), 吸盘开启: Boolean(next.robot.vacuum), 相机挂载: next.camera_mounts}, null, 2);
  $('audit').textContent = JSON.stringify(next.audit, null, 2);
  const policy = next.policy;
  $('policy').textContent = !policy ? '未启用模型驱动' : JSON.stringify({
    推理次数: policy.n_inferences, 控制步: policy.n_ticks, Chunk步数: policy.n_exec,
    首次吸附tick: policy.first_seal_tick, 持箱tick: policy.seal_ticks,
    最大有效杯: policy.max_cups, 限位裁剪: policy.clip_count,
    推理间距正常: policy.infer_interval_ok, RGB字节失配: policy.rgb_mismatch,
    展开协议: policy.expansion, 错误: policy.error, 终局: next.failure || null,
  }, null, 2);
  $('events').textContent = (next.events || []).slice(-20).map(entry => JSON.stringify(entry)).join('\n');
}

async function poll() {
  try {
    const response = await fetch('./api/state', {signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw new Error('状态接口不可用');
    accept(await response.json());
  } catch (exception) {
    $('connection').textContent = '连接中断'; $('connection').dataset.tone = 'bad'; error(exception.message);
  } finally {
    setTimeout(poll, 350);
  }
}
window.addEventListener('pagehide', () => view.dispose());
poll();
