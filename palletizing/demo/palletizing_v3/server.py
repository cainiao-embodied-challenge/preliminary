import io
import json
from pathlib import Path
from queue import Empty, Queue
import re
from threading import Lock, Thread
import time
from uuid import uuid4

from flask import Flask, jsonify, request, send_file, send_from_directory
import numpy as np
from PIL import Image

from .collection import TrajectoryCollector
from .recording import OverviewRecording
from .runtime import prepare
from envs.palletizing_v3.dataset import STRIDE, policy_observation


ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).with_name('static')
MESHES = ROOT / 'assets/embodiments/ur5-wsg/meshes/ur5/visual'
RECORDINGS = ROOT / 'result/palletizing_v3/recordings'
DELIVERY = ROOT / 'data/palletizing_v3'
VISUAL_NAMES = {'base.glb', 'shoulder.glb', 'upperarm.glb', 'forearm.glb',
                'wrist1.glb', 'wrist2.glb', 'wrist3.glb'}

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pallet_v3_scoring as scoring
SCORING_CFG = scoring.load_scoring_config()


def pose_record(entity):
    return {'position': entity.pose.p.tolist(), 'quaternion': entity.pose.q.tolist()}


def scene_packet(task, run_id):
    links = [{'name': name, **pose_record(link.entity)} for name, link in task.robot.links.items()]
    manifest = list(task.robot.visual_manifest)
    for name, spec in task.world.visual_records.items():
        if name in task.world.pallets:
            continue
        anchor = 'world:' + name
        links.append({'name': anchor, **pose_record(task.world.solids[name])})
        manifest.append({'link': anchor, 'name': name, 'type': 'box', 'size': spec['size'],
                         'position': [0, 0, 0], 'quaternion': [1, 0, 0, 0], 'color': spec['color']})
    boxes = []
    for id_, box in task.world.boxes.items():
        if id_ in task.retired:
            continue
        rgb = task.config['cartons'][box.sku]['color']
        color = '#' + ''.join(f'{round(value * 255):02x}' for value in rgb)
        boxes.append({'id': id_, 'sku': box.sku, 'size': box.size.tolist(), 'color': color,
                      **pose_record(box.entity)})
    pallets = [{'name': name, 'size': pallet.size.tolist(), 'color': '#ad7840',
                **pose_record(pallet.entity)} for name, pallet in task.world.pallets.items()]
    zones = [{'name': name, 'size': [*pallet.size[:2].tolist(), .001],
              'position': [*pallet.center[:2].tolist(), .001], 'quaternion': [1, 0, 0, 0],
              'color': '#6aa9ba'} for name, pallet in task.world.pallets.items()]
    return {'run_id': run_id, 'tick': task.ticks, 'links': links, 'robot_manifest': manifest,
            'boxes': boxes, 'pallets': pallets, 'zones': zones}


class Worker:
    def __init__(self, policy_factory=None, manifest=None):
        self.commands, self.lock = Queue(), Lock()
        self.instance = uuid4().hex
        self.run_id = None
        self.speed = 1.
        self.recordings = {}
        self.record_enabled = self.record_option_locked = False
        self.record_start_error = None
        self.last_video_id = None
        self.collections = {}
        self.collect_enabled = self.collect_option_locked = False
        self.collect_start_error = None
        self.last_collection_id = None
        self.policy_factory = policy_factory
        self.manifest = list(manifest or [])
        self.driver = 'expert'
        self.policy = None
        self.policy_error = None
        self.policy_stats = {}
        self.spec = None
        self._camera_cache = None
        self.state = {'ready': False, 'running': False, 'error': None, 'mode': 'loading'}
        self.images = {}
        self.thread = Thread(target=self.loop, daemon=True)
        self.thread.start()
        # 启动默认取 clean-eligible 的 T3 seed17（count=None 流稳定）；seed0 在 count=None 下冷启动初始垛边缘不稳。
        self.commands.put(('reset', {'variant': 'T3', 'seed': 17, 'sku': 'L'}))

    def recording_state(self):
        recording = self.recordings.get(self.run_id)
        if recording:
            return recording.snapshot()
        return {'status': 'error' if self.record_start_error else 'idle',
                'error': self.record_start_error, 'frame_count': 0, 'fps': 10,
                'run_id': self.run_id, 'video_ready': False, 'partial': False,
                'start_tick': None, 'end_tick': None, 'width': None, 'height': None}

    def finish_recording(self, task, reason, frame=None):
        recording = self.recordings.get(self.run_id)
        if recording is None:
            return
        if recording.status in ('idle', 'recording'):
            if frame is None and reason == 'shutdown':
                try:
                    frame = task.frames()['overview']
                except Exception:
                    reason = 'error'
            if frame is not None:
                recording.append(frame, task.ticks, final=True)
            with self.lock:
                self.state['recording'] = {**recording.snapshot(), 'status': 'finalizing'}
            recording.finish(reason=reason, task_success=task.success)
        if recording.ready:
            with self.lock:
                self.last_video_id = self.run_id

    def last_collection_snapshot(self):
        previous = self.collections.get(self.last_collection_id)
        if previous and previous.run_id != self.run_id and previous.status in ('ready', 'partial', 'error'):
            return previous.snapshot()
        return None

    def collection_state(self):
        collector = self.collections.get(self.run_id)
        if collector:
            return collector.snapshot()
        previous = self.collections.get(self.last_collection_id)
        if previous and previous.status in ('ready', 'partial', 'error'):
            return previous.snapshot()
        return {'status': 'error' if self.collect_start_error else 'idle',
                'error': self.collect_start_error, 'run_id': self.run_id,
                'variant': None, 'seed': None, 'index': None, 'rows': 0, 'camera_frames': 0,
                'reason': None, 'suggested_seed': None, 'partial': False,
                'raw_path': None, 'native': None}

    def finish_collection(self, task, reason):
        collector = self.collections.get(self.run_id)
        if collector is None or collector.status != 'collecting':
            return
        with self.lock:
            self.state['collection'] = {**collector.snapshot(), 'status': 'finalizing'}
        collector.finish(task, reason)

    def start_policy(self, task, spec):
        """Bind the eval bridge to this scene. Same plugin, same interp-6 protocol as
        eval_pallet_v3.py, so what the panel shows is the evaluation arm's behaviour."""
        self.policy_error = None
        self.policy_stats = {}
        self._camera_cache = None
        if self.policy is None:
            self.policy = self.policy_factory()
        self.policy.configure({**spec, 'qlimits': task.robot.qlimits.tolist()})
        self.policy.reset()

    def model_step(self, task):
        need_overview = 'overview' in getattr(self.policy, 'cameras', ())
        current = task.get_obs(include_images=task.ticks % STRIDE == 0, include_overview=need_overview)
        if 'cameras' in current:
            self._camera_cache = current['cameras']
        if self._camera_cache is None:
            raise RuntimeError('No initial camera observation')
        current['cameras'] = self._camera_cache
        action = np.asarray(self.policy(policy_observation(current)), dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all() or action[6] not in (0., 1.):
            raise ValueError('Policy must return finite absolute six-joint targets plus binary vacuum')
        tick = task.ticks
        task.take_action(action)
        advanced = task.ticks - tick
        # 关早停后 motion_collision veto 不步进物理（advanced==0）但不再置 done；容忍 0/1。
        if advanced not in (0, 1):
            raise RuntimeError('take_action advanced an unexpected number of control ticks')

    def advance(self, task):
        collector = self.collections.get(self.run_id)
        if collector is not None and collector.status == 'collecting':
            collector.append_tick(task)
        elif self.driver == 'model':
            self.model_step(task)
        else:
            task.expert_step()

    def policy_state(self):
        if self.driver != 'model' or self.policy is None:
            return None
        try:
            self.policy_stats = self.policy.stats()
        except Exception as exc:
            self.policy_error = f'{type(exc).__name__}: {exc}'
        return {**self.policy_stats, 'error': self.policy_error}

    def publish(self, task, running):
        for collector in list(self.collections.values()):
            collector.poll()
        frames = task.frames()
        recording = self.recordings.get(self.run_id)
        if recording and recording.status in ('idle', 'recording'):
            recording.append(frames['overview'], task.ticks, final=task.done)
        if task.done:
            self.finish_recording(task, 'complete', frames['overview'])
            self.finish_collection(task, 'complete')
        images = {}
        for name, frame in frames.items():
            stream = io.BytesIO()
            Image.fromarray(frame).save(stream, format='JPEG', quality=85)
            images[name] = stream.getvalue()
        if task.done and getattr(self, 'final_scores', None) is None:
            try:
                scoring.settle_wait(task, SCORING_CFG)
                self.final_scores = scoring.score_scene(task, task.variant, SCORING_CFG)
            except Exception as exc:
                self.final_scores = {'error': f'{type(exc).__name__}: {exc}'}
        report = task.report()
        if getattr(self, 'final_scores', None):
            report['scores'] = self.final_scores
            report['process_score'] = self.final_scores.get('process_score')
            report['task_score'] = self.final_scores.get('task_score')
            report['overall_score'] = self.final_scores.get('overall_score')
        state = task.robot.state()
        robot = {key: value.tolist() if hasattr(value, 'tolist') else value for key, value in state.items()}
        mode = 'complete' if task.done else 'running' if running else 'paused'
        previous_video = self.recordings.get(self.last_video_id)
        report.update(ready=True, running=running, error=None, run_id=self.run_id, instance=self.instance,
                      mode=mode, speed=self.speed, view3d=scene_packet(task, self.run_id), robot=robot,
                      catalog=task.config['cartons'], scale=task.config['scale'],
                      pallet_mm=task.config['pallet_mm'], gap_mm=task.config['gap_mm'],
                      camera_mounts={'head': {'link': 'base_link', 'position': task.robot.head_pose().p.tolist()},
                                     'wrist': {'link': 'wrist_3_link', 'position': task.robot.wrist_pose().p.tolist(),
                                               'local_position': task.robot.wrist_local.p.tolist(),
                                               'local_quaternion_wxyz': task.robot.wrist_local.q.tolist()}},
                      slots=[{'id': p.box_id, 'sku': p.sku, 'layer': p.layer,
                              'position': task.destination(p.box_id).tolist()} for p in task.plan],
                      recording=self.recording_state(), record_enabled=self.record_enabled,
                      record_option_locked=self.record_option_locked,
                      last_video=previous_video.snapshot() if previous_video and previous_video.ready else None,
                      collection=self.collection_state(), collect_enabled=self.collect_enabled,
                      collect_option_locked=self.collect_option_locked,
                      last_collection=self.last_collection_snapshot(),
                      driver=self.driver, driver_available=self.policy_factory is not None,
                      policy=self.policy_state(), spec=self.spec,
                      paused_delivery=True)
        with self.lock:
            self.images, self.state = images, report

    def close(self):
        if self.thread.is_alive():
            self.commands.put(('shutdown', {}))
            self.thread.join(timeout=60)
            if self.thread.is_alive():
                raise RuntimeError('Demo worker did not finish shutdown')

    def loop(self):
        task, running = None, False
        try:
            prepare()
            from envs.palletizing_v3.task import PalletTaskV3
            while True:
                try:
                    command, options = self.commands.get(timeout=.005 if running else .1)
                except Empty:
                    command, options = None, {}
                try:
                    if command == 'shutdown':
                        break
                    if command in ('run', 'pause', 'step') and options.get('run_id', self.run_id) != self.run_id:
                        continue
                    if command == 'reset':
                        running = False
                        if task:
                            self.finish_recording(task, 'reset', task.frames().get('overview'))
                            self.finish_collection(task, 'reset')
                            task.close_env()
                        if self.run_id in self.collections:
                            self.last_collection_id = self.run_id
                        task = None
                        self.run_id = uuid4().hex
                        self.record_enabled = self.record_option_locked = False
                        self.record_start_error = None
                        self.collect_enabled = self.collect_option_locked = False
                        self.collect_start_error = None
                        self.driver = options.pop('driver', 'expert')
                        self.spec = options.pop('spec', None)
                        self.policy_error = None
                        self.policy_stats = {}
                        self._camera_cache = None
                        with self.lock:
                            previous = self.recordings.get(self.last_video_id)
                            self.state = {'ready': False, 'running': False, 'error': None, 'mode': 'loading',
                                          'instance': self.instance, 'run_id': self.run_id,
                                          'recording': self.recording_state(), 'record_enabled': False,
                                          'record_option_locked': False,
                                          'last_video': previous.snapshot() if previous else None,
                                          'collection': self.collection_state(), 'collect_enabled': False,
                                          'collect_option_locked': False,
                                          'last_collection': self.last_collection_snapshot(),
                                          'driver': self.driver,
                                          'driver_available': self.policy_factory is not None,
                                          'policy': None}
                            self.images = {}
                        task = PalletTaskV3().setup_demo(**options)
                        scoring.install_no_early_stop(task, SCORING_CFG)
                        self.final_scores = None
                        self._run_advances = 0
                        if self.driver == 'model':
                            self.start_policy(task, self.spec or {'variant': task.variant, 'seed': task.seed})
                        self.publish(task, running)
                    elif command == 'run':
                        running = task is not None and not task.done
                        if running and not self.record_option_locked:
                            self.record_option_locked = True
                            self.record_enabled = options.get('record', False)
                            if self.record_enabled:
                                try:
                                    recording = OverviewRecording(RECORDINGS, self.run_id)
                                    with self.lock:
                                        self.recordings[self.run_id] = recording
                                except Exception as exc:
                                    self.record_start_error = f'{type(exc).__name__}: {exc}'
                        if running and not self.collect_option_locked:
                            self.collect_option_locked = True
                            # Model rollouts must never land in the expert delivery layer.
                            self.collect_enabled = options.get('collect', False) and self.driver != 'model'
                            if self.collect_enabled:
                                collector = TrajectoryCollector(task, DELIVERY, self.run_id)
                                with self.lock:
                                    self.collections[self.run_id] = collector
                                if collector.status == 'error':
                                    self.collect_start_error = collector.error
                        if task:
                            self.publish(task, running)
                    elif command == 'pause':
                        running = False
                        if task:
                            self.publish(task, running)
                    elif command == 'step' and task and not task.done:
                        running = False
                        self.advance(task)
                        self.publish(task, running)
                    elif command == 'speed':
                        self.speed = options['speed']
                        if task:
                            self.publish(task, running)
                    if running:
                        start = time.monotonic()
                        budget = scoring.loop_limit(task, SCORING_CFG)
                        for _ in range(6):
                            if task.done:
                                running = False
                                break
                            self.advance(task)
                            self._run_advances = getattr(self, '_run_advances', 0) + 1
                            if self._run_advances >= budget and not task.done:
                                # collision veto can freeze sim ticks; settle at the iteration budget.
                                task._fail('time_limit')
                                running = False
                                break
                        self.publish(task, running)
                        elapsed = time.monotonic() - start
                        if elapsed < .1 / self.speed:
                            time.sleep(.1 / self.speed - elapsed)
                except Exception as exc:
                    running = False
                    if task:
                        self.finish_recording(task, 'error')
                        self.finish_collection(task, 'error')
                    with self.lock:
                        self.state.update(ready=task is not None, running=False, mode='error',
                                          error=f'{type(exc).__name__}: {exc}', recording=self.recording_state(),
                                          collection=self.collection_state())
        except Exception as exc:
            with self.lock:
                self.state.update(ready=False, running=False, mode='error', error=f'{type(exc).__name__}: {exc}')
        finally:
            if task:
                self.finish_recording(task, 'shutdown')
                self.finish_collection(task, 'shutdown')
                task.close_env()
            if self.policy is not None:
                self.policy.close()
            deadline = time.monotonic() + 30
            for collector in list(self.collections.values()):
                while collector.status == 'publishing' and time.monotonic() < deadline:
                    collector.poll()
                    time.sleep(.2)


def create_app(policy_spec=None, manifest_path=None):
    app = Flask(__name__, static_folder=str(STATIC), static_url_path='/static')
    factory = None
    if policy_spec:
        from eval_pallet_v3 import plugin_factory
        factory = plugin_factory(policy_spec)
    manifest = []
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))['episodes']
    worker = Worker(policy_factory=factory, manifest=manifest)
    app.extensions['pallet_worker'] = worker

    @app.get('/')
    def index():
        return send_file(Path(__file__).with_name('index.html'))

    @app.get('/api/visual/<name>')
    def visual(name):
        if name not in VISUAL_NAMES:
            return jsonify(error='Unknown visual'), 404
        return send_from_directory(MESHES, name, mimetype='model/gltf-binary')

    @app.get('/api/state')
    def state():
        with worker.lock:
            return jsonify(worker.state)

    @app.get('/api/frame/<name>')
    def frame(name):
        if name not in ('overview', 'head', 'wrist'):
            return jsonify(error='Unknown camera'), 404
        with worker.lock:
            data = worker.images.get(name)
        if data is None:
            return jsonify(error='Frame not ready'), 503
        return send_file(io.BytesIO(data), mimetype='image/jpeg', max_age=0)

    @app.get('/api/result.json')
    def result():
        with worker.lock:
            value = {key: item for key, item in worker.state.items() if key != 'view3d'}
        stream = io.BytesIO(json.dumps(value, ensure_ascii=False, indent=2).encode())
        return send_file(stream, mimetype='application/json', as_attachment=True, download_name='pallet-v3-preview.json')

    @app.get('/api/result.mp4')
    def video():
        with worker.lock:
            run_id = request.args.get('run_id', worker.run_id)
            if not isinstance(run_id, str) or re.fullmatch('[0-9a-f]{32}', run_id) is None:
                return jsonify(error='Invalid recording run_id'), 400
            recording = worker.recordings.get(run_id)
            if recording is None:
                return jsonify(error='No recording for this episode'), 404
            if not recording.ready:
                return jsonify(error='Video is not finalized', status=recording.status), 409
            path = recording.target
        if (path.is_symlink() or path.parent.is_symlink() or not path.is_file()
                or path.resolve() != (RECORDINGS / run_id / 'overview.mp4').absolute()):
            return jsonify(error='Recording is unavailable'), 404
        return send_file(path, mimetype='video/mp4', as_attachment=True,
                         download_name=f'pallet-v3-{run_id}-overview.mp4')

    @app.get('/api/manifest')
    def manifest():
        return jsonify(episodes=[
            {'index': index, 'variant': spec['variant'], 'seed': spec['seed'],
             'group': spec.get('group'), 'count': spec.get('count'), 'sku': spec.get('sku'),
             'mix': spec.get('mix'), 'stress': spec.get('stress', 1.0),
             'suction_scale': spec.get('suction_scale', 1.0)}
            for index, spec in enumerate(worker.manifest)])

    @app.post('/api/reset')
    def reset():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) - {'variant', 'seed', 'count', 'sku', 'driver', 'manifest_index', 'n_exec'}:
            return jsonify(error='Expected variant, seed, optional count/sku/driver/manifest_index/n_exec'), 400
        if 'n_exec' in data and (type(data['n_exec']) is not int or not 1 <= data['n_exec'] <= 50):
            return jsonify(error='n_exec must be an integer 1–50'), 400
        driver = data.get('driver', 'expert')
        if driver not in ('expert', 'model'):
            return jsonify(error='driver must be expert or model'), 400
        if driver == 'model' and worker.policy_factory is None:
            return jsonify(error='Model driver unavailable: start the panel with --policy'), 400
        index = data.get('manifest_index')
        if index is not None:
            if type(index) is not int or not 0 <= index < len(worker.manifest):
                return jsonify(error='Unknown manifest_index'), 400
            spec = worker.manifest[index]
            # count=None 复刻官方 RNG 流（task.py 先抽 count 再抽 jitter）；spec['count'] 仅作校验/展示。
            options = {'variant': spec['variant'], 'seed': spec['seed'],
                       'stress': spec.get('stress', 1.0), 'suction_scale': spec.get('suction_scale', 1.0)}
            if spec['variant'] in ('T1', 'T3'):
                options['sku'] = spec['sku']
            else:
                options['mix'] = spec['mix']
            options['spec'] = spec
        else:
            variant, seed = data.get('variant'), data.get('seed')
            if variant not in ('T1', 'T2', 'T3', 'T4') or type(seed) is not int or not 0 <= seed < 2**31:
                return jsonify(error='Invalid variant or seed'), 400
            if 'count' in data and (type(data['count']) is not int or not 5 <= data['count'] <= 20):
                return jsonify(error='Count must be 5–20'), 400
            if 'sku' in data and data['sku'] not in ('S', 'M', 'L'):
                return jsonify(error='Unknown SKU'), 400
            options = {key: data[key] for key in ('variant', 'seed', 'count', 'sku') if key in data}
            options['spec'] = dict(options)
        if 'n_exec' in data:
            options['spec'] = {**options['spec'], 'n_exec': data['n_exec']}
        options['driver'] = driver
        worker.commands.put(('reset', options))
        return jsonify(accepted=True), 202

    @app.post('/api/speed')
    def speed():
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) != {'speed'} or data['speed'] not in (.25, .5, 1, 2, 4):
            return jsonify(error='Speed must be 0.25, 0.5, 1, 2 or 4'), 400
        worker.commands.put(('speed', data))
        return jsonify(accepted=True), 202

    @app.post('/api/<operation>')
    def operate(operation):
        if operation not in ('run', 'pause', 'step'):
            return jsonify(error='Unknown operation'), 404
        data = request.get_json(silent=True)
        if data is None:
            data = {}
        allowed = {'run_id', 'record', 'collect'} if operation == 'run' else {'run_id'}
        if not isinstance(data, dict) or set(data) - allowed:
            return jsonify(error='Invalid control options'), 400
        if 'record' in data and type(data['record']) is not bool:
            return jsonify(error='record must be boolean'), 400
        if 'collect' in data and type(data['collect']) is not bool:
            return jsonify(error='collect must be boolean'), 400
        with worker.lock:
            ready = worker.state['ready']
            run_id = worker.state.get('run_id')
            done = worker.state.get('done', False)
            locked = worker.state.get('record_option_locked', False)
            enabled = worker.state.get('record_enabled', False)
            collect_locked = worker.state.get('collect_option_locked', False)
            collect_enabled = worker.state.get('collect_enabled', False)
        if not ready:
            return jsonify(error='Simulator not ready'), 409
        if data.get('run_id', run_id) != run_id:
            return jsonify(error='Episode changed; retry with the current run_id'), 409
        if done and operation != 'pause':
            return jsonify(error='Episode is terminal; rebuild the scene'), 409
        if operation == 'run' and worker.driver == 'model' and data.get('collect'):
            return jsonify(error='轨迹数据采集只适用于专家示范；模型 rollout 不写入 data/palletizing_v3/'), 400
        if locked and 'record' in data and data['record'] != enabled:
            return jsonify(error='Recording option is locked; rebuild to change it'), 409
        if collect_locked and 'collect' in data and data['collect'] != collect_enabled:
            return jsonify(error='Collection option is locked; rebuild to change it'), 409
        data['run_id'] = run_id
        worker.commands.put((operation, data))
        return jsonify(accepted=True), 202

    return app
