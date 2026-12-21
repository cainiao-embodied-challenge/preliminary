import copy
import math

import numpy as np
import sapien
from transforms3d.euler import euler2quat

from .config import load_config
from .metrics import audit_world
from .motion import CollisionGuard, box_corners, interpolate_pose, pose_error
from .packing import make_plan, mixed_counts
from .robot import MotionError, SuctionUR5
from .scene import Workcell, aim


VARIANTS = ('T1', 'T2', 'T3', 'T4')
INSTRUCTIONS = {
    'T1': '从传送带格口逐箱取同规格纸箱，并稳定码放到目标托盘。',
    'T2': 'S箱暂存缓冲A，M箱暂存缓冲B，L箱码到目标托盘；来料结束后先回收M再S，禁止大压小。',
    'T3': '从上往下逐箱拆除规则垛，并将纸箱交给传送带送出。',
    'T4': '从上往下逐箱拆除混合规格垛，保护剩余垛体并由传送带送出。',
}


class PalletTaskV3:
    def __init__(self):
        self.world = self.robot = None
        self.collision_guard = self._expert = None
        self.cameras = {}

    def setup_demo(self, variant='T1', seed=0, render=True, config_path=None, count=None, sku=None,
                   mix=None, stress=1.0, suction_scale=1.0):
        self.close_env()
        if variant not in VARIANTS or type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError('Expected T1–T4 and a non-negative 31-bit seed')
        self.config = load_config(config_path)
        limits = self.config['limits']
        limits['max_ticks'] = limits.get('max_ticks_by_variant', {}).get(variant, limits['max_ticks'])
        self.variant, self.seed, self.render = variant, seed, render
        self.rng = np.random.default_rng(seed)
        self.count = int(self.rng.integers(5, 13)) if count is None else count
        if type(self.count) is not int or not 5 <= self.count <= 20:
            raise ValueError('Carton count must be 5–20')
        if variant in ('T1', 'T3'):
            self.sku = sku or ('S', 'M', 'L')[seed % 3]
            if self.sku not in self.config['cartons']:
                raise ValueError('Unknown carton SKU')
            skus = [self.sku] * self.count
        else:
            self.sku = None
            if mix is None:
                counts = mixed_counts(self.count)
            else:
                if (not isinstance(mix, dict) or set(mix) != {'S', 'M', 'L'}
                        or any(type(v) is not int or v < 0 for v in mix.values())
                        or sum(mix.values()) != self.count):
                    raise ValueError('mix must map S/M/L to nonnegative integers summing to count')
                counts = {k: mix[k] for k in ('S', 'M', 'L')}
            skus = [k for k, n in counts.items() for _ in range(n)]
        if type(stress) not in (int, float) or not math.isfinite(stress) or not 0 <= stress <= 5:
            raise ValueError('stress must be a finite number in 0-5')
        if type(suction_scale) not in (int, float) or not math.isfinite(suction_scale) or not 0 < suction_scale <= 1:
            raise ValueError('suction_scale must be a finite number in (0, 1]')
        self.stress, self.suction_scale = float(stress), float(suction_scale)
        # Seed-driven scene jitter: every seed yields a distinct trajectory.
        self.jitter = {
            'qpos_rad': (self.rng.uniform(-.03, .03, 6) * self.stress).tolist(),
            'pallet_xy_m': (self.rng.uniform(-.003, .003, 2) * self.stress).tolist(),
            'conveyor_speed_scale': float(1 + self.rng.uniform(-.1, .1) * self.stress),
        }
        if variant in ('T1', 'T2'):
            self.jitter['entry_y_m'] = float(self.rng.uniform(-.006, .006) * self.stress)
            self.jitter['entry_yaw_rad'] = float(self.rng.uniform(-.06, .06) * self.stress)
        else:
            self.jitter['stack_yaw_rad'] = float(self.rng.uniform(-.02, .02) * self.stress)
        self.plan = make_plan(skus, self.config, mixed=variant in ('T2', 'T4'))
        self.placements = {p.box_id: p for p in self.plan}
        self.ticks, self.done, self.success = 0, False, False
        self.failure = None
        self.events, self.received, self.delivered, self.retired = [], set(), set(), {}
        self.feed_index, self.incoming_id = 0, None
        self.stage = 'feed' if variant in ('T1', 'T2') else 'depalletize'
        self.phase = 'initializing'
        self.hold_ticks = 0
        self.last_action = None
        self._expert = None
        self._expert_active = False
        self.world = Workcell(self.config, render)
        self.scene = self.world.scene
        self.world.conveyor.speed *= self.jitter['conveyor_speed_scale']
        base = self.config['robot']['base_position_m']
        if base[2] > 0:
            self.world.solid('robot_pedestal', [base[0] - .08, base[1] - .02, base[2] / 2],
                             [.36, .32, base[2]], [.09, .09, .10])
        pallet_offset = np.asarray(self.jitter['pallet_xy_m'], dtype=float)
        target_center = np.asarray(self.config['scene']['pallet_center'], dtype=float).copy()
        target_center[:2] += pallet_offset
        self.target = self.world.add_pallet('target_pallet', target_center)
        self.buffers = {}
        self.buffer_plan = {}
        if variant == 'T2':
            for label, box_sku, key in (('A', 'S', 'buffer_a_center'), ('B', 'M', 'buffer_b_center')):
                # Buffer pallets are static fixtures: always present, even when the
                # mix contains no S (or no M) cartons.
                buffer_center = np.asarray(self.config['scene'][key], dtype=float).copy()
                buffer_center[:2] += pallet_offset
                self.buffers[label] = self.world.add_pallet(f'buffer_{label}', buffer_center)
                ids = [p.box_id for p in self.plan if p.sku == box_sku]
                if not ids:
                    continue
                rows = make_plan([box_sku] * len(ids), self.config)
                centers = np.asarray([row.center for row in rows])
                offset = (centers[:, :2].min(axis=0) + centers[:, :2].max(axis=0)) / 2
                for id_, row in zip(ids, rows):
                    point = np.asarray(row.center).copy()
                    point[:2] -= offset
                    self.buffer_plan[id_] = (self.buffers[label], point, row.yaw)
        initial_qpos = (np.asarray(self.config['robot']['initial_qpos'], dtype=float)
                        + np.asarray(self.jitter['qpos_rad'], dtype=float))
        self.robot = SuctionUR5(self.scene, self.config, render=render, initial_qpos=initial_qpos,
                                suction_scale=self.suction_scale)
        self.feed_order = [p.box_id for p in sorted(self.plan, key=lambda row: row.layer)]
        if variant == 'T2':
            sku_order = [self.placements[id_].sku for id_ in self.feed_order]
            self.rng.shuffle(sku_order)
            queues = {sku: iter([id_ for id_ in self.feed_order if self.placements[id_].sku == sku])
                      for sku in ('S', 'M', 'L')}
            self.feed_order = [next(queues[sku]) for sku in sku_order]
        if variant in ('T1', 'T2'):
            self._spawn_next()
        else:
            # Rigid stack jitter preserves every support/gap relation of the plan.
            stack_yaw = self.jitter['stack_yaw_rad']
            cos_y, sin_y = math.cos(stack_yaw), math.sin(stack_yaw)
            for placement in self.plan:
                center = np.asarray(placement.center, dtype=float)
                point = np.array([cos_y * center[0] - sin_y * center[1],
                                  sin_y * center[0] + cos_y * center[1], center[2]])
                point[:2] += self.target.center[:2]
                point[2] += self.target.top
                self.world.add_box(placement.box_id, placement.sku, point, placement.yaw + stack_yaw)
        for _ in range(240):
            self.robot.step(self.world.boxes)
            self.world.conveyor.step()
            self.scene.step()
        self.initial_positions = {id_: box.entity.pose.p.copy() for id_, box in self.world.boxes.items()}
        self.collision_guard = CollisionGuard(self.robot, self.world, self.retired)
        if render:
            w, h = self.config['camera_width'], self.config['camera_height']
            self.cameras['head'] = self.scene.add_mounted_camera('head', self.robot.links['base_link'].entity,
                                                               self.robot.head_local, w, h, 1.3, .008, 5.)
            self.cameras['wrist'] = self.scene.add_mounted_camera('wrist', self.robot.links['wrist_3_link'].entity,
                                                                self.robot.wrist_local, w, h, 1.05, .01, 5.)
            overview = self.config['scene'].get('overview_camera', {})
            self.cameras['overview'] = self.scene.add_camera('overview', 640, 480,
                                                           overview.get('fovy', 1.0), .01,
                                                           overview.get('far', 5.))
            self.cameras['overview'].entity.set_pose(aim(overview.get('eye', [1.1, -1.1, 1.15]),
                                                        overview.get('target', [.12, -.01, .25])))
        if variant in ('T3', 'T4'):
            audit = self.audit()
            if not audit['passed']:
                self.close_env()
                raise RuntimeError(f'Initial stack failed: {audit["violations"]}')
        self.phase = 'ready'
        self._event('ready', count=self.count)
        return self

    def destination(self, id_):
        point = np.asarray(self.placements[id_].center, dtype=float).copy()
        point[:2] += self.target.center[:2]
        point[2] += self.target.top
        return point

    def target_pose(self, id_):
        placement = self.placements[id_]
        if placement.below:
            parent_id = placement.below[0]
            parent = self.world.boxes[parent_id]
            expected_parent = self.placements[parent_id]
            offset = np.asarray(placement.center) - expected_parent.center
            rotation = euler2quat(0, 0, placement.yaw - expected_parent.yaw)
            return parent.entity.pose * sapien.Pose(offset, rotation)
        return sapien.Pose(self.destination(id_), euler2quat(0, 0, placement.yaw))

    def _spawn_next(self):
        if self.feed_index == len(self.feed_order):
            self.incoming_id = None
            self.world.conveyor.mode = 'stopped'
            self.stage = 'recover_buffers' if self.variant == 'T2' else 'holding'
            self._event('feed_complete')
            return
        id_ = self.feed_order[self.feed_index]
        placement = self.placements[id_]
        size = np.asarray(self.config['cartons'][placement.sku]['size_mm']) * self.config['scale'] / 1000
        point = self.world.conveyor.entry(size)
        point[1] += self.jitter['entry_y_m']
        self.world.add_box(id_, placement.sku, point, self.jitter['entry_yaw_rad'])
        self.incoming_id = id_
        self.world.conveyor.mode, self.world.conveyor.capture_id = 'feed', id_
        self.feed_index += 1
        self._event('carton_entered', box=id_)

    def _event(self, code, **details):
        self.events.append({'tick': self.ticks, 'code': code, **details})

    def _fail(self, code, **details):
        if not self.done:
            self.failure = {'code': code, 'tick': self.ticks, 'phase': self.phase, **details}
            self.done = True
            self.phase = 'failed'
            self._event('failed', failure=copy.deepcopy(self.failure))

    def _on_pallet(self, box, pallet):
        point = box.entity.pose.p
        return (np.all(np.abs(point[:2] - pallet.center[:2]) <= (pallet.size[:2] - box.size[:2]) / 2 + .001)
                and point[2] - box.size[2] / 2 >= pallet.top - .001
                and np.linalg.norm(box.body.linear_velocity) < .02)

    def audit(self, ids=None):
        ids = list(self.world.boxes) if ids is None else list(ids)
        excluded = {self.robot.held.id} if self.robot and self.robot.held else set()
        on_belt = set(self.world.conveyor.supported())
        ids = [id_ for id_ in ids if id_ not in excluded | on_belt | set(self.retired)]
        return audit_world(self.world.samples(ids), [p.record() for p in self.world.pallets.values()],
                           self.config, contacts=self.world.contacts(),
                           forbid_large_on_small=self.variant != 'T4')

    def _advance_environment(self):
        if self.variant in ('T1', 'T2') and self.incoming_id is not None:
            box = self.world.boxes[self.incoming_id]
            expected = (self.buffer_plan[box.id][0] if box.id in self.buffer_plan else self.target)
            if self.robot.held is not box and self._on_pallet(box, expected):
                audit = self.audit([id_ for id_ in self.world.boxes if self._on_pallet(self.world.boxes[id_], expected)])
                if audit['passed']:
                    self.received.add(box.id)
                    self._event('feed_received', box=box.id, pallet=expected.id)
                    self._spawn_next()
        if self.variant in ('T3', 'T4'):
            if any(id_ not in self.delivered and (self.robot.held is None or id_ != self.robot.held.id)
                   for id_ in self.world.conveyor.supported()):
                self.world.conveyor.mode = 'ship'
            for id_ in self.world.conveyor.signed - self.delivered:
                box = self.world.boxes[id_]
                if self.robot.held is box:
                    self._fail('delivery_while_attached', box=id_)
                    continue
                self.delivered.add(id_)
                self.retired[id_] = self.world.samples([id_])[0]
                self._event('outlet_signed', box=id_)
                self.scene.remove_entity(box.entity)
            if self.ticks % 6 == 0:
                for id_, original in self.initial_positions.items():
                    if id_ in self.delivered or (self.robot.held and id_ == self.robot.held.id):
                        continue
                    box = self.world.boxes[id_]
                    if id_ in self.world.conveyor.supported():
                        continue
                    if np.linalg.norm(box.entity.pose.p - original) > self.config['limits']['max_drift_m']:
                        self._fail('source_stack_displacement', box=id_)
                        break
        if self.ticks > self.config['limits']['max_ticks']:
            self._fail('time_limit')
        complete = False
        if self.variant in ('T1', 'T2'):
            complete = len(self.received) == self.count and all(self._on_pallet(box, self.target)
                                                              for box in self.world.boxes.values())
        else:
            complete = len(self.delivered) == self.count
        if complete and self.robot.held is None:
            retreat = self.robot.tcp_pose().p
            clear = not self.world.boxes or all(id_ in self.retired or np.linalg.norm(retreat - box.entity.pose.p) > .08
                                               for id_, box in self.world.boxes.items())
            audit = self.audit()
            stable = all(np.linalg.norm(record['linear_velocity']) < .02 and
                         np.linalg.norm(record['angular_velocity']) < .1 for record in self.world.samples(
                             [id_ for id_ in self.world.boxes if id_ not in self.retired]))
            if clear and audit['passed'] and stable:
                self.hold_ticks += 1
            else:
                self.hold_ticks = 0
            if self.hold_ticks >= int(self.config['limits']['hold_seconds'] * self.config['control_hz']):
                self.success = self.done = True
                self.phase = 'success'
                self._event('stable_success')

    def take_action(self, action):
        if self.done:
            raise RuntimeError('Episode is terminal')
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all() or action[6] not in (0., 1.):
            raise ValueError('Expected six finite joint targets and binary vacuum')
        if np.any(action[:6] < self.robot.qlimits[:, 0]) or np.any(action[:6] > self.robot.qlimits[:, 1]):
            raise ValueError('Joint target outside original UR5 limits')
        self.last_action = action.copy()
        self.robot.set_target(action[:6])
        self.robot.set_vacuum(bool(action[6]))
        collisions = self.collision_guard.check(self.robot.commands)
        if collisions:
            self._fail('motion_collision', collisions=collisions)
            return True
        for _ in range(self.config['physics_hz'] // self.config['control_hz']):
            self.robot.step(self.world.boxes)
            self.world.conveyor.step(self.robot.held)
            self.scene.step()
        self.ticks += 1
        if self.robot.lost and action[6]:
            self._fail('suction_seal_lost', details=copy.deepcopy(self.robot.last_event))
        self._advance_environment()
        return self.done

    def get_obs(self, include_images=True, include_depth=True, include_overview=False):
        state = self.robot.state()
        result = {'tick': self.ticks, 'instruction': INSTRUCTIONS[self.variant], 'variant': self.variant,
                  'qpos': np.asarray(state['qpos'], dtype=np.float32), 'qvel': np.asarray(state['qvel'], dtype=np.float32),
                  'tcp_pose': np.asarray(state['tcp_pose'], dtype=np.float32),
                  'vacuum': np.array([state['vacuum']], dtype=np.float32),
                  'active_cups': np.asarray(state['active_cups'], dtype=np.float32)}
        if include_images:
            if not self.render:
                raise RuntimeError('RGB-D requires render=True')
            self.scene.update_render()
            result['cameras'] = {}
            names = ('head', 'wrist') + (('overview',) if include_overview else ())
            for name in names:
                camera = self.cameras[name]
                camera.take_picture()
                rgb = (np.clip(camera.get_picture('Color')[..., :3], 0., 1.) * 255).astype(np.uint8)
                entry = {'rgb': rgb,
                         'intrinsics': camera.get_intrinsic_matrix().copy(),
                         'world_from_camera_gl': camera.get_model_matrix().copy(),
                         'camera_from_world_cv': np.vstack([camera.get_extrinsic_matrix(),
                                                            [0., 0., 0., 1.]])}
                if include_depth:
                    depth = -camera.get_picture('Position')[..., 2]
                    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
                    entry['depth_m'] = depth
                result['cameras'][name] = entry
        return result

    def frames(self):
        if not self.render:
            return {}
        self.scene.update_render()
        frames = {}
        for name, camera in self.cameras.items():
            camera.take_picture()
            frames[name] = (np.clip(camera.get_picture('Color')[..., :3], 0., 1.) * 255).astype(np.uint8)
        return frames

    def report(self):
        return {'version': '3.0.0', 'variant': self.variant, 'seed': self.seed, 'count': self.count,
                'counts': {sku: sum(p.sku == sku for p in self.plan) for sku in ('S', 'M', 'L')},
                'stress': self.stress, 'suction_scale': self.suction_scale,
                'jitter': copy.deepcopy(self.jitter),
                'success': self.success, 'done': self.done, 'tick': self.ticks, 'stage': self.stage,
                'phase': self.phase, 'failure': self.failure, 'received': sorted(self.received),
                'delivered': sorted(self.delivered), 'audit': self.audit(), 'events': copy.deepcopy(self.events),
                'approved_deviations': ['unavoidable_pallet_margin', 'incomplete_last_layer',
                                        'integer_approximate_mixture', 'T4_mixed_SKUs_per_layer']}

    def check_success(self):
        return self.success

    def _hold(self, seconds, vacuum=None):
        command = self.robot.commands.copy()
        enabled = float(self.robot.state()['vacuum']) if vacuum is None else float(vacuum)
        for _ in range(round(seconds * self.config['control_hz'])):
            yield np.r_[command, enabled]

    def _support_contacts(self, box):
        supports = set()
        for contact in self.scene.get_contacts():
            if box.body not in contact.bodies:
                continue
            other = next(body for body in contact.bodies if body != box.body)
            if other.entity.name in self.robot.links:
                continue
            if any(abs(point.normal[2]) > .94 and point.separation <= .001 for point in contact.points):
                supports.add(other.entity.name)
        return supports

    def _move(self, goal, vacuum, label, speed=.18, box=None, stop_on_support=False, planned=False):
        self.phase = label
        start = box.entity.pose if box is not None else self.robot.tcp_pose()
        distance, angle = pose_error(start, goal)
        rate = self.config['control_hz']
        steps = max(20, math.ceil(1.875 * max(distance / speed, angle / .4) * rate))
        grasp = self.robot.tcp_pose().inv() * box.entity.pose if box is not None else None
        previous = self.robot.commands.copy()
        if planned:
            tcp_goal = goal * grasp.inv() if grasp is not None else goal
            for command in self.collision_guard.plan(tcp_goal, vacuum=vacuum,
                                                      velocity_limit=.15 if stop_on_support or label.endswith(':approach') else .6):
                if stop_on_support and self._support_contacts(box):
                    position_error, rotation_error = pose_error(box.entity.pose, goal)
                    if position_error < .001 and rotation_error < .005:
                        return
                yield np.r_[command, float(vacuum)]
            previous = self.robot.commands.copy()
            steps = 0
        for index in range(1, steps + 1):
            actual = box.entity.pose if box is not None else self.robot.tcp_pose()
            if stop_on_support and self._support_contacts(box):
                position_error, rotation_error = pose_error(actual, goal)
                if position_error < .001 and rotation_error < .005:
                    return
            alpha = index / steps
            alpha = alpha ** 3 * (10 - 15 * alpha + 6 * alpha ** 2)
            target = interpolate_pose(start, goal, alpha)
            tcp_target = target * grasp.inv() if grasp is not None else target
            try:
                solution = self.robot.ik(tcp_target, previous)
            except MotionError as exc:
                raise MotionError(f'{label}, target={tcp_target.p.tolist()}: {exc}') from exc
            substeps = max(1, math.ceil(float(np.max(np.abs(solution - previous) /
                                                     (self.robot.command_velocity_limits / rate)))))
            initial = previous.copy()
            for step in range(1, substeps + 1):
                yield np.r_[initial + (solution - initial) * step / substeps, float(vacuum)]
            previous = solution
        previous_actual = None
        for _ in range(240):
            actual = box.entity.pose if box is not None else self.robot.tcp_pose()
            position_error, rotation_error = pose_error(actual, goal)
            if stop_on_support and self._support_contacts(box) and position_error < .001 and rotation_error < .005:
                return
            if box is not None:
                moving = float(np.linalg.norm(actual.p - previous_actual.p) * rate) if previous_actual is not None else float('inf')
            else:
                moving = float(np.max(np.abs(self.robot.qvel())))
            previous_actual = actual
            position_limit = .00005 if box is not None else .00015
            rotation_limit = .0005 if box is not None else .002
            if position_error < position_limit and rotation_error < rotation_limit:
                if moving < .01:
                    return
                yield np.r_[self.robot.commands, float(vacuum)]
                continue
            fraction = min(.35, .0002 / max(position_error, 1e-9), .001 / max(rotation_error, 1e-9))
            corrected = interpolate_pose(actual, goal, fraction)
            tcp_target = corrected * actual.inv() * self.robot.fk(self.robot.commands)
            previous = self.robot.ik(tcp_target, previous)
            yield np.r_[previous, float(vacuum)]
        actual = box.entity.pose if box is not None else self.robot.tcp_pose()
        position_error, rotation_error = pose_error(actual, goal)
        raise MotionError(f'Pose did not settle in {label}: position={position_error:.6f}m, rotation={rotation_error:.6f}rad')

    def _transfer(self, id_, goal):
        box = self.world.boxes[id_]
        destination = goal.p
        source = box.entity.pose
        top = box_corners(source, box.size)[:, 2].max()
        other_boxes = [other for key, other in self.world.boxes.items() if key not in self.retired and key != id_]
        highest = max([self.world.conveyor.top, self.target.top,
                       *[box_corners(other.entity.pose, other.size)[:, 2].max() for other in other_boxes]])
        clearance = .04
        carton_height = float(np.ptp(box_corners(source, box.size)[:, 2]))
        safe_tcp_z = max(.35, highest + max(carton_height, box.size[2]) + clearance)
        grasp_point = sapien.Pose([source.p[0], source.p[1], top + .0001])
        if np.dot(self.robot.tcp_pose().p[:2], source.p[:2]) < 0:
            yield from self._move(sapien.Pose([.4, 0, safe_tcp_z]), False, f'{id_}:pregrasp_arc', speed=.15, planned=True)
        yield from self._move(sapien.Pose([source.p[0], source.p[1], safe_tcp_z]), False, f'{id_}:pregrasp', planned=True)
        yield from self._move(grasp_point, False, f'{id_}:approach', speed=.03, planned=True)
        self.phase = f'{id_}:seal'
        for _ in range(90):
            if self.robot.held is box:
                break
            yield np.r_[self.robot.commands, 1.]
        if self.robot.held is not box:
            raise MotionError(f'Suction contact did not seal {id_}')
        self._event('suction_attached', box=id_)
        upright = goal
        local_low = box_corners(sapien.Pose([0, 0, 0], upright.q), box.size)[:, 2].min()
        travel_center_z = max(source.p[2], highest + clearance - local_low)
        lift_pose = sapien.Pose([source.p[0], source.p[1], travel_center_z], source.q)
        yield from self._move(lift_pose, True, f'{id_}:lift', speed=.08, box=box)
        actual_bottom = float(box_corners(box.entity.pose, box.size)[:, 2].min())
        if actual_bottom <= highest + clearance / 2:
            raise MotionError(f'Carton {id_} has not cleared the remaining stack')
        self._event('carton_cleared', box=id_, bottom_m=actual_bottom, obstacle_top_m=float(highest))
        hover = sapien.Pose([destination[0], destination[1], travel_center_z], goal.q)
        if np.dot(source.p[:2], destination[:2]) < 0:
            yield from self._move(sapien.Pose([.4, 0, travel_center_z]), True, f'{id_}:transfer_arc', speed=.15, box=box, planned=True)
        yield from self._move(hover, True, f'{id_}:transfer', box=box, planned=True)
        yield from self._hold(.2, vacuum=True)
        # Straight interpolated descent: RRT plans wander laterally by ~1cm,
        # which catches adjacent cartons when the scaled gap is only a few mm.
        yield from self._move(upright, True, f'{id_}:lower', speed=.03, box=box,
                              stop_on_support=True)
        yield from self._hold(.15, vacuum=True)
        self.phase = f'{id_}:release'
        yield from self._hold(.25, vacuum=False)
        self._event('suction_released', box=id_)
        # Suction-held exact touch yields no contact; gravity seats it only after release.
        if not self._support_contacts(box):
            raise MotionError(f'Carton {id_} did not contact its destination support')
        if self.variant in ('T1', 'T2') and pose_error(box.entity.pose, upright)[0] > .0015:
            raise MotionError(f'Carton {id_} moved away from its placement target')
        retreat = self.robot.tcp_pose()
        yield from self._move(sapien.Pose([retreat.p[0], retreat.p[1], safe_tcp_z], retreat.q), False,
                              f'{id_}:retreat', speed=.1, planned=True)
        yield from self._hold(.2)

    def _expert_actions(self):
        if self.variant in ('T1', 'T2'):
            for id_ in self.feed_order:
                self.phase = f'{id_}:waiting_infeed'
                for _ in range(1200):
                    if id_ in self.world.boxes and self.world.conveyor.ready(id_):
                        break
                    yield from self._hold(1 / self.config['control_hz'], vacuum=False)
                else:
                    raise MotionError('Conveyor did not deliver to the pickup port')
                self.world.conveyor.mode = 'stopped'
                if id_ in self.buffer_plan:
                    pallet, point, yaw = self.buffer_plan[id_]
                    destination = np.asarray(point).copy()
                    destination[:2] += pallet.center[:2]
                    destination[2] += pallet.top
                    goal = sapien.Pose(destination, euler2quat(0, 0, yaw))
                else:
                    goal = self.target_pose(id_)
                yield from self._transfer(id_, goal)
            if self.variant == 'T2':
                for sku in ('M', 'S'):
                    for placement in self.plan:
                        if placement.sku == sku:
                            yield from self._transfer(placement.box_id, self.target_pose(placement.box_id))
        else:
            remaining = set(self.placements)
            while remaining:
                candidates = [id_ for id_ in remaining if not any(id_ in self.placements[other].below for other in remaining)]
                id_ = max(candidates, key=lambda key: (round(float(self.world.boxes[key].entity.pose.p[2]), 4), key))
                box = self.world.boxes[id_]
                yield from self._transfer(id_, sapien.Pose(self.world.conveyor.pickup(box.size)))
                self.world.conveyor.mode = 'ship'
                self.phase = f'{id_}:outlet'
                for _ in range(1200):
                    if id_ in self.delivered:
                        break
                    yield from self._hold(1 / self.config['control_hz'], vacuum=False)
                else:
                    raise MotionError('No physical outlet handoff')
                remaining.remove(id_)
        self.phase = 'stable_hold'
        yield from self._hold(2., vacuum=False)

    def expert_step(self):
        if self.done:
            return False
        self._expert_active = True
        if self._expert is None:
            self._expert = self._expert_actions()
        try:
            action = next(self._expert)
            self.take_action(action)
        except StopIteration:
            if not self.success:
                self._fail('terminal_validation_failed')
        except (MotionError, ValueError) as exc:
            self._fail('expert_motion_failed', message=str(exc))
        finally:
            self._expert_active = False
        return not self.done

    def play_once(self):
        while not self.done:
            self.expert_step()
        return self.report()

    def close_env(self):
        if self.robot:
            self.robot.close()
        self.robot = self.world = None
        self.collision_guard = self._expert = None
        self.cameras = {}
        self.scene = None
