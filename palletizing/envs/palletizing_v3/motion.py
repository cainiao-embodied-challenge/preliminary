from itertools import product
from xml.etree import ElementTree as ET
import math

import numpy as np
import mplib
import sapien


def box_corners(pose, size):
    local = np.asarray(list(product((-1, 1), repeat=3))) * np.asarray(size) / 2
    return local @ pose.to_transformation_matrix()[:3, :3].T + pose.p


def interpolate_pose(start, goal, fraction):
    first, second = np.asarray(start.q, dtype=float), np.asarray(goal.q, dtype=float)
    dot = float(first @ second)
    if dot < 0:
        second, dot = -second, -dot
    dot = float(np.clip(dot, -1, 1))
    if dot > .9995:
        quaternion = first + fraction * (second - first)
    else:
        angle = np.arccos(dot)
        quaternion = (np.sin((1 - fraction) * angle) * first + np.sin(fraction * angle) * second) / np.sin(angle)
    quaternion /= np.linalg.norm(quaternion)
    return sapien.Pose(start.p + fraction * (goal.p - start.p), quaternion)


def pose_error(actual, goal):
    first, second = np.asarray(actual.q, dtype=float), np.asarray(goal.q, dtype=float)
    dot = abs(first @ second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.linalg.norm(actual.p - goal.p)), float(2 * np.arccos(np.clip(dot, 0, 1)))
from mplib.sapien_utils import SapienPlanningWorld
from mplib.sapien_utils.conversion import convert_object_name


class CollisionGuard:
    def __init__(self, robot, world, retired):
        self.robot, self.world, self.retired = robot, world, retired
        self.request = mplib.collision_detection.fcl.CollisionRequest(enable_contact=True, num_max_contacts=30)
        self.signature = None
        self.planning = None
        self.held_name = None

    def sync(self):
        entities = self.world.scene.get_all_actors()
        signature = tuple(sorted(convert_object_name(entity) for entity in entities))
        if signature != self.signature:
            self.planning = SapienPlanningWorld(self.world.scene, [self.robot.robot])
            self.art = self.planning.get_planned_articulations()[0]
            acm = self.planning.get_allowed_collision_matrix()
            for pair in ET.parse(self.robot.srdf_path).getroot().findall('disable_collisions'):
                acm.set_entry(pair.get('link1'), pair.get('link2'), True)
            if 'robot_pedestal' in self.world.solids:
                mount = convert_object_name(self.world.solids['robot_pedestal'])
                for link in ('base_link', 'base', 'suction_camera_tower', 'suction_head_support', 'suction_head_camera'):
                    acm.set_entry(link, mount, True)
            self.signature, self.held_name = signature, None
        self.planning.update_from_simulation()
        base = self.robot.links['base_link'].entity.pose
        self.art.set_base_pose(mplib.Pose(base.p, base.q))
        self.aliases = {convert_object_name(box.entity): id_ for id_, box in self.world.boxes.items()}
        self.aliases.update({convert_object_name(entity): name for name, entity in self.world.solids.items()})
        self.link_aliases = {convert_object_name(link.entity): name for name, link in self.robot.links.items()}
        held = self.robot.held
        self.held_name = convert_object_name(held.entity) if held else None
        if held:
            acm = self.planning.get_allowed_collision_matrix()
            acm.set_entry(self.held_name, 'vacuum_tip', True)
            acm.set_entry(self.held_name, convert_object_name(self.robot.tip.entity), True)

    def _surface_contact(self, result, q):
        objects = tuple(self.aliases.get(name, name) for name in (result.object_name1, result.object_name2))
        links = tuple(self.link_aliases.get(name, name) for name in (result.link_name1, result.link_name2))
        contacts = [c for c in result.res.get_contacts()
                    if not (np.linalg.norm(c.normal) < 1e-10 and c.penetration_depth <= 1e-7)]
        # An entirely degenerate manifold cannot establish a safe top contact.
        if not contacts or not all(abs(c.normal[2]) > .94 and c.penetration_depth <= .001 for c in contacts):
            return False
        if 'vacuum_tip' in links:
            id_ = next((id_ for id_ in objects if id_ in self.world.boxes), None)
            if id_ is None:
                return False
            box = self.world.boxes[id_]
            local = box.entity.pose.inv() * self.robot.fk(q)
            return abs(local.p[2] - box.size[2] / 2) < .001
        held = self.robot.held
        if held and held.id in objects:
            other = next(name for name in objects if name != held.id)
            local = self.robot.tcp_pose().inv() * held.entity.pose
            predicted = self.robot.fk(q) * local
            bottom = predicted.p[2] - held.size[2] / 2
            if other in self.world.boxes:
                box = self.world.boxes[other]
                top = box.entity.pose.p[2] + box.size[2] / 2
            elif other in self.world.solid_records:
                center, size = self.world.solid_records[other]
                top = center[2] + size[2] / 2
            else:
                return False
            return abs(bottom - top) <= .001
        return False

    def plan(self, goal: sapien.Pose, vacuum: bool = False, velocity_limit=.6) -> np.ndarray:
        """Return collision-verified, time-parameterized joint targets."""
        from .robot import MotionError
        from mplib.sapien_utils import SapienPlanner
        import toppra as ta
        from toppra import algorithm, constraint

        try:
            self.sync()
            start = self.robot.qpos().copy()
            limits = np.asarray(self.robot.qlimits)
            velocity = np.minimum(self.robot.command_velocity_limits, velocity_limit)
            acceleration = np.full(6, 1.2)
            dt = 1 / 60
            if self.check(start):
                raise MotionError('RRT start is in collision')
            planner = SapienPlanner(self.planning, 'vacuum_tip',
                                    joint_vel_limits=velocity, joint_acc_limits=acceleration)
            if tuple(planner.user_joint_names) != tuple(self.robot.joint_names):
                raise MotionError('Planning joint order differs from command order')

            home = np.array([0., -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.])
            seeds = [np.asarray(self.robot.commands).copy(), start, home]
            for shoulder, elbow, wrist in product((-1, 1), repeat=3):
                branch = home.copy()
                branch[[0, 2, 4]] = np.array([shoulder, elbow, wrist]) * np.pi / 2
                seeds.append(branch)
            # Shoulder-aligned branches: pointing joint 0 at the target azimuth keeps
            # the upper arm from sweeping across the camera tower on buffer approaches.
            azimuth = float(np.arctan2(goal.p[1], goal.p[0]))
            for elbow, wrist in product((-1, 1), repeat=2):
                branch = home.copy()
                branch[0] = azimuth
                branch[[2, 4]] = np.array([elbow, wrist]) * np.pi / 2
                seeds.append(branch)
            candidates = []
            for seed in seeds:
                try:
                    q = np.asarray(self.robot.ik(goal, np.clip(seed, limits[:, 0], limits[:, 1])), dtype=float)
                except MotionError:
                    continue
                if q.shape != (6,) or not np.isfinite(q).all():
                    continue
                # Unwind each joint to the 2pi-equivalent representation nearest the
                # start (fk is 2pi-periodic, so the TCP pose is unchanged). Without
                # this the wrist singularity at q4~pi/2 lets IK return a q5 wound a
                # full turn from start, spinning the payload ~360deg mid-path.
                for j in range(6):
                    shifted = start[j] + (q[j] - start[j] + np.pi) % (2 * np.pi) - np.pi
                    if limits[j, 0] <= shifted <= limits[j, 1]:
                        q[j] = shifted
                if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                    continue
                if any(np.max(np.abs(q - old)) < 1e-3 for old in candidates):
                    continue
                position_error, angle_error = pose_error(self.robot.fk(q), goal)
                if position_error > .001 or angle_error > .01 or self.check(q):
                    continue
                candidates.append(q.copy())
            if not candidates:
                raise MotionError('No collision-free IK branch for RRT goal')
            # Reject branches whose shoulder points into the camera tower sector
            # (azimuth ~-137deg); those sweep the arm across the tower/head column
            # on buffer approaches. Keep the rest sorted by posture continuity so
            # the wrist stays unwound and the payload turns the short way.
            tower_azimuth = float(np.arctan2(-0.12, -0.13))
            safe = [q for q in candidates
                    if abs((q[0] - tower_azimuth + np.pi) % (2 * np.pi) - np.pi) > .45]
            if safe:
                candidates = safe
            candidates.sort(key=lambda q: np.linalg.norm(q - start))
            start_pose = self.robot.fk(start)
            joints = ET.parse(self.robot.urdf_path).getroot().findall('joint')
            moving = {joint.find('child').get('link') for joint in joints if joint.get('type') != 'fixed'}
            while True:
                children = {joint.find('child').get('link') for joint in joints
                            if joint.find('parent').get('link') in moving}
                if children <= moving:
                    break
                moving.update(children)
            moving.update(alias for alias, name in self.link_aliases.items() if name in moving)
            last_failure = 'No exact RRT solution'

            def verify_path(raw_points, endpoint=None):
                end = target if endpoint is None else endpoint
                points = np.asarray(raw_points, dtype=float)
                points = points[np.r_[True, np.any(np.abs(np.diff(points, axis=0)) > 1e-10, axis=1)]]
                if len(points) < 2:
                    points = np.stack((start, end))
                if np.allclose(points[0], points[-1], atol=1e-9):
                    return start[None, :].copy()
                points[0], points[-1] = start, end
                spline = ta.SplineInterpolator(np.linspace(0, 1, len(points)), points)
                trajectory = algorithm.TOPPRA(
                    [constraint.JointVelocityConstraint(velocity),
                     constraint.JointAccelerationConstraint(acceleration)], spline,
                    parametrizer='ParametrizeConstAccel').compute_trajectory()
                if trajectory is None:
                    raise MotionError('path time parameterization failed')
                for stretch in (1., 1.2, 1.5, 2., 3.):
                    ticks = np.arange(int(np.ceil(trajectory.duration * stretch / dt)) + 1) * dt
                    path = np.asarray(trajectory(np.minimum(ticks / stretch, trajectory.duration)))
                    sampled_velocity = np.diff(path, axis=0) / dt
                    sampled_acceleration = np.diff(np.vstack((np.zeros((1, 6)), sampled_velocity,
                                                              np.zeros((1, 6)))), axis=0) / dt
                    if (np.all(np.abs(sampled_velocity) <= velocity + 1e-5)
                            and np.all(np.abs(sampled_acceleration) <= acceleration + 1e-3)):
                        break
                path[0], path[-1] = start, end
                if (path.ndim != 2 or path.shape[1] != 6 or not np.isfinite(path).all()
                        or np.any(path < limits[:, 0]) or np.any(path > limits[:, 1])):
                    raise MotionError('trajectory violates joint limits')
                speeds = np.diff(path, axis=0) / dt
                accelerations = np.diff(np.vstack((np.zeros((1, 6)), speeds,
                                                   np.zeros((1, 6)))), axis=0) / dt
                if (np.any(np.abs(speeds) > velocity + 1e-5)
                        or np.any(np.abs(accelerations) > acceleration + 1e-3)):
                    raise MotionError(
                        'trajectory violates velocity/acceleration limits '
                        f'(vmax={np.max(np.abs(speeds)):.4f}/{np.max(velocity):.4f}, '
                        f'amax={np.max(np.abs(accelerations)):.4f}/{np.max(acceleration):.4f}, '
                        f'rows={len(path)}, points={len(points)}, dur={trajectory.duration})')
                if self.check(path[0]):
                    raise MotionError('start failed final collision check')
                # Motion-quality guard: the suction payload must stay upright and
                # turn the short way. Joint-space RRT/straight paths can otherwise
                # flip the box ~180deg or wind the wrist ~360deg between two IK
                # endpoints that both have the correct orientation.
                def _yaw_tilt(pose):
                    w, x, y, z = (float(v) for v in pose.q)
                    yaw = math.atan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))
                    tilt = math.acos(max(-1., min(1., 1 - 2 * (x * x + y * y))))
                    return yaw, tilt
                start_yaw, _ = _yaw_tilt(start_pose)
                goal_yaw, _ = _yaw_tilt(goal)
                expected = abs((goal_yaw - start_yaw + math.pi) % (2 * math.pi) - math.pi)
                yaws, tilts = [], []
                for row in path:
                    yaw, tilt = _yaw_tilt(self.robot.fk(row))
                    yaws.append(yaw)
                    tilts.append(tilt)
                if max(tilts) > 1.0:
                    raise MotionError(f'payload flips upright (tilt {math.degrees(max(tilts)):.0f}deg)')
                travel = float(np.abs(np.diff(np.unwrap(yaws))).sum())
                if travel > expected + .6:
                    raise MotionError(
                        f'excess wrist yaw travel {math.degrees(travel):.0f}deg '
                        f'vs short-way {math.degrees(expected):.0f}deg')
                for first, second in zip(path[:-1], path[1:]):
                    # Check every returned target and at least its midpoint;
                    # finer than 2 mrad joint motion for larger intervals.
                    samples = max(2, int(np.ceil(np.max(np.abs(second - first)) / .002)))
                    for fraction in np.arange(1, samples + 1) / samples:
                        collisions = self.check(first + fraction * (second - first))
                        if collisions:
                            raise MotionError(f'payload/self/world collision: {collisions}')
                return path.copy()

            def cartesian_points(n=48):
                # Interpolate the TCP pose (position lerp + orientation slerp) and
                # IK each waypoint seeded from the previous one. This keeps the
                # payload upright and turning the short way, instead of letting a
                # straight joint-space path wind the wrist through the q4~pi/2
                # singularity between two distant IK branches.
                pts = [start.copy()]
                prev = start.copy()
                for k in range(1, n + 1):
                    pose = interpolate_pose(start_pose, goal, k / n)
                    try:
                        q = np.asarray(self.robot.ik(pose, np.clip(prev, limits[:, 0], limits[:, 1])), dtype=float)
                    except MotionError:
                        return None
                    if q.shape != (6,) or not np.isfinite(q).all():
                        return None
                    for j in range(6):
                        shifted = prev[j] + (q[j] - prev[j] + np.pi) % (2 * np.pi) - np.pi
                        if limits[j, 0] <= shifted <= limits[j, 1]:
                            q[j] = shifted
                    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                        return None
                    pts.append(q.copy())
                    prev = q
                return np.asarray(pts)

            for target in candidates:
                cart = cartesian_points()
                if cart is not None:
                    try:
                        return verify_path(cart, endpoint=cart[-1])
                    except Exception as error:
                        last_failure = f'cartesian: {error}'
                # Deterministic straight joint-space path next: removes RRT
                # run-to-run nondeterminism whenever the direct path is clear.
                span = int(np.ceil(np.max(np.abs(target - start)) / .002))
                straight = start + np.arange(max(2, span) + 1)[:, None] / max(2, span) * (target - start)
                try:
                    return verify_path(straight)
                except Exception as error:
                    last_failure = f'straight: {error}'
                # Hard moves (e.g. conveyor-to-buffer transfers past the camera
                # tower) need deeper RRT exploration.
                for rrt_range, simplify, budget in ((.1, True, 2.), (.25, False, 3.),
                                                    (.25, False, 8.), (.5, False, 8.),
                                                    (.2, False, 20.)):
                    self.sync()
                    self.planning.set_qpos_all(start)
                    acm = self.planning.get_allowed_collision_matrix()
                    saved = []
                    # RRT ignores the static payload; the full moving payload is verified below.
                    temporary = [(self.held_name, link) for link in sorted(moving)] if self.held_name else []
                    if not self.held_name:
                        for key, box in self.world.boxes.items():
                            if key in self.retired:
                                continue
                            for contact_pose in (start_pose, goal):
                                local = box.entity.pose.inv() * contact_pose
                                if (abs(local.p[2] - box.size[2] / 2) < .001
                                        and np.all(np.abs(local.p[:2]) < box.size[:2] / 2)):
                                    name = convert_object_name(box.entity)
                                    temporary.extend((name, link) for link in ('vacuum_tip', convert_object_name(self.robot.tip.entity)))
                                    break
                    for name, link in temporary:
                        old = acm.get_entry(name, link)
                        allowed = mplib.collision_detection.AllowedCollision
                        if old not in (None, allowed.NEVER, allowed.ALWAYS):
                            raise MotionError('Cannot restore conditional planning contact entry')
                        saved.append((name, link, old))
                    try:
                        for held_name, link, _ in saved:
                            acm.set_entry(held_name, link, True)
                        result = planner.plan_qpos([target], start.copy(), time_step=dt,
                                                   rrt_range=rrt_range, planning_time=budget,
                                                   fix_joint_limits=False, simplify=simplify)
                    except Exception as error:
                        last_failure = str(error)
                        continue
                    finally:
                        for held_name, link, old in saved:
                            if old is None:
                                acm.remove_entry(held_name, link)
                            else:
                                acm.set_entry(held_name, link,
                                              old == mplib.collision_detection.AllowedCollision.ALWAYS)
                        self.sync()
                    if result['status'] != 'Success':
                        last_failure = result['status']
                        continue
                    try:
                        return verify_path(result['position'])
                    except Exception as error:
                        last_failure = str(error)
            raise MotionError(f'No fully verified RRT route: {last_failure}')
        except MotionError:
            raise
        except Exception as error:
            raise MotionError(f'RRT planning failed: {error}') from error
        finally:
            # No physical articulation set_qpos is ever used; restore model state.
            self.sync()

    def check(self, q):
        self.sync()
        self.planning.set_qpos_all(np.asarray(q))
        held = self.robot.held
        if held:
            local = self.robot.tcp_pose().inv() * held.entity.pose
            predicted = self.robot.fk(q) * local
            obj = self.planning.get_object(self.held_name)
            fcl = mplib.collision_detection.fcl
            self.planning.add_object(fcl.FCLObject(self.held_name, mplib.Pose(predicted.p, predicted.q),
                                                 obj.shapes, obj.shape_poses))
        results = [r for r in self.planning.check_collision(self.request)
                   if self.art.get_name() in (r.object_name1, r.object_name2)
                   or (self.held_name and self.held_name in (r.object_name1, r.object_name2))]
        return [{'objects': [self.aliases.get(r.object_name1, r.object_name1),
                             self.aliases.get(r.object_name2, r.object_name2)],
                 'links': [r.link_name1, r.link_name2]}
                for r in results if not self._surface_contact(r, q)]
