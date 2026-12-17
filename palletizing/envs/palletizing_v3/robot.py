"""Fixed UR5 with a finite-force suction array."""

import math
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat


ASSET = (Path(__file__).resolve().parents[2]
         / "assets/embodiments/ur5-wsg/ur5_wsg_gripper.urdf")
JOINT_NAMES = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
CUP_RADIUS = 0.004
CUP_CENTERS = np.array([(x, y, 0.0) for y in (-0.013, 0.0, 0.013)
                        for x in np.linspace(-0.017, 0.017, 4)], dtype=float)
LIP_HEIGHT = 0.001
# Industrial two-tone livery: white arm tubes, black joints/base/wrist, like the reference product shot.
LINK_PALETTE = {
    "base_link": (0.05, 0.05, 0.06),
    "shoulder_link": (0.05, 0.05, 0.06),
    "upper_arm_link": (0.92, 0.92, 0.93),
    "forearm_link": (0.92, 0.92, 0.93),
    "wrist_1_link": (0.05, 0.05, 0.06),
    "wrist_2_link": (0.05, 0.05, 0.06),
    "wrist_3_link": (0.05, 0.05, 0.06),
}
MIN_CUPS = 4
FORCE_PER_CUP = 2.0
TORQUE_LIMIT = 1.0
LINEAR_STIFFNESS = 12000.0
LINEAR_DAMPING = 75.0
ANGULAR_STIFFNESS = 400.0
ANGULAR_DAMPING = 12.0


class MotionError(RuntimeError):
    """Motion rejection, with a machine-readable code (including boundary)."""

    def __init__(self, message, code="motion"):
        self.code = code
        super().__init__(f"{code}: {message}")


def _numbers(values):
    return " ".join(str(float(v)) for v in values)


def _vector(value, length, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {length} finite numbers")
    return result.copy()


def _aim(eye, target):
    eye = _vector(eye, 3, "camera position")
    forward = _vector(target, 3, "camera look-at") - eye
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("camera position and look-at must differ")
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, forward)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    # SAPIEN camera convention: +x forward, +y left, +z up.
    return sapien.Pose(eye, mat2quat(np.column_stack(
        (forward, left, np.cross(forward, left)))))


def _link(xml, name, mass, com=(0, 0, 0), inertia=(0.0001, 0.0001, 0.0001)):
    link = ET.SubElement(xml, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=_numbers(com), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(inertial, "inertia", ixx=str(inertia[0]),
                  iyy=str(inertia[1]), izz=str(inertia[2]),
                  ixy="0", ixz="0", iyz="0")
    return link


def _shape(link, name, kind, dimensions, position, color, collision=True,
           rpy=(0, 0, 0)):
    for tag in (("visual", "collision") if collision else ("visual",)):
        element = ET.SubElement(link, tag, name=name)
        ET.SubElement(element, "origin", xyz=_numbers(position), rpy=_numbers(rpy))
        geometry = ET.SubElement(element, "geometry")
        if kind == "box":
            ET.SubElement(geometry, "box", size=_numbers(dimensions))
        elif kind == "cylinder":
            ET.SubElement(geometry, "cylinder", radius=str(dimensions[0]),
                          length=str(dimensions[1]))
        else:
            raise ValueError(f"Unsupported geometry {kind}")
        if tag == "visual":
            material = ET.SubElement(element, "material", name=name + "_material")
            ET.SubElement(material, "color", rgba=_numbers((*color, 1.0)))


def _fixed(xml, name, parent, child, position=(0, 0, 0), rpy=(0, 0, 0)):
    joint = ET.SubElement(xml, "joint", name=name, type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "origin", xyz=_numbers(position), rpy=_numbers(rpy))


def _camera(xml, name, parent, pose):
    link = _link(xml, name, 0.045)
    _shape(link, name + "_housing", "box", (0.028, 0.026, 0.022),
           (-0.016, 0, 0), (0.10, 0.13, 0.16))
    joint = ET.SubElement(xml, "joint", name=name + "_mount", type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=name)
    ET.SubElement(joint, "origin", xyz=_numbers(pose.p), rpy=_numbers(pose.rpy))


def _derived_urdf(settings, head_local, wrist_local):
    xml = ET.parse(ASSET).getroot()
    removed = {"wsg_50_base_link", "camera_base", "camera"}
    while True:
        children = {joint.find("child").get("link") for joint in xml.findall("joint")
                    if joint.find("parent").get("link") in removed}
        if children <= removed:
            break
        removed.update(children)
    # Remove only the redundant root, not its base_link descendants.
    removed.add("world")
    for element in list(xml):
        if element.tag == "link" and element.get("name") in removed:
            xml.remove(element)
        elif element.tag == "joint" and any(
                element.find(tag).get("link") in removed for tag in ("parent", "child")):
            xml.remove(element)
        elif element.tag not in ("link", "joint", "material"):
            xml.remove(element)
    xml.set("name", "ur5_suction_v3")
    # The stock UR5 export narrows the continuous pan/wrist axes (wrist_1 to
    # +-100deg, wrist_2/wrist_3/shoulder_pan to +-180deg). A real UR5 winds these
    # freely; the artificial caps force the IK to wrap a joint by ~270deg to keep
    # the payload upright during a shoulder pan, spinning the box ~360deg. Restore
    # the true continuous range so the planner can hold orientation naturally.
    for joint in xml.findall("joint"):
        if joint.get("name") in ("shoulder_pan_joint", "wrist_1_joint",
                                 "wrist_2_joint", "wrist_3_joint"):
            limit = joint.find("limit")
            if limit is not None:
                limit.set("lower", str(-2 * math.pi))
                limit.set("upper", str(2 * math.pi))
    for mesh in xml.iter("mesh"):
        filename = (ASSET.parent / mesh.get("filename")).resolve()
        if not filename.is_file():
            raise FileNotFoundError(filename)
        mesh.set("filename", str(filename))

    tip = _link(xml, "vacuum_tip", 0.14, (0, 0, 0.035))
    # One genuine rubber lip collision per cup, followed by separate stems.
    # The contact array's total footprint is exactly .042 x .034 m.
    for index, (x, y, _) in enumerate(CUP_CENTERS):
        _shape(tip, f"cup_{index:02d}_lip", "cylinder", (CUP_RADIUS, LIP_HEIGHT),
               (x, y, LIP_HEIGHT / 2), (0.09, 0.60, 0.28))
    for index, (x, y, _) in enumerate(CUP_CENTERS):
        _shape(tip, f"cup_{index:02d}_stem", "cylinder", (0.0025, 0.013),
               (x, y, 0.0075), (0.10, 0.12, 0.13))
    _shape(tip, "array_plate", "box", (0.042, 0.034, 0.006),
           (0, 0, 0.017), (0.13, 0.15, 0.17))
    _shape(tip, "tool_spindle", "cylinder", (0.006, 0.100),
           (0, 0, 0.070), (0.10, 0.10, 0.11))
    # tool0 itself is unchanged. Downward tool0 +z becomes upward TCP +z.
    _fixed(xml, "vacuum_mount", "tool0", "vacuum_tip", (0, 0, 0.12),
           (math.pi, 0, 0))
    _camera(xml, "suction_wrist_camera", "wrist_3_link", wrist_local)

    x, y = _vector(settings["tower_position_m"], 2, "tower_position_m")
    height = float(settings["tower_height_m"])
    if not math.isfinite(height) or height <= 0 or head_local.p[2] <= height:
        raise ValueError("head_position_m.z must be above the positive tower height")
    tower = _link(xml, "suction_camera_tower", 0.8, (0, 0, height / 2),
                  (0.8 * (height ** 2 + 0.046 ** 2) / 12,
                   0.8 * (height ** 2 + 0.045 ** 2) / 12, 0.00028))
    _shape(tower, "camera_tower", "box", (0.045, 0.046, height),
           (0, 0, height / 2), (0.08, 0.08, 0.09))
    _fixed(xml, "camera_tower_mount", "base_link", "suction_camera_tower", (x, y, 0))
    support = _link(xml, "suction_head_support", 0.15)
    head = np.asarray(head_local.p)
    extra = float(head[2] - height)
    _shape(support, "head_post", "box", (0.016, 0.016, extra),
           (x, y, height + extra / 2), (0.08, 0.08, 0.09))
    delta = head[:2] - (x, y)
    _shape(support, "head_beam", "box", (float(np.linalg.norm(delta)) + 0.025, 0.016, 0.012),
           ((x + head[0]) / 2, (y + head[1]) / 2, head[2]),
           (0.08, 0.08, 0.09), rpy=(0, 0, math.atan2(delta[1], delta[0])))
    _fixed(xml, "head_support_mount", "base_link", "suction_head_support")
    _camera(xml, "suction_head_camera", "base_link", head_local)
    return xml


def _srdf(xml):
    """Disable only adjacent or rigidly connected links, not all self collisions."""
    result = ET.Element("robot", name=xml.get("name"))
    group = ET.SubElement(result, "group", name="arm")
    for name in JOINT_NAMES:
        ET.SubElement(group, "joint", name=name)
    parents = {link.get("name"): link.get("name") for link in xml.findall("link")}

    def root(name):
        while parents[name] != name:
            name = parents[name]
        return name

    adjacent = set()
    for joint in xml.findall("joint"):
        a, b = (joint.find(tag).get("link") for tag in ("parent", "child"))
        adjacent.add(tuple(sorted((a, b))))
        if joint.get("type") == "fixed":
            parents[root(b)] = root(a)
    names = list(parents)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = tuple(sorted((a, b)))
            rigid = root(a) == root(b)
            if rigid or pair in adjacent:
                ET.SubElement(result, "disable_collisions", link1=a, link2=b,
                              reason="Fixed" if rigid else "Adjacent")
    return result


def _rotation_vector(matrix):
    q = np.asarray(mat2quat(matrix), dtype=float)
    if q[0] < 0:
        q = -q
    sine = np.linalg.norm(q[1:])
    if sine < 1e-10:
        return np.zeros(3)
    return q[1:] * (2 * math.atan2(sine, q[0]) / sine)


class SuctionUR5:
    def __init__(self, scene, config, render=True, initial_qpos=None, suction_scale=1.0):
        self.scene, self.config = scene, config
        if not math.isfinite(suction_scale) or not 0 < suction_scale <= 1:
            raise ValueError("suction_scale must be in (0, 1]")
        self.force_per_cup = FORCE_PER_CUP * float(suction_scale)
        settings = config["robot"]
        self.head_local = _aim(settings["head_position_m"], settings["head_look_at_m"])
        joints = {joint.get('name'): joint for joint in ET.parse(ASSET).getroot().findall('joint')}
        self.wrist_local = sapien.Pose()
        for name in ('hand_to_camera_mount', 'camera_joint'):
            origin = joints[name].find('origin')
            xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()]
            rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()]
            self.wrist_local = self.wrist_local * sapien.Pose(xyz, euler2quat(*rpy))
        base_position = _vector(settings["base_position_m"], 3, "base_position_m")
        yaw = float(settings["base_yaw_rad"])
        if not math.isfinite(yaw):
            raise ValueError("base_yaw_rad must be finite")
        self.base_pose = sapien.Pose(base_position, euler2quat(0, 0, yaw))
        initial = _vector(settings["initial_qpos"] if initial_qpos is None else initial_qpos,
                          6, "initial_qpos")
        xml = _derived_urdf(settings, self.head_local, self.wrist_local)
        self.visual_manifest = []
        for link in xml.findall('link'):
            for index, visual in enumerate(link.findall('visual')):
                origin = visual.find('origin')
                xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()] if origin is not None else [0., 0., 0.]
                rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()] if origin is not None else [0., 0., 0.]
                entry = {'link': link.get('name'), 'name': visual.get('name', f'{link.get("name")}_{index}'),
                         'position': xyz, 'quaternion': euler2quat(*rpy).tolist()}
                geometry = visual.find('geometry')
                mesh, box, cylinder = geometry.find('mesh'), geometry.find('box'), geometry.find('cylinder')
                if mesh is not None:
                    entry.update(type='mesh', url='./api/visual/' + Path(mesh.get('filename')).name)
                elif box is not None:
                    entry.update(type='box', size=[float(v) for v in box.get('size').split()])
                elif cylinder is not None:
                    entry.update(type='cylinder', radius=float(cylinder.get('radius')), length=float(cylinder.get('length')))
                else:
                    raise ValueError('Unsupported original UR5 visual geometry')
                color = visual.find('material/color')
                if color is not None:
                    entry['color'] = [float(v) for v in color.get('rgba').split()[:3]]
                if link.get('name') in LINK_PALETTE:
                    entry['color'] = list(LINK_PALETTE[link.get('name')])
                self.visual_manifest.append(entry)
        limits = {joint.get("name"): joint.find("limit").attrib
                  for joint in xml.findall("joint") if joint.get("name") in JOINT_NAMES}
        self.qlimits = np.array([[float(limits[n]["lower"]), float(limits[n]["upper"])]
                                for n in JOINT_NAMES])
        self.effort = np.array([float(limits[n]["effort"]) for n in JOINT_NAMES])
        self.velocity_limits = np.array([float(limits[n]["velocity"]) for n in JOINT_NAMES])
        self._validate_q(initial)
        # Conservative commanded slew, additionally bounded by original limits.
        self.command_velocity_limits = np.minimum(self.velocity_limits, 0.8)
        self.control_dt = 1 / 60
        self._dt = float(scene.get_timestep())
        if not math.isfinite(self._dt) or self._dt <= 0:
            raise ValueError("scene timestep must be positive")
        self._closed = False
        self.vacuum, self.held, self.lost = False, None, False
        self.active_cups = np.zeros(12, dtype=np.int8)
        self.events = deque(maxlen=64)
        self.last_event = None
        self._drive = self._tip_anchor = self._box_anchor = None
        self._lost_body = None
        self._overload_time = 0.0
        self._acceleration = np.zeros(3)
        self._previous_velocity = None
        self._tmp = TemporaryDirectory(prefix="robotwin-suction-ur5-v3-")
        try:
            self.urdf_path = str(Path(self._tmp.name) / "ur5_suction.urdf")
            self.srdf_path = str(Path(self._tmp.name) / "ur5_suction.srdf")
            ET.ElementTree(_srdf(xml)).write(self.srdf_path, encoding="utf-8", xml_declaration=True)
            if not render:
                for link in xml.findall("link"):
                    for visual in link.findall("visual"):
                        link.remove(visual)
            ET.ElementTree(xml).write(self.urdf_path, encoding="utf-8", xml_declaration=True)
            loader = scene.create_urdf_loader()
            loader.fix_root_link = True
            builder = loader.load_file_as_articulation_builder(self.urdf_path)
            if builder is None:
                raise RuntimeError("Could not build the derived suction URDF")
            builder.set_initial_pose(self.base_pose)
            self.articulation = self.robot = builder.build(fix_root_link=True)
            self.robot.name = "ur5_suction_v3"
            self.links = {link.name: link for link in self.robot.links}
            if render:
                for name, color in LINK_PALETTE.items():
                    body = self.links[name].entity.find_component_by_type(sapien.render.RenderBodyComponent)
                    for shape in body.render_shapes:
                        for material in [part.material for part in shape.parts] or [shape.material]:
                            material.set_base_color([*color, 1.])
                            material.set_roughness(.4)
                            material.set_metallic(.2)
            self.tip = self.links["vacuum_tip"]
            self.joints = tuple(self.robot.active_joints)
            self.joint_names = tuple(joint.name for joint in self.joints)
            if self.joint_names != JOINT_NAMES:
                raise RuntimeError(f"Expected original six UR5 axes, got {self.joint_names}")
            if not np.allclose(self.robot.get_qlimits(), self.qlimits, atol=1e-6, rtol=0):
                raise RuntimeError("Loaded articulation changed the original joint limits")
            # The only set_qpos call: initialization, never execution, FK or IK.
            self.robot.set_qpos(initial)
            self._initial_qpos = initial.copy()
            self.commands = initial.copy()
            self.robot.set_solver_position_iterations(32)
            self.robot.set_solver_velocity_iterations(10)
            for joint, target, effort, stiffness, damping in zip(
                    self.joints, initial, self.effort,
                    (11000, 18000, 14000, 5400, 4300, 2900),
                    (160, 225, 190, 73, 69, 49)):
                joint.set_drive_property(stiffness, damping, 0.4 * effort)
                joint.set_drive_target(float(target))
                joint.set_drive_velocity_target(0.0)
            for link in self.links.values():
                for shape in link.collision_shapes:
                    shape.set_contact_offset(0.0005)
                    shape.set_rest_offset(0.0)
            # Match local origins, not an assumed collision-shape load order.
            self._cup_shapes = []
            for center in CUP_CENTERS:
                lip_center = center + (0, 0, LIP_HEIGHT / 2)
                matches = [shape for shape in self.tip.collision_shapes
                           if np.linalg.norm(np.asarray(shape.local_pose.p) - lip_center) < 1e-6]
                if len(matches) != 1:
                    raise RuntimeError("Unable to uniquely identify each physical cup lip")
                self._cup_shapes.append(matches[0])
            self._cup_shapes = tuple(self._cup_shapes)
            self.model = self.robot.create_pinocchio_model()
            self.tip_index = next(i for i, link in enumerate(self.robot.links) if link == self.tip)
        except BaseException:
            self._tmp.cleanup()
            raise

    def _validate_q(self, q):
        try:
            q = _vector(q, 6, "joint configuration")
        except (TypeError, ValueError) as error:
            raise MotionError(str(error), "boundary") from error
        if np.any(q < self.qlimits[:, 0]) or np.any(q > self.qlimits[:, 1]):
            raise MotionError("joint configuration exceeds original UR5 limits", "boundary")
        return q

    def qpos(self):
        return np.asarray(self.robot.qpos, dtype=float).copy()

    def qvel(self):
        return np.asarray(self.robot.qvel, dtype=float).copy()

    def tcp_pose(self):
        return self.tip.entity.pose

    def state(self):
        pose = self.tcp_pose()
        return {"qpos": self.qpos(), "qvel": self.qvel(),
                "tcp_pose": np.r_[pose.p, pose.q], "vacuum": int(self.vacuum),
                "active_cups": self.active_cups.copy()}

    def head_pose(self):
        return self.links["base_link"].entity.pose * self.head_local

    def wrist_pose(self):
        return self.links['wrist_3_link'].entity.pose * self.wrist_local

    def fk(self, q):
        q = self._validate_q(q)
        self.model.compute_forward_kinematics(q)
        return self.links["base_link"].entity.pose * self.model.get_link_pose(self.tip_index)

    def _bounded_equivalent(self, q, reference):
        result = np.asarray(q, dtype=float).copy()
        if result.shape != (6,) or not np.isfinite(result).all():
            return None
        for i, value in enumerate(result):
            lo, hi = self.qlimits[i]
            k0 = math.ceil((lo - value) / (2 * math.pi))
            k1 = math.floor((hi - value) / (2 * math.pi))
            if k0 > k1:
                return None
            candidates = [value + 2 * math.pi * k for k in range(k0, k1 + 1)]
            result[i] = min(candidates, key=lambda v: abs(v - reference[i]))
        return result

    def ik(self, pose, start=None):
        """Return the closest bounded reseeded solution without touching real qpos."""
        reference = self._validate_q(self.qpos() if start is None else start)
        try:
            p = _vector(pose.p, 3, "IK position")
            q = _vector(pose.q, 4, "IK quaternion")
            if np.linalg.norm(q) < 1e-8:
                raise ValueError("IK quaternion must be nonzero")
            goal = sapien.Pose(p, q / np.linalg.norm(q))
        except (AttributeError, TypeError, ValueError) as error:
            raise MotionError(str(error), "ik") from error
        local_goal = self.links["base_link"].entity.pose.inv() * goal
        lo, hi = self.qlimits.T
        seeds = [reference, self._initial_qpos, (lo + hi) / 2]
        for i in (0, 2, 4):
            for offset in (-math.pi / 2, math.pi / 2):
                seed = reference.copy()
                seed[i] = np.clip(seed[i] + offset, lo[i], hi[i])
                seeds.append(seed)
        seeds.extend(np.random.default_rng(0).uniform(lo, hi, size=(16, 6)))
        best, best_distance = None, float("inf")
        failure = None
        for seed in seeds:
            try:
                solution, success, _ = self.model.compute_inverse_kinematics(
                    self.tip_index, local_goal, initial_qpos=seed,
                    eps=1e-5, max_iterations=400)
                if not success:
                    continue
                solution = self._bounded_equivalent(solution, reference)
                if solution is None:
                    continue
                actual = self.fk(solution)
                position_error = np.linalg.norm(np.asarray(actual.p) - goal.p)
                rotation_error = np.linalg.norm(_rotation_vector(
                    actual.to_transformation_matrix()[:3, :3].T
                    @ goal.to_transformation_matrix()[:3, :3]))
                if position_error > 0.0005 or rotation_error > 0.003:
                    continue
                distance = float(np.linalg.norm(solution - reference))
                if distance < .15:
                    return solution.copy()
                if distance < best_distance:
                    best, best_distance = solution.copy(), distance
            except (RuntimeError, ValueError) as error:
                failure = error
        if best is None:
            message = "no bounded UR5 solution satisfies the TCP pose"
            if failure is not None:
                message += f" ({failure})"
            raise MotionError(message, "ik")
        return best

    def set_target(self, q):
        if self._closed:
            raise MotionError("robot is closed", "closed")
        requested = self._validate_q(q)
        delta = self.command_velocity_limits * self.control_dt
        change = np.clip(requested - self.commands, -delta, delta)
        self.commands = self.commands + change
        for joint, target, velocity in zip(self.joints, self.commands, change / self.control_dt):
            joint.set_drive_target(float(target))
            joint.set_drive_velocity_target(float(velocity))
        return self.commands.copy()

    def _event(self, event, box=None, **details):
        self.last_event = {"event": event, "box_id": None if box is None else box.id, **details}
        self.events.append(self.last_event.copy())

    def _release(self, reason, lost=False, **details):
        box = self.held
        if self._drive is not None:
            # SAPIEN create_drive attaches the finite PhysxDriveComponent to body1.
            box.entity.remove_component(self._drive)
        self.held = self._drive = self._tip_anchor = self._box_anchor = None
        self.active_cups.fill(0)
        self._previous_velocity = None
        self._acceleration.fill(0)
        self._overload_time = 0.0
        if box is not None:
            if lost:
                self.lost = True
                self._lost_body = box.body
            self._event("lost" if lost else "released", box, reason=reason, **details)

    def set_vacuum(self, enabled):
        enabled = bool(enabled)
        if enabled and self._closed:
            raise MotionError("robot is closed", "closed")
        if not enabled:
            self.vacuum = False
            self._release("vacuum_off")
            self._lost_body = None
        else:
            if not self.vacuum:
                self.lost = False
            self.vacuum = True
        # Activation never selects a box or creates a constraint here.

    def _geometric_mask(self, box, tip_pose, require_upright=True):
        size = _vector(box.size, 3, "box.size")
        if np.any(size <= 0):
            raise ValueError("box.size must be positive, in metres")
        box_pose = box.entity.pose
        rotation = box_pose.to_transformation_matrix()[:3, :3]
        normal = rotation[:, 2]
        tip_rotation = tip_pose.to_transformation_matrix()[:3, :3]
        if (require_upright and normal[2] <= 0.94) or np.dot(normal, tip_rotation[:, 2]) <= 0.94:
            return np.zeros(12, dtype=bool)
        cup_world = CUP_CENTERS @ tip_rotation.T + tip_pose.p
        local = (cup_world - box_pose.p) @ rotation
        return ((np.abs(local[:, 0]) + CUP_RADIUS <= size[0] / 2)
                & (np.abs(local[:, 1]) + CUP_RADIUS <= size[1] / 2)
                & (np.abs(local[:, 2] - size[2] / 2) <= 0.002))

    def _contact_seal(self, boxes):
        """Return a unique box and the cups with actual qualifying manifolds."""
        tip_pose = self.tcp_pose()
        candidates = list(boxes.values())
        masks = [np.zeros(12, dtype=bool) for _ in candidates]
        geometric = [self._geometric_mask(box, tip_pose) for box in candidates]
        touching = set()
        obstructed = False
        for contact in self.scene.get_contacts():
            a, b = contact.bodies
            if a != self.tip and b != self.tip:
                continue
            tip_side = 0 if a == self.tip else 1
            other = (b, a)[tip_side]
            points = [point for point in contact.points
                      if math.isfinite(float(point.separation))
                      and float(point.separation) <= 0.001]
            if not points:
                continue
            cup = next((i for i, shape in enumerate(self._cup_shapes)
                        if contact.shapes[tip_side] == shape), None)
            index = next((i for i, box in enumerate(candidates) if other == box.body), None)
            if cup is None:
                # A speculative stem manifold at a positive gap is not an
                # obstruction. Actual support contact/penetration is forbidden.
                obstructed |= any(float(point.separation) <= 0 for point in points)
                continue
            if index is None:
                obstructed = True
                continue
            if any(float(point.separation) < -0.002 for point in points):
                obstructed = True
            touching.add(index)
            if not geometric[index][cup]:
                continue
            box = candidates[index]
            inverse = box.entity.pose.inv()
            normal = box.entity.pose.to_transformation_matrix()[:3, 2]
            for point in points:
                contact_normal = np.asarray(point.normal, dtype=float)
                magnitude = np.linalg.norm(contact_normal)
                if magnitude < 1e-8 or not np.isfinite(magnitude):
                    continue
                # PhysX normal sign depends on body ordering; require parallelism.
                if abs(float(np.dot(contact_normal / magnitude, normal))) <= 0.94:
                    continue
                local = (inverse * sapien.Pose(point.position)).p
                if abs(float(local[2]) - float(box.size[2]) / 2) <= 0.002:
                    masks[index][cup] = True
        if obstructed or len(touching) != 1:
            return None, np.zeros(12, dtype=np.int8)
        index = next(iter(touching))
        if np.count_nonzero(masks[index]) < MIN_CUPS:
            return None, np.zeros(12, dtype=np.int8)
        return candidates[index], masks[index].astype(np.int8)

    def _force_limits(self, count):
        # The norm of the three simultaneous axis caps is at most 2 N/cup.
        # Most capacity is normal to the contact plane: four cups can hold .6 kg.
        force = self.force_per_cup * count
        return force * np.array([1 / 3, 1 / 3, math.sqrt(7) / 3])

    def _configure_drive(self, count):
        self._axis_limits = self._force_limits(count)
        for axis, limit in zip("xyz", self._axis_limits):
            getattr(self._drive, f"set_drive_property_{axis}")(
                LINEAR_STIFFNESS, LINEAR_DAMPING, float(limit))
        self._drive.set_drive_property_slerp(ANGULAR_STIFFNESS, ANGULAR_DAMPING, TORQUE_LIMIT)
        # Deliberately no lock_motion: every degree of freedom has finite compliance.

    def _attach(self, box, mask):
        if box.body == self._lost_body:
            return  # A lost box cannot chatter/reseal until vacuum is toggled off.
        mass = float(box.body.mass)
        if not math.isfinite(mass) or mass <= 0:
            self._event("seal_rejected", box, reason="invalid_dynamic_mass")
            return
        tip_pose = self.tcp_pose()
        anchor = sapien.Pose(CUP_CENTERS[mask.astype(bool)].mean(axis=0))
        world_anchor = tip_pose * anchor
        local = box.entity.pose.inv() * world_anchor
        rotation = world_anchor.to_transformation_matrix()[:3, :3]
        demand = np.array([0, 0, mass * 9.81])
        torque = np.linalg.norm(np.cross(world_anchor.p - box.entity.pose.p, demand))
        limits = self._force_limits(int(mask.sum()))
        if np.any(1.1 * np.abs(rotation.T @ demand) > limits) or 1.1 * torque > TORQUE_LIMIT:
            self._event("seal_rejected", box, reason="suction_budget",
                        required_force_n=float(np.linalg.norm(demand)),
                        available_force_n=self.force_per_cup * int(mask.sum()))
            return
        drive = self.scene.create_drive(self.tip, anchor, box.body, local)
        self.held, self._drive = box, drive
        self._tip_anchor, self._box_anchor = anchor, local
        try:
            self._configure_drive(int(mask.sum()))
        except BaseException:
            self._release("drive_configuration_failed")
            raise
        self.active_cups[:] = mask
        self.lost = False
        self._previous_velocity = np.asarray(box.body.linear_velocity, dtype=float).copy()
        self._event("sealed", box, active_cups=int(mask.sum()))

    def grasp_transform(self):
        if self.held is None:
            raise MotionError('No carton is attached')
        return self._tip_anchor * self._box_anchor.inv()

    def _monitor_hold(self, boxes):
        box = self.held
        tip_anchor = self.tcp_pose() * self._tip_anchor
        box_anchor = box.entity.pose * self._box_anchor
        rotation = tip_anchor.to_transformation_matrix()[:3, :3]
        error = np.asarray(tip_anchor.p) - box_anchor.p
        angular_error = _rotation_vector(rotation.T @ box_anchor.to_transformation_matrix()[:3, :3])
        if np.linalg.norm(error) > 0.002 or np.linalg.norm(angular_error) > 0.06:
            self._release("anchor_drift", lost=True, drift_m=float(np.linalg.norm(error)),
                          angular_drift_rad=float(np.linalg.norm(angular_error)))
            return
        # Vacuum tension can separate compression manifolds without breaking compliant lips.
        mask = self._geometric_mask(box, self.tcp_pose(), require_upright=False).astype(np.int8)
        if np.count_nonzero(mask) < MIN_CUPS:
            self._release("contact_seal_lost", lost=True)
            return
        self.active_cups[:] = mask
        self._configure_drive(int(mask.sum()))
        velocity = np.asarray(box.body.linear_velocity, dtype=float)
        omega = np.asarray(box.body.angular_velocity, dtype=float)
        tip_velocity = np.asarray(self.tip.linear_velocity, dtype=float)
        tip_omega = np.asarray(self.tip.angular_velocity, dtype=float)
        box_anchor_velocity = velocity + np.cross(omega, box_anchor.p - box.entity.pose.p)
        tip_anchor_velocity = tip_velocity + np.cross(tip_omega, tip_anchor.p - self.tcp_pose().p)
        spring_force = rotation.T @ (LINEAR_STIFFNESS * error
                                     + LINEAR_DAMPING * (tip_anchor_velocity - box_anchor_velocity))
        spring_torque = (-ANGULAR_STIFFNESS * angular_error
                         + ANGULAR_DAMPING * (rotation.T @ (tip_omega - omega)))
        acceleration = (velocity - self._previous_velocity) / self._dt
        alpha = self._dt / (0.02 + self._dt)
        self._acceleration += alpha * (acceleration - self._acceleration)
        self._previous_velocity = velocity.copy()
        demand = float(box.body.mass) * (self._acceleration + (0, 0, 9.81))
        demand_torque = np.linalg.norm(np.cross(box_anchor.p - box.entity.pose.p, demand))
        values = np.r_[error, angular_error, spring_force, spring_torque, demand]
        # PhysX caps drive forces; unclipped spring estimates are not reaction forces.
        overloaded = (not np.isfinite(values).all()
                      or np.any(np.abs(rotation.T @ demand) > self._axis_limits)
                      or demand_torque > TORQUE_LIMIT)
        self._overload_time = self._overload_time + self._dt if overloaded else 0.0
        if self._overload_time >= 0.025:
            self._release("suction_overload", lost=True,
                          estimated_force_n=float(np.linalg.norm(demand)),
                          estimated_torque_nm=float(demand_torque))

    def step(self, boxes):
        if self._closed:
            raise MotionError("robot is closed", "closed")
        passive = self.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
        self.robot.set_qf(np.clip(passive, -0.6 * self.effort, 0.6 * self.effort))
        if not self.vacuum:
            if self.held is not None:
                self._release("vacuum_off")
            return
        if self.held is not None:
            self._monitor_hold(boxes)
            return
        box, mask = self._contact_seal(boxes)
        self.active_cups.fill(0)
        if box is not None:
            self._attach(box, mask)

    def close(self):
        if self._closed:
            return
        self.vacuum = False
        try:
            self._release("close")
        finally:
            self._tmp.cleanup()
            self._closed = True
