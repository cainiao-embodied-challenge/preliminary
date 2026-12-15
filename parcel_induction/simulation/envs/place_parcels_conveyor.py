from ._base_task import Base_Task
from .utils import *
import sapien
import numpy as np
import transforms3d as t3d

TABLE_TOP = 0.74

SPECS = [
    {"id": 1, "L": 0.105, "W": 0.062, "H": 0.028},
    {"id": 2, "L": 0.135, "W": 0.068, "H": 0.046},
    {"id": 3, "L": 0.165, "W": 0.074, "H": 0.060},
    {"id": 4, "L": 0.120, "W": 0.066, "H": 0.036},
    {"id": 5, "L": 0.150, "W": 0.071, "H": 0.053},
]

POSE_Q = {
    "label": [1.0, 0.0, 0.0, 0.0],
    "down": t3d.euler.euler2quat(np.pi, 0, 0),
    "side": t3d.euler.euler2quat(np.pi / 2, 0, 0),
    "end": t3d.euler.euler2quat(0, np.pi / 2, 0),
}
POSE_HEIGHT = {"label": "H", "down": "H", "side": "W", "end": "L"}

# Dual-arm handoff: the right arm picks each parcel off the chute and sets it on
# a table transfer point; the left arm then takes it from the table onto the belt.
ARM_CHUTE = "right"
ARM_BELT = "left"
HANDOFF_XY = (0.03, -0.11)
# mid-air hand-to-hand transfer point for flips: inside both arms' reach
AIR_HANDOFF = (0.08, -0.11, 0.92)
# idle "ready" hovers near each arm's workspace, like the real line: arms wait
# above their next work area instead of travelling back to a far home pose
RIGHT_READY = (0.32, -0.10, 0.96)
LEFT_READY = (-0.10, -0.11, TABLE_TOP + 0.24)

# Gentle, wide discharge chute on the +x side. Its low end sits inside the right
# arm's reach; a bottom baffle holds parcels at the pick station so they never
# slide off. Parcels queue up the slope and are fed down one at a time.
CHUTE_ANGLE = 0.30
CHUTE_LOW_END = (0.40, -0.10, 0.80)
RAMP_HALF = (0.26, 0.22, 0.012)


# Long induction conveyor running along -x, like a real logistics feed line:
# side channels, floor legs and a downstream scan gantry. Released parcels are
# dragged downstream at belt speed and run off the far end out of view.
BELT_PLACE_X = -0.35
BELT_END_X = -1.80
BELT_SPEED = 0.30
LANE_Y = {1: 0.02, 2: -0.06, 3: -0.14}


class place_parcels_conveyor(Base_Task):
    PARCEL_SPECS = SPECS
    PARCEL_NUM = 3
    REQUIRE_LABEL_UP = True
    SAME_SHAPE = False
    SINGLE_PARCEL = True
    SERIAL_REPEAT = True
    LABEL_DOWN_PROB = 1.0

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)
        self._is_test = bool(kwags.get("is_test", False))
        center = np.array([-0.40, -0.06, 0.80])
        pos = np.array([-0.40, -1.90, 2.20])
        f = center - pos
        f = f / np.linalg.norm(f)
        left = np.cross(np.array([0.0, 0.0, 1.0]), f)
        left = left / np.linalg.norm(left)
        up = np.cross(f, left)
        m = np.eye(4)
        m[:3, :3] = np.stack([f, left, up], axis=1)
        m[:3, 3] = pos
        for cam in self.scene.get_cameras():
            if getattr(cam, "name", "") == "head_camera":
                cam.entity.set_pose(sapien.Pose(m))

    def load_actors(self):
        self.base_z = TABLE_TOP + self.table_z_bias
        self._ignore_intra_arm_collisions()

        # ---- long induction conveyor: belt + side channels + legs + scan gantry ----
        belt_cx, belt_cy = -1.05, -0.06
        belt_hx, belt_hy = 0.78, 0.12
        belt_t = 0.02
        create_box(self, sapien.Pose([belt_cx, belt_cy, TABLE_TOP + belt_t / 2]),
                   [belt_hx, belt_hy, belt_t / 2], color=(0.13, 0.13, 0.14),
                   is_static=True, name="belt")
        rail_h = 0.05
        for sy in (1, -1):
            create_box(self, sapien.Pose([belt_cx, belt_cy + sy * (belt_hy + 0.008),
                                          TABLE_TOP + belt_t + rail_h / 2]),
                       [belt_hx, 0.008, rail_h / 2], color=(0.45, 0.47, 0.50),
                       is_static=True, name=f"belt_rail_{sy}")
        # floor-standing support legs beyond the table edge
        for lx in (-0.83, -1.13, -1.43, -1.73):
            for sy in (1, -1):
                leg_top = TABLE_TOP
                create_box(self, sapien.Pose([lx, belt_cy + sy * (belt_hy - 0.02), leg_top / 2]),
                           [0.025, 0.025, leg_top / 2], color=(0.35, 0.37, 0.40),
                           is_static=True, name=f"belt_leg_{lx}_{sy}")
        # downstream scan gantry (DWS arch) the parcels pass under
        gx = -0.88
        belt_top_nominal = TABLE_TOP + belt_t
        post_top = 1.18
        for sy in (1, -1):
            create_box(self, sapien.Pose([gx, belt_cy + sy * (belt_hy + 0.03),
                                          (belt_top_nominal + post_top) / 2]),
                       [0.025, 0.025, (post_top - belt_top_nominal) / 2],
                       color=(0.30, 0.32, 0.35), is_static=True, name=f"gantry_post_{sy}")
        create_box(self, sapien.Pose([gx, belt_cy, post_top + 0.02]),
                   [0.03, belt_hy + 0.06, 0.02], color=(0.30, 0.32, 0.35),
                   is_static=True, name="gantry_bar")
        create_box(self, sapien.Pose([gx, belt_cy, post_top - 0.06]),
                   [0.05, 0.09, 0.05], color=(0.10, 0.10, 0.12),
                   is_static=True, name="gantry_scanner")
        self.belt_top = self.base_z + belt_t

        # ---- gentle wide discharge chute on the +x side, bottom baffle ----
        ramp_q = t3d.euler.euler2quat(0, -CHUTE_ANGLE, 0)
        ramp_R = t3d.quaternions.quat2mat(ramp_q)
        ramp_half = np.array(RAMP_HALF)
        low = np.array(CHUTE_LOW_END)
        ramp_c = low - ramp_R @ np.array([-ramp_half[0], 0.0, 0.0])
        create_box(self, sapien.Pose(ramp_c, ramp_q), ramp_half,
                   color=(0.40, 0.42, 0.45), is_static=True, name="chute_ramp")
        for sy in (1, -1):
            create_box(self, sapien.Pose(ramp_c + ramp_R @ np.array([0, sy * (ramp_half[1] + 0.005), 0.05]), ramp_q),
                       [ramp_half[0], 0.006, 0.05], color=(0.40, 0.42, 0.45),
                       is_static=True, name=f"chute_side_{sy}")
        # bottom baffle + guard lip at the low edge stop parcels sliding off
        create_box(self, sapien.Pose([low[0] - 0.01, -0.10, low[2] + 0.02]),
                   [0.012, ramp_half[1], 0.06], color=(0.55, 0.35, 0.20),
                   is_static=True, name="chute_baffle")
        create_box(self, sapien.Pose([low[0] - 0.022, -0.10, low[2] - 0.05]),
                   [0.012, ramp_half[1], 0.035], color=(0.55, 0.35, 0.20),
                   is_static=True, name="chute_guard")
        self._ramp_c, self._ramp_R, self._ramp_half = ramp_c, ramp_R, ramp_half
        # high-friction ramp + grip parcels: static friction holds every parcel
        # at its random spawn spot (tan(CHUTE_ANGLE)~0.31 < mu), no sliding
        ramp_mat = sapien.physx.PhysxMaterial(0.9, 0.8, 0.0)
        self._grip_mat = sapien.physx.PhysxMaterial(0.9, 0.8, 0.0)
        self._slick_mat = sapien.physx.PhysxMaterial(0.15, 0.12, 0.0)
        self._set_ramp_material(ramp_mat)

        self.parcels, self.parcel_ids = [], []
        self.chute = []
        specs = list(self.PARCEL_SPECS)
        if self.SINGLE_PARCEL:
            specs = [specs[int(np.random.randint(len(specs)))]]
        elif self.SAME_SHAPE:
            specs = [specs[int(np.random.randint(len(specs)))]] * self.PARCEL_NUM
        else:
            specs = [specs[int(np.random.randint(len(specs)))] for _ in range(self.PARCEL_NUM)]
        self._specs = specs
        # rejection-sample the WHOLE layout so footprints are always disjoint;
        # a partially-overlapping spawn makes the contact solver eject parcels
        placed_xy = None
        for _ in range(60):
            cand = []
            for spec in specs:
                for _ in range(80):
                    lx = np.random.uniform(-0.24, 0.02)
                    ly = np.random.uniform(-0.16, 0.05)
                    if lx > -0.08 and ly > -0.02:
                        continue  # probed right-arm reach limit
                    if abs(lx) + spec["L"] / 2 > ramp_half[0] - 0.01:
                        continue
                    if abs(ly) + spec["W"] / 2 > ramp_half[1] - 0.01:
                        continue
                    if all(abs(lx - px) >= (spec["L"] + pL) / 2 + 0.01
                           or abs(ly - py) >= (spec["W"] + pW) / 2 + 0.01
                           for px, py, pL, pW in cand):
                        cand.append((lx, ly, spec["L"], spec["W"]))
                        break
                else:
                    break
            if len(cand) == len(specs):
                placed_xy = cand
                break
        if placed_xy is None:
            # guaranteed-disjoint fallback slots (still inside the reach band)
            slots = {1: [(-0.14, -0.08)],
                     2: [(-0.20, -0.12), (-0.20, -0.03)],
                     3: [(-0.20, -0.12), (-0.20, -0.03), (-0.14, -0.08)]}[len(specs)]
            placed_xy = [(x, y, s["L"], s["W"]) for (x, y), s in zip(slots, specs)]
        for i, spec in enumerate(specs):
            pose_name = "down" if np.random.rand() < self.LABEL_DOWN_PROB else "label"
            half_h = spec[POSE_HEIGHT[pose_name]] / 2
            lx, ly = placed_xy[i][0], placed_xy[i][1]
            local = np.array([lx, ly, ramp_half[2] + half_h + 0.002])
            start = ramp_c + ramp_R @ local
            start_q = t3d.quaternions.mat2quat(ramp_R @ t3d.quaternions.quat2mat(POSE_Q[pose_name]))
            parcel = create_actor(self, sapien.Pose(start, start_q),
                                  modelname="parcel_multi", convex=True, model_id=spec["id"])
            self.add_prohibit_area(parcel, padding=0.05)
            for comp in parcel.actor.get_components():
                if isinstance(comp, sapien.physx.PhysxRigidDynamicComponent):
                    for sh in comp.get_collision_shapes():
                        sh.set_physical_material(self._grip_mat)
            self.parcels.append(parcel)
            self.parcel_ids.append(spec["id"])
            rest = np.array([HANDOFF_XY[0], HANDOFF_XY[1], TABLE_TOP + half_h + 0.004])
            self.chute.append({"parcel": parcel, "start": start, "start_q": start_q,
                               "half_h": half_h,
                               "freeze_p": start, "freeze_q": start_q,
                               "rest": rest, "rest_q": POSE_Q[pose_name],
                               "q": POSE_Q[pose_name]})

        # ---- belt drive + hold lists: hook the physics step ----
        self.on_belt = []
        self.label_up = {}
        self._demo_done = False
        self._is_test = False
        self._script_running = False
        self.rest_held = []
        # parcels hold by friction alone (mu 0.9 > tan(chute angle) 0.31);
        # freeze_held only exists for transient scripted holds
        self.freeze_held = []
        self.carry_held = []
        self._parcel_col_groups = {}
        self._release_cd = {}
        self._orig_step = self.scene.step
        self.scene.step = self._step_with_belt

    def _set_ramp_material(self, mat):
        for name in ("chute_ramp", "chute_side_1", "chute_side_-1"):
            for actor in self.scene.get_all_actors():
                if actor.name == name:
                    for comp in actor.get_components():
                        if isinstance(comp, sapien.physx.PhysxRigidStaticComponent):
                            for sh in comp.get_collision_shapes():
                                sh.set_physical_material(mat)

    def _body(self, parcel):
        for c in parcel.actor.get_components():
            if isinstance(c, sapien.physx.PhysxRigidDynamicComponent):
                return c
        return None

    def _step_with_belt(self):
        self._orig_step()
        for c in self.chute:
            if c["parcel"] in self.freeze_held:
                c["parcel"].actor.set_pose(sapien.Pose(c["freeze_p"], c["freeze_q"]))
            elif c["parcel"] in self.rest_held:
                c["parcel"].actor.set_pose(sapien.Pose(c["rest"], c["rest_q"]))
        if self._is_test and not self._script_running:
            self._update_test_grasp()
        for h in self.carry_held:
            p7 = self.robot.get_left_ee_pose() if h["arm"] == "left" else self.robot.get_right_ee_pose()
            ee = sapien.Pose(np.array(p7[:3]), np.array(p7[3:]))
            h["parcel"].actor.set_pose(ee * h["offset"])
        # scripted demos drive only parcels they registered on the belt; policy
        # rollouts drive any parcel resting on the lane
        if self._script_running:
            self.on_belt = [p for p in self.on_belt if p.get_pose().p[0] >= BELT_END_X]
            drive = list(self.on_belt)
        else:
            held = {h["parcel"] for h in self.carry_held}
            drive = []
            for parcel in self.parcels:
                if parcel in held:
                    continue
                p = parcel.get_pose().p
                if p[0] < BELT_END_X:
                    continue
                on_lane = abs(p[0] + 1.05) <= 0.78 and abs(p[1] + 0.06) <= 0.12
                bottom = p[2] - self._half_height(parcel)
                if on_lane and self.belt_top - 0.03 <= bottom <= self.belt_top + 0.06:
                    drive.append(parcel)
        for parcel in drive:
            body = self._body(parcel)
            if body is None:
                continue
            v = body.get_linear_velocity()
            body.set_linear_velocity([-BELT_SPEED, 0.0, v[2]])

    def _ignore_intra_arm_collisions(self):
        # curobo's collision spheres allow wrist poses where link4/link6
        # meshes physically overlap; physx self-contact then pins the servo
        # far from the planned joint target. give each arm its own collision
        # id so links within one arm pass through each other while arm-arm
        # and arm-world contacts remain enabled
        for link in self.robot.left_entity.get_links():
            name = link.get_name()
            if name.startswith("fl_") or name == "left_camera":
                gid = 0x1101
            elif name.startswith("fr_") or name == "right_camera":
                gid = 0x1102
            else:
                continue
            for sh in link.get_collision_shapes():
                g = np.asarray(sh.get_collision_groups(), dtype=int).tolist()
                g[2] = int(g[2]) | 0x8000
                g[3] = gid
                sh.set_collision_groups(g)

    def _set_cross_arm_collision(self, enabled):
        # during the standing-parcel takeover both grippers occupy the same
        # small volume; with arm-arm contacts on the left wrist is blocked
        # ~6cm above the grasp pose and never reaches the parcel centre.
        # share the left-arm id with the right arm only for the handoff
        # window, then restore so the arms do not pass through each other
        gid = 0x1102 if enabled else 0x1101
        for link in self.robot.left_entity.get_links():
            name = link.get_name()
            if name.startswith("fr_") or name == "right_camera":
                for sh in link.get_collision_shapes():
                    g = np.asarray(sh.get_collision_groups(), dtype=int).tolist()
                    g[3] = gid
                    sh.set_collision_groups(g)

    def _set_parcel_collision(self, parcel, enabled):
        body = self._body(parcel)
        if body is None:
            return
        shapes = body.get_collision_shapes()
        if enabled:
            stored = self._parcel_col_groups.pop(parcel, None)
            if stored is None:
                return
            for sh, groups in zip(shapes, stored):
                sh.set_collision_groups(groups)
        else:
            if parcel in self._parcel_col_groups:
                return
            self._parcel_col_groups[parcel] = [
                np.asarray(sh.get_collision_groups(), dtype=int).tolist() for sh in shapes]
            for sh in shapes:
                sh.set_collision_groups([0, 0, 0, 0])

    def _attach(self, parcel, arm):
        for lst in (self.freeze_held, self.rest_held):
            if parcel in lst:
                lst.remove(parcel)
        p7 = self.robot.get_left_ee_pose() if arm == "left" else self.robot.get_right_ee_pose()
        ee = sapien.Pose(np.array(p7[:3]), np.array(p7[3:]))
        grip_val = (self.robot.left_gripper_val if arm == "left"
                    else self.robot.right_gripper_val)
        self.carry_held.append({"parcel": parcel, "arm": arm,
                                "offset": ee.inv() * parcel.get_pose(),
                                "grip_val": grip_val,
                                "grip_open": self.robot.get_actual_gripper_val(arm)})

    def _robot_link_names(self):
        names = set()
        for ent in (self.robot.left_entity, self.robot.right_entity):
            for link in ent.get_links():
                names.add(link.name)
        return names

    def _arm_finger_links(self, arm):
        # fix_gripper_name 为空时，手指 link 名要从夹爪 joint 的 child_link 取
        gj = self.robot.left_gripper if arm == "left" else self.robot.right_gripper
        names = {g[0].child_link.get_name() for g in gj}
        fix = self.robot.left_fix_gripper_name if arm == "left" else self.robot.right_fix_gripper_name
        return names | set(fix)

    def _grip_contact_ok(self, parcel, arm):
        """包裹必须由该臂两指夹住，且不得碰到其它任何机器人连杆（含腕相机）。"""
        fingers = self._arm_finger_links(arm)
        robot_links = self._robot_link_names()
        ent = parcel.actor
        hit_f, hit_r = set(), set()
        for c in self.scene.get_contacts():
            bodies = list(c.bodies)
            if len(bodies) < 2:
                continue
            if not any(getattr(b, "entity", None) is ent for b in bodies):
                continue
            for b in bodies:
                if getattr(b, "entity", None) is ent:
                    continue
                nm = getattr(b, "name", "") or ""
                if nm in fingers:
                    hit_f.add(nm)
                elif nm in robot_links:
                    hit_r.add(nm)
        # top-down 抓取时腕相机/link6 距包裹只有 gripper_bias，擦碰是固有的，
        # 只有"两指是否真的夹住"才是硬判据
        return len(hit_f) >= 2, sorted(hit_f), sorted(hit_r)

    GRIP_FAIL_TAGS: set = {"chute_grasp", "table_relay", "air_handoff", "next_chute_grasp"}

    def _attach_checked(self, parcel, arm, tag=""):
        ok, hit_f, hit_r = self._grip_contact_ok(parcel, arm)
        if ok and tag in ("air_handoff", "table_relay", "chute_grasp", "next_chute_grasp"):
            # contacts alone can be fooled by a brush during approach; require
            # the parcel centre to actually sit between the finger pads
            p7 = self._ee_pos(arm)
            ee = sapien.Pose(np.array(p7[:3]), np.array(p7[3:]))
            off = (ee.inv() * parcel.get_pose()).p
            # table_relay stand takeover also tolerates small exec lag; arm-arm
            # collisions are suppressed during takeover, so the centre offset
            # should sit near [0.12, 0, 0] but keep loose bounds for tracking lag
            if tag == "table_relay":
                ok = 0.09 <= off[0] <= 0.18 and abs(off[1]) <= 0.035 and abs(off[2]) <= 0.09
            else:
                ok = 0.09 <= off[0] <= 0.15 and abs(off[1]) <= 0.02 and abs(off[2]) <= 0.035
            if not ok:
                print(f"[grip] {tag}/{arm}: 几何门槛失败 offset_in_ee={np.round(off, 4)}")
        if not ok:
            print(f"[grip] {tag}/{arm}: 夹持校验失败 fingers={hit_f} robot_others={hit_r}")
            if tag in self.GRIP_FAIL_TAGS:
                self.plan_success = False
                self._fail_stage = f"grip_check_{arm}_{tag}"
                return False
        self._attach(parcel, arm)
        return True

    def _detach(self, parcel, arm=None):
        self.carry_held = [h for h in self.carry_held
                           if not (h["parcel"] is parcel and (arm is None or h["arm"] == arm))]

    def _update_test_grasp(self):
        # policy rollouts have no scripted attach; emulate a real pinch grip so
        # the carried-parcel dynamics match what the training demos showed
        for p in list(self._release_cd):
            self._release_cd[p]["steps"] -= 1
            if self._release_cd[p]["steps"] <= 0:
                del self._release_cd[p]
        held = {h["parcel"]: h for h in self.carry_held}
        for parcel in self.parcels:
            h = held.get(parcel)
            if h is not None:
                arm = h["arm"]
                val = (self.robot.left_gripper_val if arm == "left"
                       else self.robot.right_gripper_val)
                actual = self.robot.get_actual_gripper_val(arm)
                # physical release: fingers actually opened wider than at grip,
                # independent of command amplitude; command rise is a fallback
                opened_phys = actual - h["grip_open"] >= 0.15 or actual > 0.85
                opened_cmd = val > 0.8 or val - h["grip_val"] >= 0.3
                if opened_phys or opened_cmd:
                    self._detach(parcel, arm)
                    # block only the releasing arm from re-sucking the parcel;
                    # the other arm must still catch it instantly at a handoff
                    self._release_cd[parcel] = {"arm": arm, "steps": 50}
                continue
            cd = self._release_cd.get(parcel)
            for a in ("left", "right"):
                if cd is not None and cd["arm"] == a:
                    continue
                closed = (self.robot.is_left_gripper_close() if a == "left"
                          else self.robot.is_right_gripper_close())
                if not (closed and self._grip_contact_ok(parcel, a)[0]):
                    continue
                # B-strict: fingers must be held APART by the parcel (real pinch).
                # an empty close drives measured opening to ~0 -> reject
                if self.robot.get_actual_gripper_val(a) < 0.2:
                    continue
                # parcel centre must sit inside the finger mouth, same gate as
                # collection _attach_checked; side brushes must not weld
                p7 = self._ee_pos(a)
                ee = sapien.Pose(np.array(p7[:3]), np.array(p7[3:]))
                off = (ee.inv() * parcel.get_pose()).p
                if 0.09 <= off[0] <= 0.15 and abs(off[1]) <= 0.02 and abs(off[2]) <= 0.035:
                    self._attach(parcel, a)
                    break

    def _td_mat(self, yaw):
        td = np.column_stack([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        return t3d.euler.euler2mat(0, 0, yaw) @ td

    def _flip_plan(self, parcel, R_pg_right, type_pref=None):
        # 90+90 split flip: right side-holds the parcel (label normal toward
        # -x, its closing axis vertical), left end-grasps along the horizontal
        # axis with pads on the label/bottom LARGE faces (closing axis
        # perpendicular to the right's). Carrying to a vertical-pinch belt
        # place completes the flip; neither wrist rotates >90 deg at handoff.
        air = np.array(AIR_HANDOFF)
        ee = self._ee_pos(ARM_CHUTE)
        off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (parcel.get_pose().p - ee[:3])
        # right's closing axis in parcel frame (from the chute grasp)
        c_par = R_pg_right.T @ np.array([0.0, 1.0, 0.0])
        if abs(c_par[2]) <= max(abs(c_par[0]), abs(c_par[1])):
            vs = sorted((0, 1), key=lambda v: -abs(c_par[v]))
            for v in vs:
                h = 1 - v
                for s_v in (1.0, -1.0):
                    cols = [None, None, None]
                    cols[2] = np.array([-1.0, 0.0, 0.0])   # label normal -> -x
                    cols[v] = s_v * np.array([0.0, 0.0, 1.0])
                    cols[h] = np.cross(cols[2], cols[v])
                    R_held = np.column_stack(cols)
                    if np.linalg.det(R_held) < 0:
                        cols[h] = -cols[h]
                        R_held = np.column_stack(cols)
                    q_r = t3d.quaternions.mat2quat(R_held @ R_pg_right.T).tolist()
                    off = t3d.quaternions.quat2mat(q_r) @ off_local
                    hover = [air[0] - off[0], air[1] - off[1],
                             max(ee[2], air[2] + 0.16), *q_r]
                    final = [air[0] - off[0], air[1] - off[1],
                             air[2] - off[2], *q_r]
                    if not (self._reachable(ARM_CHUTE, hover)
                            and self._reachable(ARM_CHUTE, final)):
                        continue
                    # left: horizontal end-approach, close on the label normal
                    for s_l in (-1.0, 1.0):
                        ex_l = s_l * R_held[:, h]
                        ey_l = R_held[:, 2]
                        R_gl = np.column_stack([ex_l, ey_l, np.cross(ex_l, ey_l)])
                        x_ax = R_gl[:, 0]
                        gq = t3d.quaternions.mat2quat(R_gl).tolist()
                        grasp = [*(air - 0.12 * x_ax), *gq]
                        pre = [*(air - 0.22 * x_ax), *gq]
                        if self._reachable(ARM_BELT, pre, tries=1) and \
                                self._reachable(ARM_BELT, grasp, tries=1):
                            return q_r, R_gl, R_held
        # right closes on the label axis (label lying horizontal): vertical
        # right closing and label toward -x cannot coexist; fall back to the
        # proven side-grasp handoff (left closes parallel to right)
        yaw_h = {"side": -np.pi / 2, "end": np.pi}
        for tp in ("side", "end"):
            R_held = t3d.euler.euler2mat(0, 0, yaw_h[tp]) @ \
                t3d.quaternions.quat2mat(POSE_Q[tp])
            q_r = t3d.quaternions.mat2quat(R_held @ R_pg_right.T).tolist()
            off = t3d.quaternions.quat2mat(q_r) @ off_local
            hover = [air[0] - off[0], air[1] - off[1],
                     max(ee[2], air[2] + 0.16), *q_r]
            final = [air[0] - off[0], air[1] - off[1],
                     air[2] - off[2], *q_r]
            if not (self._reachable(ARM_CHUTE, hover)
                    and self._reachable(ARM_CHUTE, final)):
                continue
            for yaw_l in (0.0, np.pi):
                R_gl = R_held @ self._td_mat(yaw_l)
                x_ax = R_gl[:, 0]
                gq = t3d.quaternions.mat2quat(R_gl).tolist()
                grasp = [*(air - 0.12 * x_ax), *gq]
                pre = [*(air - 0.22 * x_ax), *gq]
                if self._reachable(ARM_BELT, pre, tries=1) and \
                        self._reachable(ARM_BELT, grasp, tries=1):
                    return q_r, R_gl, R_held
        return None

    def _stand_relay_plan(self, parcel, R_pg_right):
        # right stands the parcel at the table relay point: label normal -> -x
        # (toward the left arm), local y vertical (side-standing: height W,
        # wide footprint). right keeps holding until left top-down grasps the
        # standing parcel (free-resting would tip: the footprint always
        # includes the thin label-normal axis), then left lays it flat.
        handoff = np.array(HANDOFF_XY)
        ee = self._ee_pos(ARM_CHUTE)
        off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (parcel.get_pose().p - ee[:3])
        ext = np.array(parcel.config["extents"], dtype=float)
        gy_axis = int(np.argmax(np.abs(R_pg_right[:, 1])))
        for v in (1,):
            h = 1 - v
            for s_v in (1.0, -1.0):
                cols = [None, None, None]
                cols[2] = np.array([-1.0, 0.0, 0.0])
                cols[v] = s_v * np.array([0.0, 0.0, 1.0])
                cols[h] = np.cross(cols[2], cols[v])
                R_held = np.column_stack(cols)
                if np.linalg.det(R_held) < 0:
                    cols[h] = -cols[h]
                    R_held = np.column_stack(cols)
                q_r = t3d.quaternions.mat2quat(R_held @ R_pg_right.T).tolist()
                # curobo's collision margin retreats the plan when the lower
                # pad / parcel bottom sits within ~4cm of the table (status
                # stays Success, endpoint compromised -> closed-loop oscillates);
                # hold the standing parcel ~5.5cm above the table instead
                clear = 0.055 if v == gy_axis else 0.004
                rest_z = TABLE_TOP + ext[v] / 2 + clear
                off = t3d.quaternions.quat2mat(q_r) @ off_local
                hc_ok = None
                for hc in (0.12, 0.06, 0.03):
                    hover = [handoff[0] - off[0], handoff[1] - off[1],
                             rest_z + hc, *q_r]
                    final = [handoff[0] - off[0], handoff[1] - off[1],
                             rest_z - off[2], *q_r]
                    if self._reachable(ARM_CHUTE, hover) and \
                            self._reachable(ARM_CHUTE, final):
                        hc_ok = hc
                        break
                if hc_ok is None:
                    print(f"[standplan] v={v} s_v={s_v} right unreachable "
                          f"final={np.round(final[:3], 3)}", flush=True)
                    continue
                horiz = [i for i in range(3) if abs(R_held[:, i][2]) < 0.35]
                span = min(horiz, key=lambda i: ext[i])
                span_dir = np.array(R_held[:, span], dtype=float)
                span_dir[2] = 0.0
                span_dir /= np.linalg.norm(span_dir)
                left_ok = False
                for sign in (-1.0, 1.0):
                    ny = sign * span_dir
                    nx = np.array([0.0, 0.0, -1.0])
                    gq = t3d.quaternions.mat2quat(
                        np.column_stack([nx, ny, np.cross(nx, ny)])).tolist()
                    gz = rest_z + 0.12
                    grasp_l = [handoff[0], handoff[1], gz, *gq]
                    pre_l = [handoff[0], handoff[1], gz + 0.06, *gq]
                    if self._reachable(ARM_BELT, pre_l, tries=1) and \
                            self._reachable(ARM_BELT, grasp_l, tries=1):
                        left_ok = True
                        break
                if not left_ok:
                    print(f"[standplan] v={v} s_v={s_v} left top-down unreachable",
                          flush=True)
                    continue
                return q_r, rest_z, v, hc_ok
        return None
    def _topdown_grasps(self, parcel, pre_dis=0.10):
        pose = parcel.get_pose()
        R = t3d.quaternions.quat2mat(pose.q)
        ext = parcel.config["extents"]
        cols = [R[:, i] for i in range(3)]
        horiz = [i for i in range(3) if abs(cols[i][2]) < 0.35]
        if len(horiz) != 2:
            horiz = sorted(range(3), key=lambda i: abs(cols[i][2]))[:2]
        a, b = horiz
        span = a if ext[a] <= ext[b] else b
        span_dir = np.array(cols[span], dtype=float)
        span_dir[2] = 0.0
        span_dir /= np.linalg.norm(span_dir)

        new_x = np.array([0.0, 0.0, -1.0])
        cx, cy, cz = pose.p
        candidates = []
        for sign in (-1.0, 1.0):
            new_y = sign * span_dir
            new_z = np.cross(new_x, new_y)
            q = t3d.quaternions.mat2quat(np.column_stack([new_x, new_y, new_z]))
            grasp = [float(cx), float(cy), float(cz + 0.12), *q.tolist()]
            pre = [float(cx), float(cy), float(cz + 0.12 + pre_dis), *q.tolist()]
            candidates.append((pre, grasp))
        return candidates

    def _reachable(self, arm, pose, tries=2):
        plan = self.robot.left_plan_path if arm == "left" else self.robot.right_plan_path
        joints = self.robot.left_arm_joints if arm == "left" else self.robot.right_arm_joints
        bounds = self._arm_joint_bounds(joints)
        for _ in range(tries):
            res = plan(pose)
            if res["status"] != "Success":
                continue
            pos = res.get("position")
            if pos is None:
                return True
            v = np.asarray(pos, dtype=float).reshape(-1, len(bounds))
            # reject unwrapped wrist solutions: they poison every later plan
            if np.maximum(bounds[:, 0] - v, v - bounds[:, 1]).max() <= 0:
                return True
        return False

    def _plan_grasp(self, parcel, arm, pre_dis=0.10, tries=4):
        for pre_pose, grasp_pose in self._topdown_grasps(parcel, pre_dis):
            for _ in range(tries):
                if not self.plan_success:
                    return None
                if self._reachable(arm, pre_pose) and self._reachable(arm, grasp_pose):
                    return pre_pose, grasp_pose
        self._fail_stage = f"plan_grasp_{arm}"
        return None

    def _grasp_actions(self, arm, pre_pose, grasp_pose):
        actions = []
        if arm == ARM_CHUTE:
            # wide-open fingers catch on the chute walls; right only pinches
            # short edges so the old ~6.9cm half-gap is enough here
            actions.append(Action(arm, "open", target_gripper_pos=0.6))
        actions.append(Action(arm, "move", target_pose=pre_pose))
        if not np.allclose(np.array(pre_pose[:3]), np.array(grasp_pose[:3]), atol=1e-4):
            actions.append(Action(arm, "move", target_pose=grasp_pose))
        actions.append(Action(arm, "close", target_gripper_pos=0.0))
        return actions

    def _fix_wrap(self, arm):
        # curobo sometimes returns unwrapped wrist solutions; executing them
        # leaves joints out of bounds and poisons every later plan. a full-turn
        # wrap is the same physical orientation, so snap it back into limits
        ent = self.robot.left_entity if arm == "left" else self.robot.right_entity
        joints = self.robot.left_arm_joints if arm == "left" else self.robot.right_arm_joints
        allj = ent.get_active_joints()
        q = np.asarray(ent.get_qpos(), dtype=float).copy()
        changed = False
        for j in joints:
            lo, hi = np.asarray(j.get_limits(), dtype=float).reshape(-1)[:2]
            if hi - lo < 2 * np.pi - 1e-3:
                continue
            i = allj.index(j)
            if q[i] < lo or q[i] > hi:
                q[i] = lo + (q[i] - lo) % (2 * np.pi)
                changed = True
        if changed:
            ent.set_qpos(q)

    def _exec(self, arm, actions, tries=6, tag=""):
        self._fix_wrap(arm)
        for act in actions:
            for _ in range(tries):
                if self.move((ArmTag(arm), [act])):
                    break
                self.plan_success = True
            else:
                self.plan_success = False
                self._fail_stage = f"exec_{arm}_{tag}"
                return False
        self._fix_wrap(arm)
        return True

    def _ee_pos(self, arm):
        p = self.robot.get_left_ee_pose() if arm == "left" else self.robot.get_right_ee_pose()
        return np.array(p)

    def _lane_xy(self, parcel_id, idx=None):
        ys = [LANE_Y[k] for k in sorted(LANE_Y)]
        y = ys[idx % len(ys)] if idx is not None else LANE_Y[parcel_id]
        return np.array([BELT_PLACE_X, y])

    def _place_hover(self, parcel, arm, target_xy, rest_z, orient=None):
        ee = self._ee_pos(arm)
        obj = parcel.get_pose()
        q = ee[3:] if orient is None else orient
        off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (obj.p - ee[:3])
        off = t3d.quaternions.quat2mat(q) @ off_local
        hover = [target_xy[0] - off[0], target_xy[1] - off[1],
                 max(ee[2], rest_z + 0.16), *q]
        return [Action(arm, "move", target_pose=hover)]

    def _place_final(self, parcel, arm, target_xy, rest_z, orient=None):
        ee = self._ee_pos(arm)
        obj = parcel.get_pose()
        q = ee[3:] if orient is None else orient
        # the parcel rides in the ee frame, so the world offset must be rotated
        # into the release orientation; using the current one lands it off target
        off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (obj.p - ee[:3])
        off = t3d.quaternions.quat2mat(q) @ off_local
        final = [target_xy[0] - off[0], target_xy[1] - off[1], rest_z - off[2], *q]
        return [
            Action(arm, "move", target_pose=final),
            Action(arm, "open", target_gripper_pos=1.0),
        ]

    def _label_up_orient(self, parcel, arm, target_xy, rest_z, R_pg, handoff_check=False,
                         label_down=False):
        # R_pg = R_ee_grasp^T @ R_parcel_grasp stays fixed while carried, so
        # R_ee_release = Rz(yaw) @ R_pg^T puts the label normal on world +z.
        # label_down flips it to -z (still flat) for the no-requirement scenes.
        Rp_inv = R_pg.T
        if label_down:
            Rp_inv = t3d.euler.euler2mat(np.pi, 0, 0) @ Rp_inv
        ee = self._ee_pos(arm)
        # the parcel rides in the ee frame: the release offset must be rotated by
        # the candidate orientation, exactly as _place_final does. checking the
        # unrotated offset validates a pose the arm never actually goes to.
        off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (parcel.get_pose().p - ee[:3])
        for yaw in (0.0, np.pi, -np.pi / 2, np.pi / 2,
                    np.pi / 4, -np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4):
            R = t3d.euler.euler2mat(0, 0, yaw) @ Rp_inv
            q = t3d.quaternions.mat2quat(R).tolist()
            off = R @ off_local
            hover = [target_xy[0] - off[0], target_xy[1] - off[1],
                     max(ee[2], rest_z + 0.16), *q]
            final = [target_xy[0] - off[0], target_xy[1] - off[1],
                     rest_z - off[2], *q]
            if self._reachable(arm, hover) and self._reachable(arm, final):
                if handoff_check:
                    Rp = t3d.quaternions.mat2quat(R)
                    hp = np.array([target_xy[0], target_xy[1], rest_z])
                    if not self._left_grasp_ok(parcel, hp, Rp):
                        continue
                return q
        return None

    def _left_grasp_ok(self, parcel, pose_p, pose_q):
        ext = np.array(parcel.config["extents"], dtype=float)
        R = t3d.quaternions.quat2mat(pose_q)
        cols = [R[:, i] for i in range(3)]
        horiz = [i for i in range(3) if abs(cols[i][2]) < 0.35]
        if len(horiz) != 2:
            horiz = sorted(range(3), key=lambda i: abs(cols[i][2]))[:2]
        a, b = horiz
        span = a if ext[a] <= ext[b] else b
        span_dir = np.array(cols[span], dtype=float)
        span_dir[2] = 0.0
        span_dir /= np.linalg.norm(span_dir)
        new_x = np.array([0.0, 0.0, -1.0])
        cx, cy, cz = pose_p
        for sign in (-1.0, 1.0):
            new_y = sign * span_dir
            new_z = np.cross(new_x, new_y)
            q = t3d.quaternions.mat2quat(np.column_stack([new_x, new_y, new_z])).tolist()
            grasp = [float(cx), float(cy), float(cz + 0.12), *q]
            pre = [float(cx), float(cy), float(cz + 0.22), *q]
            if self._reachable("left", pre, tries=1) and self._reachable("left", grasp, tries=1):
                return True
        return False

    def _label_up_dot(self, parcel):
        R = t3d.quaternions.quat2mat(parcel.get_pose().q)
        return float(R[2, 2])

    @staticmethod
    def _half_height(parcel):
        ext = np.array(parcel.config["extents"], dtype=float)
        R = t3d.quaternions.quat2mat(parcel.get_pose().q)
        return 0.5 * float(np.abs(R[2, :]) @ ext)

    def _act(self, arm, pose):
        return Action(arm, "move", target_pose=pose)

    def _grip(self, arm, pos):
        return Action(arm, "open" if pos > 0.5 else "close", target_gripper_pos=pos)

    def _pair_exec(self, ra, la, tries=6):
        # execute right/left action slots simultaneously (None = arm idle);
        # paired moves run through together_move_to_pose like the real line
        n = max(len(ra), len(la))
        ra = list(ra) + [None] * (n - len(ra))
        la = list(la) + [None] * (n - len(la))
        for si, (r, l) in enumerate(zip(ra, la)):
            if r is None and l is None:
                continue
            if r is not None:
                self._fix_wrap("right")
            if l is not None:
                self._fix_wrap("left")
            for _ in range(tries):
                if self.move((ArmTag("right"), [r] if r is not None else []),
                             (ArmTag("left"), [l] if l is not None else [])):
                    break
                self.plan_success = True
            else:
                self.plan_success = False
                self._fail_stage = f"pair_exec_{si}"
                return False
            if (getattr(r, "action", None) == "move"
                    or getattr(l, "action", None) == "move"):
                # hold the planned final joint target at zero velocity while
                # settling: take_dense_action leaves the last path velocity as
                # the drive velocity target, and scene.step alone does not
                # refresh gravity-compensation qf, so the arm used to rest at a
                # config-dependent offset instead of the planned endpoint
                hold = {}
                if getattr(l, "action", None) == "move" and self._last_left_path:
                    hold["left"] = np.asarray(self._last_left_path["position"][-1], dtype=float)
                if getattr(r, "action", None) == "move" and self._last_right_path:
                    hold["right"] = np.asarray(self._last_right_path["position"][-1], dtype=float)
                for _si in range(60):
                    for _arm, _q in hold.items():
                        self.robot.set_arm_joints(_q, np.zeros_like(_q), _arm)
                    self.scene.step()
                    if _si % 10 == 9:
                        _ok = True
                        for _arm, _q in hold.items():
                            _qa = np.asarray(
                                (self.robot.get_left_arm_real_jointState()
                                 if _arm == "left"
                                 else self.robot.get_right_arm_real_jointState())[:len(_q)],
                                dtype=float)
                            if np.max(np.abs(_qa - _q)) > 0.015:
                                _ok = False
                        if _ok:
                            break
        if any(a is not None for a in ra):
            self._fix_wrap("right")
        if any(a is not None for a in la):
            self._fix_wrap("left")
        return True

    def _clear_pose(self, arm, dx, dz):
        # sideways retract so the other arm can descend into the same spot
        ee = self._ee_pos(arm)
        return [ee[0] + dx, ee[1], ee[2] + dz, *ee[3:].tolist()]

    def _ready_act(self, arm):
        pose = self._right_ready if arm == "right" else self._left_ready
        return None if pose is None else self._act(arm, pose)

    def play_once(self):
        self._script_running = True
        try:
            return self._play_once_impl()
        finally:
            self._script_running = False

    def _play_once_impl(self):
        # let the physics engine decide which parcels roll down and which hold
        for _ in range(150):
            self.scene.step()
        # ee z toward the arm base (-x): the +x variant makes curobo plan
        # unwrapped wrist joints beyond +/-pi
        q_td = t3d.quaternions.mat2quat(self._td_mat(np.pi)).tolist()
        rp = [*RIGHT_READY, *q_td]
        lp = [*LEFT_READY, *q_td]
        self._right_ready = rp if self._reachable(ARM_CHUTE, rp) else None
        self._left_ready = lp if self._reachable(ARM_BELT, lp) else None
        pending = None
        for i, c in enumerate(self.chute):
            parcel = c["parcel"]
            pid = self.parcel_ids[self.parcels.index(parcel)]
            if pending is None:
                fp = parcel.get_pose()
                settled_R = t3d.quaternions.quat2mat(fp.q)
                c["freeze_p"], c["freeze_q"] = fp.p, fp.q
                planned = self._plan_grasp(parcel, ARM_CHUTE, pre_dis=0.06)
                if planned is None:
                    print(f"[DIAG] pid{pid} right plan_grasp None plan_success={self.plan_success} "
                          f"p={np.round(parcel.get_pose().p, 4)}", flush=True)
                    self.plan_success = False
                    return self.info
                pre_pose, grasp_pose = planned
                ga = self._grasp_actions(ARM_CHUTE, pre_pose, grasp_pose)
                if not self._exec(ARM_CHUTE, ga[:2], tag="grasp_pre"):
                    return self.info
                # closed-loop centring in the EE frame: exec ends cm off nominal
                # and a world-z approximation drifts when the wrist is tilted
                gq_r = grasp_pose[3:]
                R_g = t3d.quaternions.quat2mat(gq_r)
                want_off = np.array([0.12, 0.0, 0.0])

                def centre():
                    for _ in range(12):
                        ee = self._ee_pos(ARM_CHUTE)
                        eep = sapien.Pose(np.array(ee[:3]), np.array(ee[3:]))
                        off = (eep.inv() * parcel.get_pose()).p
                        if np.all(np.abs(off - want_off) <= 0.008):
                            return
                        want = sapien.Pose(parcel.get_pose().p - R_g @ want_off, gq_r)
                        d = want.p - eep.p
                        if np.linalg.norm(d) > 0.06:
                            want = sapien.Pose(eep.p + 0.5 * d, want.q)
                        fp = [*want.p.tolist(), *want.q.tolist()]
                        if not self._reachable(ARM_CHUTE, fp, tries=4):
                            return
                        if not self._exec(ARM_CHUTE, [self._act(ARM_CHUTE, fp)], tag="grasp_fine"):
                            return

                attached = False
                for attempt in range(4):
                    centre()
                    gp = parcel.get_pose()
                    close_pose = [*(gp.p - R_g @ want_off).tolist(), *gq_r]
                    if not self._exec(ARM_CHUTE, [self._act(ARM_CHUTE, close_pose),
                                                  self._grip(ARM_CHUTE, 0.0)], tag="grasp_close"):
                        return self.info
                    ok, hit_f, hit_r = self._grip_contact_ok(parcel, ARM_CHUTE)
                    ee = self._ee_pos(ARM_CHUTE)
                    eep = sapien.Pose(np.array(ee[:3]), np.array(ee[3:]))
                    off = (eep.inv() * parcel.get_pose()).p
                    if ok and 0.09 <= off[0] <= 0.18 and abs(off[1]) <= 0.06 and abs(off[2]) <= 0.035:
                        self._attach(parcel, ARM_CHUTE)
                        attached = True
                        break
                    print(f"[grip] chute_grasp/right: retry {attempt} fingers={hit_f} off={np.round(off, 4)}")
                    if not self._exec(ARM_CHUTE, [self._grip(ARM_CHUTE, 0.6)], tag="grasp_reopen"):
                        return self.info
                if not attached:
                    self.plan_success = False
                    self._fail_stage = "grip_check_right_chute_grasp"
                    return self.info
                R_pg_right = t3d.quaternions.quat2mat(self._ee_pos(ARM_CHUTE)[3:]).T @ \
                    t3d.quaternions.quat2mat(parcel.get_pose().q)
                ee = self._ee_pos(ARM_CHUTE)
                up = [*(ee[:3] + np.array([0.0, 0.0, 0.12])).tolist(), *ee[3:]]
                if self._reachable(ARM_CHUTE, up, tries=4):
                    if not self._exec(ARM_CHUTE, self.move_by_displacement(ARM_CHUTE, z=0.12)[1], tag="lift"):
                        return self.info
                else:
                    # near wrist limits a 12cm rise is unplannable; pick the
                    # largest reachable rise instead of forcing the full climb
                    for dz in (0.10, 0.08, 0.06, 0.04, 0.02):
                        p = [*(ee[:3] + np.array([0.0, 0.0, dz])).tolist(), *ee[3:]]
                        if self._reachable(ARM_CHUTE, p, tries=2):
                            if not self._exec(ARM_CHUTE, self.move_by_displacement(ARM_CHUTE, z=dz)[1], tag="lift"):
                                return self.info
                            break
                    else:
                        return self.info
            else:
                # right arm already picked this parcel overlapped with the
                # previous left-arm belt carry
                parcel, c, pid, settled_R, R_pg_right = pending
                pending = None
            if not self.plan_success:
                return self.info
            spec = self._specs[self.parcels.index(parcel)]
            if settled_R[2, 2] > 0.9 or (not self.REQUIRE_LABEL_UP and settled_R[2, 2] < -0.9):
                print(f"[DIAG] pid{pid} BRANCH up zcol={np.round(settled_R[2, :], 3)}", flush=True)
            else:
                print(f"[DIAG] pid{pid} BRANCH flip zcol={np.round(settled_R[2, :], 3)}", flush=True)

            # a parcel standing on its edge can only be released side-on after a
            # top-down chute grasp: the lower finger ends up under the parcel and
            # the wrist stalls against the table. flip those in the air instead
            if settled_R[2, 2] > 0.9 or (not self.REQUIRE_LABEL_UP and settled_R[2, 2] < -0.9):
                # label already up: table relay. right opens and clears
                # sideways while left descends onto the parcel
                handoff = np.array(HANDOFF_XY)
                if self.REQUIRE_LABEL_UP:
                    rest_z = TABLE_TOP + spec["H"] / 2 + 0.004
                    orient = self._label_up_orient(parcel, ARM_CHUTE, handoff, rest_z, R_pg_right,
                                                   handoff_check=True)
                    if orient is None:
                        print(f"[DIAG] pid{pid} up right orient None p={np.round(parcel.get_pose().p, 4)} "
                              f"Rpg={np.round(R_pg_right, 4)}", flush=True)
                        self.plan_success = False
                        return self.info
                else:
                    rest_z = TABLE_TOP + spec["H"] / 2 + 0.004
                    down = settled_R[2, 2] < 0
                    orient = self._label_up_orient(parcel, ARM_CHUTE, handoff, rest_z, R_pg_right,
                                                   handoff_check=True, label_down=down)
                    if orient is None:
                        orient = self._label_up_orient(parcel, ARM_CHUTE, handoff, rest_z, R_pg_right,
                                                       handoff_check=True, label_down=not down)
                    if orient is None:
                        self.plan_success = False
                        return self.info
                # a parcel picked off its edge is released side-on: the lower
                # finger sits at parcel-bottom height and would poke into the
                # table, stalling the wrist cm short with the parcel tilted.
                # keep the wrist clear and let the parcel drop the last cm flat
                ee = self._ee_pos(ARM_CHUTE)
                off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (parcel.get_pose().p - ee[:3])
                off_z = float((t3d.quaternions.quat2mat(orient) @ off_local)[2])
                if off_z > -0.06:
                    rest_z = TABLE_TOP + 0.09 - off_z
                if not self._exec(ARM_CHUTE, self._place_hover(parcel, ARM_CHUTE, handoff, rest_z, orient),
                                  tag="place_hover"):
                    # a failed hover waypoint is recoverable: the closed-loop
                    # release below still lands the parcel flat on the spot
                    self.plan_success = True
                acts = self._place_final(parcel, ARM_CHUTE, handoff, rest_z, orient)
                if self.SERIAL_REPEAT:
                    # the exec ends cm/deg off nominal; releasing there drops the
                    # parcel onto an edge or beside the handoff spot, so re-aim
                    # while still carrying until it sits exactly on the target
                    for _ in range(6):
                        if not self._exec(ARM_CHUTE, acts[:1], tag="place_final"):
                            return self.info
                        rp = np.asarray(parcel.get_pose().p, dtype=float)
                        level = abs(t3d.quaternions.quat2mat(parcel.get_pose().q)[2, 2])
                        if (np.linalg.norm(rp[:2] - handoff) < 0.004
                                and abs(rp[2] - rest_z) < 0.004 and level > 0.999):
                            break
                        acts = self._place_final(parcel, ARM_CHUTE, handoff, rest_z, orient)
                        ee = self._ee_pos(ARM_CHUTE)
                        d = np.asarray(acts[0].target_pose[:3], dtype=float) - ee[:3]
                        if np.linalg.norm(d) > 0.06:
                            aim = [float(v) for v in ee[:3] + 0.5 * d]
                            acts[0] = self._act(ARM_CHUTE, aim + list(acts[0].target_pose[3:]))
                        if not self._reachable(ARM_CHUTE, acts[0].target_pose, tries=2):
                            break
                    if not self._exec(ARM_CHUTE, acts[1:], tag="place_open"):
                        return self.info
                    self._detach(parcel)
                    # the carry binding pins the pose every step but never damps
                    # the body, so contact impulses pile up into spin while the
                    # parcel looks perfectly still. clearing only the linear
                    # part lets that spin regenerate ~2m/s through table contact
                    # and catapult the parcel during settle.
                    body = self._body(parcel)
                    if body is not None:
                        body.set_linear_velocity([0.0, 0.0, 0.0])
                        body.set_angular_velocity([0.0, 0.0, 0.0])
                    for k in range(240):
                        self.scene.step()
                        if k < 60 or body is None:
                            continue
                        v = np.asarray(body.get_linear_velocity(), dtype=float)
                        w = np.asarray(body.get_angular_velocity(), dtype=float)
                        if np.linalg.norm(v) < 0.02 and np.linalg.norm(w) < 0.3:
                            break
                else:
                    self._exec(ARM_CHUTE, acts[:1], tag="place_final")
                    self._detach(parcel)
                if self.SERIAL_REPEAT:
                    # an airborne or edge-balanced pose would stay frozen for the
                    # whole relay wait, reading as a parcel hanging in mid-air
                    rp = np.asarray(parcel.get_pose().p, dtype=float)
                    flat = abs(t3d.quaternions.quat2mat(parcel.get_pose().q)[2, 2]) > 0.99
                    seated = abs(rp[2] - TABLE_TOP - self._half_height(parcel)) < 0.006
                    on_spot = np.linalg.norm(rp[:2] - handoff) < 0.03
                    if not (flat and seated and on_spot):
                        print(f"[coop] parcel{pid}: table rest invalid flat={flat} seated={seated} "
                              f"on_spot={on_spot} p={np.round(rp, 4)}")
                        self.plan_success = False
                        self._fail_stage = "table_rest_invalid"
                        return self.info
                c["rest"], c["rest_q"] = parcel.get_pose().p, parcel.get_pose().q
                self.rest_held.append(parcel)
                clear_r = self._clear_pose(ARM_CHUTE, 0.18, 0.06)
                ok_clear = self._reachable(ARM_CHUTE, clear_r)
                # curobo 把另一臂的当前位姿当障碍：右臂还压在包裹正上方时，
                # 左臂竖直下抓同一柱体必然无解，所以先撤离再规划左臂
                ra = [self._grip(ARM_CHUTE, 0.6),
                      self._act(ARM_CHUTE, clear_r) if ok_clear
                      else self.move_by_displacement(ARM_CHUTE, z=0.12)[1][0],
                      self._ready_act(ARM_CHUTE)]
                if not self._exec(ARM_CHUTE, ra, tag="relay_clear"):
                    return self.info
                planned_l = self._plan_grasp(parcel, ARM_BELT)
                if planned_l is None:
                    print(f"[DIAG] pid{pid} up left plan_grasp None plan_success={self.plan_success} "
                          f"p={np.round(parcel.get_pose().p, 4)}", flush=True)
                    self.plan_success = False
                    return self.info
                pre_l, grasp_l = planned_l
                # closed-loop centring, same as the air handoff: the exec ends
                # cm off nominal, and an off-centre top-down close only brushes
                # the parcel yet still passes the contact check -> fake grasp
                gq_l = grasp_l[3:]
                x_ax = t3d.quaternions.quat2mat(gq_l)[:, 0]
                if not self._exec(ARM_BELT, [self._act(ARM_BELT, pre_l)], tag="relay_pre"):
                    return self.info
                for _ in range(8):
                    ee = self._ee_pos(ARM_BELT)
                    eep = sapien.Pose(np.array(ee[:3]), np.array(ee[3:]))
                    off = (eep.inv() * parcel.get_pose()).p
                    if abs(off[0] - 0.22) <= 0.008 and abs(off[1]) <= 0.008 and abs(off[2]) <= 0.008:
                        break
                    # top-down: ee x points along world -z, so the re-aim offset
                    # is world +z, NOT the parcel-frame z the air branch uses
                    want = sapien.Pose(parcel.get_pose().p + np.array([0.0, 0.0, 0.22]), gq_l)
                    d = want.p - eep.p
                    if np.linalg.norm(d) > 0.06:
                        want = sapien.Pose(eep.p + 0.5 * d, want.q)
                    fp = [*want.p.tolist(), *want.q.tolist()]
                    if not self._reachable(ARM_BELT, fp, tries=2):
                        break
                    if not self._exec(ARM_BELT, [self._act(ARM_BELT, fp)], tag="relay_pre_fine"):
                        return self.info
                pp = parcel.get_pose()
                grasp_l = [*(pp.p - 0.12 * x_ax), *gq_l]
                if not self._reachable(ARM_BELT, grasp_l, tries=2):
                    self.plan_success = False
                    self._fail_stage = "relay_left_reach"
                    return self.info
                if not self._exec(ARM_BELT, [self._act(ARM_BELT, grasp_l)], tag="relay_grasp"):
                    return self.info
                for _ in range(2):
                    ee = self._ee_pos(ARM_BELT)
                    eep = sapien.Pose(np.array(ee[:3]), np.array(ee[3:]))
                    off = (eep.inv() * parcel.get_pose()).p
                    if abs(off[0] - 0.12) <= 0.008 and abs(off[1]) <= 0.008 and abs(off[2]) <= 0.008:
                        break
                    want = sapien.Pose(parcel.get_pose().p + np.array([0.0, 0.0, 0.12]), gq_l)
                    d = want.p - eep.p
                    if np.linalg.norm(d) > 0.06:
                        want = sapien.Pose(eep.p + 0.5 * d, want.q)
                    fp = [*want.p.tolist(), *want.q.tolist()]
                    if not self._reachable(ARM_BELT, fp, tries=2):
                        break
                    if not self._exec(ARM_BELT, [self._act(ARM_BELT, fp)], tag="relay_fine"):
                        return self.info
                if not self._exec(ARM_BELT, [self._grip(ARM_BELT, 0.0)], tag="relay_close"):
                    return self.info
                if self._right_ready is None:
                    self._exec(ARM_CHUTE, self.back_to_origin(ARM_CHUTE)[1])
                if not self.plan_success:
                    return self.info
                if not self._attach_checked(parcel, ARM_BELT, tag="table_relay"):
                    return self.info
                R_pg_left = t3d.quaternions.quat2mat(self._ee_pos(ARM_BELT)[3:]).T @ \
                    t3d.quaternions.quat2mat(parcel.get_pose().q)
                pre_carry = [self.move_by_displacement(ARM_BELT, z=0.12)[1][0]]
            else:
                # label down: right stands the parcel on its side at the table
                # relay point (label toward the left arm) and keeps holding;
                # left top-down grasps it, then right lifts/opens/clears and
                # left lays it flat on the belt -- serial right-place/left-take,
                # no mid-air hand-to-hand transfer
                stand = self._stand_relay_plan(parcel, R_pg_right)
                if stand is None:
                    print(f"[coop] parcel{pid}: stand relay plan unreachable "
                          f"settled_z={np.round(settled_R[2, :], 3)}")
                    self.plan_success = False
                    self._fail_stage = "coop_stand_plan"
                    return self.info
                q_r, rest_z, v_stand, hc = stand
                handoff = np.array(HANDOFF_XY)
                ee = self._ee_pos(ARM_CHUTE)
                off_local = t3d.quaternions.quat2mat(ee[3:]).T @ (parcel.get_pose().p - ee[:3])
                off = t3d.quaternions.quat2mat(q_r) @ off_local
                hover_pose = [handoff[0] - off[0], handoff[1] - off[1],
                              rest_z + hc, *q_r]
                if not self._exec(ARM_CHUTE, [self._act(ARM_CHUTE, hover_pose)],
                                  tag="stand_hover"):
                    return self.info
                acts = self._place_final(parcel, ARM_CHUTE, handoff, rest_z, q_r)
                for _ in range(6):
                    if not self._exec(ARM_CHUTE, acts[:1], tag="stand_final"):
                        return self.info
                    rp = np.asarray(parcel.get_pose().p, dtype=float)
                    R = t3d.quaternions.quat2mat(parcel.get_pose().q)
                    if (np.linalg.norm(rp[:2] - handoff) < 0.004
                            and abs(rp[2] - rest_z) < 0.004 and abs(R[2, v_stand]) > 0.999):
                        break
                    acts = self._place_final(parcel, ARM_CHUTE, handoff, rest_z, q_r)
                    ee = self._ee_pos(ARM_CHUTE)
                    d = np.asarray(acts[0].target_pose[:3], dtype=float) - ee[:3]
                    if np.linalg.norm(d) > 0.06:
                        aim = [float(v) for v in ee[:3] + 0.5 * d]
                        acts[0] = self._act(ARM_CHUTE, aim + list(acts[0].target_pose[3:]))
                    if not self._reachable(ARM_CHUTE, acts[0].target_pose, tries=2):
                        break
                # right keeps holding the standing parcel (a free-resting
                # standing parcel tips: footprint always includes the thin
                # label-normal axis); left takes it over from above
                c["rest"], c["rest_q"] = parcel.get_pose().p, parcel.get_pose().q
                self.rest_held.append(parcel)
                # left: top-down grasp of the standing parcel, centred on it;
                # arm-arm collisions are disabled for the handoff window so
                # the descending fingers can occupy the same volume as the
                # still-holding right gripper (planner world has only table)
                planned_l = self._plan_grasp(parcel, ARM_BELT, pre_dis=0.06)
                if planned_l is None:
                    print(f"[DIAG] pid{pid} flip pre plan_grasp None plan_success={self.plan_success} "
                          f"p={np.round(parcel.get_pose().p, 4)}", flush=True)
                    self.plan_success = False
                    return self.info
                pre_l, grasp_l = planned_l
                gq_l = grasp_l[3:]
                x_ax = t3d.quaternions.quat2mat(gq_l)[:, 0]
                pp = parcel.get_pose()
                grasp_l = [*(pp.p - 0.12 * x_ax), *gq_l]
                print(f"[DIAG] pid{pid} flip v={v_stand} rest_z={rest_z:.4f} hc={hc} "
                      f"pp={np.round(pp.p, 4)} gq={np.round(gq_l, 4)} "
                      f"grasp={np.round(grasp_l[:3], 4)}", flush=True)
                self._set_cross_arm_collision(False)
                if not self._exec(ARM_BELT, [self._act(ARM_BELT, grasp_l)], tag="stand_grasp"):
                    self._set_cross_arm_collision(True)
                    return self.info
                for _ in range(2):
                    ee = self._ee_pos(ARM_BELT)
                    want = parcel.get_pose().p + np.array([0.0, 0.0, 0.12])
                    d = want - np.array(ee[:3])
                    if np.linalg.norm(d) <= 0.008:
                        break
                    if np.linalg.norm(d) > 0.06:
                        want = np.array(ee[:3]) + 0.5 * d
                    fp = [*want.tolist(), *gq_l]
                    if not self._reachable(ARM_BELT, fp, tries=2):
                        break
                    if not self._exec(ARM_BELT, [self._act(ARM_BELT, fp)], tag="stand_fine"):
                        self._set_cross_arm_collision(True)
                        return self.info
                if not self._exec(ARM_BELT, [self._grip(ARM_BELT, 0.0)], tag="stand_close"):
                    self._set_cross_arm_collision(True)
                    return self.info
                if not self._attach_checked(parcel, ARM_BELT, tag="table_relay"):
                    self._set_cross_arm_collision(True)
                    return self.info
                ee_d = self._ee_pos(ARM_BELT)
                eep_d = sapien.Pose(np.array(ee_d[:3]), np.array(ee_d[3:]))
                off_d = (eep_d.inv() * parcel.get_pose()).p
                print(f"[DIAG] pid{pid} flip attach ee={np.round(ee_d[:3], 4)} "
                      f"off={np.round(off_d, 4)} qerr={np.round(ee_d[3:], 4)}", flush=True)
                R_pg_left = t3d.quaternions.quat2mat(self._ee_pos(ARM_BELT)[3:]).T @ \
                    t3d.quaternions.quat2mat(parcel.get_pose().q)
                # left must rotate this gripped-vertical parcel 90 deg to lay it
                # flat; while carried kinematically the collision shape would
                # rub against the closed fingers and stall the wrist servo far
                # short of the planned orientation, so turn its collisions off
                # until the release pose is reached (restored at _detach above)
                self._set_parcel_collision(parcel, False)
                # left owns the parcel now: right lifts so the vertical lower
                # pad cannot open into the table, then opens and clears
                self._detach(parcel, ARM_CHUTE)
                ee = self._ee_pos(ARM_CHUTE)
                lift_r = [float(ee[0]), float(ee[1]), float(ee[2] + 0.06),
                          *ee[3:].tolist()]
                clear_r = self._clear_pose(ARM_CHUTE, 0.18, 0.10)
                ok_clear = self._reachable(ARM_CHUTE, clear_r)
                ra = [self._act(ARM_CHUTE, lift_r)
                      if self._reachable(ARM_CHUTE, lift_r)
                      else self.move_by_displacement(ARM_CHUTE, z=0.06)[1][0],
                      self._grip(ARM_CHUTE, 1.0),
                      self._act(ARM_CHUTE, clear_r) if ok_clear
                      else self.move_by_displacement(ARM_CHUTE, z=0.12)[1][0],
                      self._ready_act(ARM_CHUTE)]
                if not self._exec(ARM_CHUTE, ra, tag="stand_clear"):
                    self._set_cross_arm_collision(True)
                    return self.info
                self._set_cross_arm_collision(True)
                if not self.plan_success:
                    return self.info
                pc = self.move_by_displacement(ARM_BELT, z=0.12)[1][0]
                # left ee may already sit near its workspace ceiling after the
                # stand takeover; cap the carry lift so the paired move plans
                pc.target_pose[2] = min(pc.target_pose[2], 1.00)
                pre_carry = [pc]

            # left carries onto the conveyor lane, label up, while the right
            # arm already picks the next parcel (real-line pipelining)
            lane = self._lane_xy(pid, i)
            belt_z = self.belt_top + self._half_height(parcel) + 0.004
            orient = None
            if self.REQUIRE_LABEL_UP:
                orient = self._label_up_orient(parcel, ARM_BELT, lane, belt_z, R_pg_left)
                if orient is None:
                    ee_d = self._ee_pos(ARM_BELT)
                    print(f"[coop] parcel{pid}: left release orient unreachable "
                          f"ee={np.round(ee_d[:3], 4)} Rpg={np.round(R_pg_left, 4)} "
                          f"lane={lane} belt_z={belt_z:.4f} pp={np.round(parcel.get_pose().p, 4)}",
                          flush=True)
                    self.plan_success = False
                    self._fail_stage = "coop_release_orient"
                    return self.info
            hover_l = self._place_hover(parcel, ARM_BELT, lane, belt_z, orient)[0]
            ra = []
            nxt = None if self.SERIAL_REPEAT else (
                self.chute[i + 1] if i + 1 < len(self.chute) else None)
            nparcel = None
            if nxt is not None:
                nparcel = nxt["parcel"]
                fpn = nparcel.get_pose()
                nR = t3d.quaternions.quat2mat(fpn.q)
                nxt["freeze_p"], nxt["freeze_q"] = fpn.p, fpn.q
                planned_n = self._plan_grasp(nparcel, ARM_CHUTE, pre_dis=0.06)
                if planned_n is None:
                    self.plan_success = False
                    return self.info
                pre_n, grasp_n = planned_n
                ra = [self._act(ARM_CHUTE, pre_n), self._act(ARM_CHUTE, grasp_n),
                      self._grip(ARM_CHUTE, 0.0),
                      self.move_by_displacement(ARM_CHUTE, z=0.12)[1][0]]
            if not self._pair_exec(ra[:1], pre_carry):
                return self.info
            if not self._pair_exec(ra[1:2], [hover_l]):
                return self.info
            # horizontal (flip-branch) releases put the lower finger at
            # parcel-bottom height: descend to belt height and it physically
            # jams on the rails/belt (planner world has no conveyor), leaving
            # the arm ~10cm short with huge joint tracking error. keep the ee
            # above the rails and let the flat parcel drop the last cm.
            min_ee_z = self.belt_top + 0.14

            def _lift_release(acts_):
                tp = acts_[0].target_pose
                if tp[2] < min_ee_z:
                    acts_[0] = self._act(ARM_BELT, [tp[0], tp[1], min_ee_z, *tp[3:]])
                return acts_

            acts = _lift_release(self._place_final(parcel, ARM_BELT, lane, belt_z, orient))
            for _k in range(6):
                if not self._pair_exec(ra[2:3] if _k == 0 else [], acts[:1]):
                    return self.info
                pp = parcel.get_pose()
                Rp = t3d.quaternions.quat2mat(pp.q)
                if (np.linalg.norm(pp.p[:2] - lane) < 0.006
                        and (abs(pp.p[2] - belt_z) < 0.008 or pp.p[2] > belt_z + 0.03)
                        and Rp[2, 2] > 0.998):
                    break
                acts = _lift_release(self._place_final(parcel, ARM_BELT, lane, belt_z, orient))
                ee = self._ee_pos(ARM_BELT)
                d = np.asarray(acts[0].target_pose[:3], dtype=float) - ee[:3]
                if np.linalg.norm(d) > 0.06:
                    aim = [float(v) for v in ee[:3] + 0.5 * d]
                    acts[0] = self._act(ARM_BELT, aim + list(acts[0].target_pose[3:]))
                if not self._reachable(ARM_BELT, acts[0].target_pose, tries=2):
                    break
            if nparcel is not None:
                if not self._attach_checked(nparcel, ARM_CHUTE, tag="next_chute_grasp"):
                    return self.info
                R_pg_n = t3d.quaternions.quat2mat(self._ee_pos(ARM_CHUTE)[3:]).T @ \
                    t3d.quaternions.quat2mat(nparcel.get_pose().q)
                npid = self.parcel_ids[self.parcels.index(nparcel)]
                pending = (nparcel, nxt, npid, nR, R_pg_n)
            self._detach(parcel)
            self._set_parcel_collision(parcel, True)
            self.label_up[parcel] = (not self.REQUIRE_LABEL_UP) or self._label_up_dot(parcel) > 0.9
            bb = self._body(parcel)
            if bb is not None:
                bb.set_linear_velocity([0, 0, 0])
                bb.set_angular_velocity([0, 0, 0])
            self.on_belt.append(parcel)
            tail = acts[1:] + [self.move_by_displacement(ARM_BELT, z=0.12)[1][0],
                               self._ready_act(ARM_BELT)]
            if not self._pair_exec(ra[3:], tail):
                return self.info
            if self._left_ready is None:
                self._exec(ARM_BELT, self.back_to_origin(ARM_BELT)[1])
            if not self.plan_success:
                return self.info

        # let the belt carry everything down the long line before reporting
        for _ in range(250 * 5):
            self.scene.step()
        self._demo_done = True

        info = {k: f"parcel_multi/base{self.parcel_ids[i]}"
                for i, k in enumerate(["{A}", "{B}", "{C}"][:len(self.parcels)])}
        info["{D}"] = "conveyor/base0"
        self.info["info"] = info
        return self.info

    def check_success(self):
        # scripted collection only passes after the full demo ran; policy
        # rollouts are judged live from parcel pose instead
        if not self._demo_done and not self._is_test:
            return False
        for i, parcel in enumerate(self.parcels):
            p = parcel.get_pose().p
            carried = p[0] < BELT_PLACE_X - 0.18
            fell = p[2] < TABLE_TOP - 0.05
            if self._is_test:
                label_ok = (not self.REQUIRE_LABEL_UP) or self._label_up_dot(parcel) > 0.9
            else:
                label_ok = self.label_up.get(parcel, False)
            ok = (carried or fell) and label_ok
            if not ok:
                return False
        return True
