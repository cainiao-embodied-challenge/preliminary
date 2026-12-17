import os

from .sort_goods_into_crate import sort_goods_into_crate
from ._base_task import _aabb_lo_hi
from .utils import *
import sapien
import numpy as np
import transforms3d as t3d


class crate_transfer_by_instruction(sort_goods_into_crate):
    """Two identical partition-less crates stood lengthwise (long axis along Y) and spaced apart at
    x=+/-0.35, leaving a wide open table strip between them. The scene target is fixed: the left
    crate always holds 1 red can (plus 3 other differently coloured goods) and the right crate
    starts empty; only that 1 red can is moved across, leaving the rest in place (the colour and
    count are fixed, not arbitrary). Neither shoulder reaches the far crate, so each transfer is a
    table relay: the left arm stands the good on the open table at the midline and the right arm
    picks it up from there into the target crate."""

    # goods stand on the src floor at spawn and on the dst floor after the relay
    PEN_SOFT = {"src_floor": 0.004, "dst_floor": 0.004}

    SRC_CENTER = (-0.35, -0.12)
    DST_CENTER = (0.35, -0.12)
    # crates rotated 90 deg: half extents swap to (0.130, 0.230); goods sit in a 2x2 grid and the
    # yaw-90 spawn keeps the X-spreading fingers clear of the narrow X columns
    SRC_SLOT_X = (-0.055, 0.055)
    DST_SLOT_X = (-0.055, 0.055)
    SRC_SLOT_Y = (-0.08, 0.08)
    DST_SLOT_Y = (-0.02,)
    # yaw 90 puts the top-grasp closing axis on world Y (the long crate axis), so the fingers never
    # reach the neighbouring X column; rows along Y are spaced 0.16 m apart
    SPAWN_YAW = np.pi / 2
    # open-table relay spot at the midline, ~0.18 m clear of each crate's inner wall
    RELAY_XY = (0.0, -0.22)
    LIFT_DZ = 0.12
    RELAY_LIFT = 0.10
    PLACE_PRE = 0.10
    STAY_TOL = 0.03
    C_MOVE = [1, 1, 1, 0, 0, 0]
    C_TURN = [0, 0, 0, 1, 1, 1]

    @property
    def rot_half(self):
        return (self.crate_half[1], self.crate_half[0])

    def _build_crate(self):
        for tag, (cx, cy) in (("src", self.SRC_CENTER), ("dst", self.DST_CENTER)):
            hx, hy = self.rot_half
            wz = self.table_top + self.CRATE_H / 2
            walls = [
                ((cx, cy - hy + self.WALL_T / 2), (hx, self.WALL_T / 2)),
                ((cx, cy + hy - self.WALL_T / 2), (hx, self.WALL_T / 2)),
                ((cx - hx + self.WALL_T / 2, cy), (self.WALL_T / 2, hy - self.WALL_T)),
                ((cx + hx - self.WALL_T / 2, cy), (self.WALL_T / 2, hy - self.WALL_T)),
            ]
            for i, ((px, py), (ax, ay)) in enumerate(walls):
                create_box(self,
                           pose=sapien.Pose([px, py, wz]),
                           half_size=[ax, ay, self.CRATE_H / 2],
                           color=self.WHITE,
                           is_static=True,
                           name=f"{tag}_wall{i}")
                self.pen_statics.append((f"{tag}_wall{i}",
                                         *_aabb_lo_hi([px, py, wz], np.eye(3),
                                                      [ax, ay, self.CRATE_H / 2])))
            create_box(self,
                       pose=sapien.Pose([cx, cy, self.table_top + self.FLOOR_T / 2]),
                       half_size=[hx - self.WALL_T, hy - self.WALL_T, self.FLOOR_T / 2],
                       color=self.WHITE,
                       is_static=True,
                       name=f"{tag}_floor")
            self.pen_statics.append((f"{tag}_floor",
                                     *_aabb_lo_hi([cx, cy, self.table_top + self.FLOOR_T / 2],
                                                  np.eye(3),
                                                  [hx - self.WALL_T, hy - self.WALL_T,
                                                   self.FLOOR_T / 2])))

    def load_actors(self):
        self._crate_dims()
        self._build_crate()

        kinds = list(self.GOODS)
        np.random.shuffle(kinds)
        # one colour may appear twice; the instruction names a single colour and every good of
        # that colour is transferred, so the pick count is 1 or 2 (episode 0 always shows a pair)
        # COLLECT_FIXED_KIND / COLLECT_SINGLE_TARGET: 定向补采开关，固定目标颜色并强制只生成 1 件目标
        fixed_kind = os.environ.get("COLLECT_FIXED_KIND")
        single_target = bool(os.environ.get("COLLECT_SINGLE_TARGET"))
        # 复用旧集重编号后重放时，用 REPLAY_ORIG_EP_NUM 恢复原 ep_num，保证随机分支与录制时一致
        ep_branch = int(os.environ.get("REPLAY_ORIG_EP_NUM", self.ep_num))
        if not single_target and (ep_branch == 0 or np.random.rand() < 0.5):
            target = fixed_kind if fixed_kind in kinds else kinds[0]
            others = [k for k in kinds if k != target]
            spawn_kinds = [target, target, others[0], others[1]]
        else:
            spawn_kinds = kinds
            target = fixed_kind if fixed_kind in kinds else kinds[int(np.random.randint(len(kinds)))]
        np.random.shuffle(spawn_kinds)
        slots = [(sx, sy) for sx in self.SRC_SLOT_X for sy in self.SRC_SLOT_Y]
        self.goods = []
        for i, (kind, (sx, sy)) in enumerate(zip(spawn_kinds, slots)):
            pos = [self.SRC_CENTER[0] + sx, self.SRC_CENTER[1] + sy,
                   self.floor_top + self.GOODS[kind]["half"][2]]
            actor = create_actor(self,
                                 pose=sapien.Pose(pos, t3d.euler.euler2quat(0, 0, self.SPAWN_YAW)),
                                 modelname=kind, convex=True, model_id=0)
            actor.set_mass(0.05)
            actor.set_name(f"{kind}_{i}")
            self.goods.append(dict(kind=kind, actor=actor, spawn=np.array(pos), picked=False))
            self.add_prohibit_area(actor, padding=0.05)

        self.pick_list = [g for g in self.goods if g["kind"] == target]
        for g in self.pick_list:
            g["picked"] = True
        for i, g in enumerate(self.pick_list):
            g["crate_xy"] = np.array([self.DST_CENTER[0] + self.DST_SLOT_X[i],
                                      self.DST_CENTER[1] + self.DST_SLOT_Y[0]])

    def _carry_pose(self, arm_tag: ArmTag, good, xyz):
        """Solve the frozen ee<-good transform for a pure translation of the held good."""
        ee = self.get_arm_pose(arm_tag)
        t_ee = t3d.affines.compose(ee[:3], t3d.quaternions.quat2mat(ee[3:]), [1, 1, 1])
        t_now = good["actor"].get_pose().to_transformation_matrix()
        t_obj = np.eye(4)
        t_obj[:3, :3] = t_now[:3, :3]
        t_obj[:3, 3] = xyz
        t_place = t_obj @ np.linalg.inv(t_now) @ t_ee
        return t_place[:3, 3].tolist() + t3d.quaternions.mat2quat(t_place[:3, :3]).tolist()

    def _wp(self, arm_tag: ArmTag, x=0.0, y=0.0, z=0.0):
        pose = list(self.get_arm_pose(arm_tag))
        pose[0] += x
        pose[1] += y
        pose[2] += z
        return arm_tag, [Action(arm_tag, "move", target_pose=pose, constraint_pose=self.C_MOVE)]

    def _goto(self, arm_tag: ArmTag, x=None, y=None, z=None):
        pose = list(self.get_arm_pose(arm_tag))
        for i, v in enumerate((x, y, z)):
            if v is not None:
                pose[i] = v
        return arm_tag, [Action(arm_tag, "move", target_pose=pose, constraint_pose=self.C_MOVE)]

    def _relay_place(self, good, arm_tag: ArmTag):
        rx, ry = self.RELAY_XY
        return self.place_actor(good["actor"],
                                arm_tag=arm_tag,
                                target_pose=[rx, ry, self.table_top, 1, 0, 0, 0],
                                functional_point_id=0,
                                constrain="free",
                                pre_dis=0.06)

    def _stand_place(self, good, arm_tag: ArmTag):
        zx, zy = good["crate_xy"]
        return self.place_actor(good["actor"],
                                arm_tag=arm_tag,
                                target_pose=[zx, zy, self.floor_top, 1, 0, 0, 0],
                                functional_point_id=0,
                                constrain="free",
                                pre_dis=self.PLACE_PRE)

    def play_once(self):
        left, right = ArmTag("left"), ArmTag("right")
        g1 = self.pick_list[0]
        if self.failure_mode:
            self.move(self.grasp_actor(g1["actor"], arm_tag=left, pre_grasp_dis=0.06, contact_point_id=0))
            self._fail_release([left])
            self.info["info"] = {"{A}": f"{g1['kind']}_q{len(self.pick_list)}/base0"}
            self.info["outcome"] = "failure"
            return self.info
        # left arm relays the first good onto the open table
        self.move(self.grasp_actor(g1["actor"], arm_tag=left, pre_grasp_dis=0.06, contact_point_id=0))
        self.move(self._wp(left, z=self.LIFT_DZ))
        self.move(self._goto(left, x=self.RELAY_XY[0], y=self.RELAY_XY[1]))
        self.move(self._relay_place(g1, left))
        self.move(self._wp(left, z=0.15))
        self.move(self.back_to_origin(left))
        self.move(self.grasp_actor(g1["actor"], arm_tag=right, pre_grasp_dis=0.10, contact_point_id=0))
        self.move(self._wp(right, z=self.RELAY_LIFT))

        if len(self.pick_list) == 2:
            g2 = self.pick_list[1]
            # right stands the first good in the target crate while the left arm already grasps
            # the second good from the source crate, keeping both arms busy
            self.move(self._stand_place(g1, right),
                      self.grasp_actor(g2["actor"], arm_tag=left, pre_grasp_dis=0.06, contact_point_id=0))
            self.move(self._wp(right, z=self.LIFT_DZ), self._wp(left, z=self.LIFT_DZ))
            self.move(self._goto(left, x=self.RELAY_XY[0], y=self.RELAY_XY[1]))
            self.move(self._relay_place(g2, left))
            self.move(self._wp(left, z=0.15))
            self.move(self._goto(right, x=self.RELAY_XY[0], y=self.RELAY_XY[1]),
                      self.back_to_origin(left))
            self.move(self.grasp_actor(g2["actor"], arm_tag=right, pre_grasp_dis=0.10, contact_point_id=0))
            self.move(self._wp(right, z=self.RELAY_LIFT))
            self.move(self._stand_place(g2, right))
        else:
            self.move(self._stand_place(g1, right))
        self.move(self._wp(right, z=self.LIFT_DZ))
        self.move(self.back_to_origin(right))

        kind = self.pick_list[0]["kind"]
        self.info["info"] = {"{A}": f"{kind}_q{len(self.pick_list)}/base0"}
        return self.info

    def check_success(self):
        if not self.penetration_ok():
            return False
        for g in self.goods:
            pose = g["actor"].get_pose()
            if not g["picked"]:
                if np.linalg.norm(pose.p - g["spawn"]) > self.STAY_TOL:
                    return False
                continue
            cx, cy = self.DST_CENTER
            hx, hy = self.rot_half
            ext = np.abs(t3d.quaternions.quat2mat(pose.q)) @ np.array(self.GOODS[g["kind"]]["half"])
            if abs(pose.p[0] - cx) + ext[0] > hx - self.WALL_T - 0.002:
                return False
            if abs(pose.p[1] - cy) + ext[1] > hy - self.WALL_T - 0.002:
                return False
            rest = self.floor_top + self.GOODS[g["kind"]]["half"][2]
            if not rest - 0.015 < pose.p[2] < rest + 0.02:
                return False
        return self.is_left_gripper_open() and self.is_right_gripper_open()