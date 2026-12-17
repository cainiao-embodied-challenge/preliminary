from .sort_goods_into_crate import sort_goods_into_crate
from ._base_task import _aabb_lo_hi
from .utils import *
import sapien
import numpy as np
import transforms3d as t3d


class sort_goods_from_shelf_into_crate(sort_goods_into_crate):
    """Dual-arm shelf picking: four goods, fixed as a red can, a yellow cylinder, a blue box and a
    green box (one of each, not arbitrary), sit on a two-tier open shelf, get side-grasped, then
    the wrist pitches 90 deg so each good hangs flat under the gripper and is lowered into its
    matching-colour zone."""

    # goods rest directly on the shelf boards at spawn and on the zone floors after placement
    PEN_SOFT = {"crate_floor": 0.004, "shelf_board": 0.004}

    SHELF_X_HALF = 0.36
    SHELF_Y = (-0.035, 0.085)
    BACK_Y = (0.085, 0.105)
    BOARD_T = 0.02
    POST = 0.02
    POST_X = 0.35
    POST_Y = (-0.025, 0.075)
    SHELF_H = 0.42
    TIER_GAP = 0.16
    BOARD_GRAY = (0.75, 0.75, 0.73)
    FRAME_GRAY = (0.25, 0.25, 0.27)

    SLOT_X = {"inner": 0.13, "outer": 0.22}
    GOODS_Y = (0.015, 0.030)
    # a side grasp needs the contact normal along world -Y, which only yaw = +/-90 deg delivers;
    # that also puts the closing axis on the short local Y face of every good
    YAW_CP = ((np.pi / 2, 2), (-np.pi / 2, 1))

    EXIT_Y = -0.16
    FLIP_DZ = 0.31
    LIFT_DZ = 0.10
    PLACE_PRE = 0.10
    PLACE_DIS = 0.02
    # measured on the aloha-agilex gripper: in a side grasp its lowest point hangs this far
    # below the TCP, so a good shorter than that has to be picked up higher on its body
    PAD_DROP = 0.032
    PAD_CLEAR = 0.005

    # curobo hold_vec_weight is [rot x3, pos x3] and a held component must not change between
    # start and goal, so a translation locks orientation and an in-place turn locks position
    C_MOVE = [1, 1, 1, 0, 0, 0]
    C_TURN = [0, 0, 0, 1, 1, 1]

    # a side grasp leaves the good 0.12 m in front of the TCP, and the ee->good transform is
    # rigid, so the only way to get it underneath is to pitch the whole wrist 90 deg about X;
    # that necessarily makes the good's local X axis the vertical one
    R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

    def _widen_head_camera(self):
        cam = self.cameras.static_camera_list[self.cameras.head_camera_id]
        cam.set_fovy(np.deg2rad(55), True)
        pos = np.array([-0.66, -0.98, 1.70 + self.table_z_bias])
        forward = np.array([0.10, -0.24, 0.88]) + np.array([0, 0, self.table_z_bias]) - pos
        forward /= np.linalg.norm(forward)
        left = np.array([-forward[1], forward[0], 0.0])
        left /= np.linalg.norm(left)
        mat44 = np.eye(4)
        mat44[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
        mat44[:3, 3] = pos
        cam.entity.set_pose(sapien.Pose(mat44))

    def _build_shelf(self):
        board_y = sum(self.SHELF_Y) / 2
        board_hy = (self.SHELF_Y[1] - self.SHELF_Y[0]) / 2
        lower = self.table_top + self.CRATE_H + self.BOARD_T
        upper = lower + self.TIER_GAP + self.BOARD_T
        self.layer_top = {"lower": lower, "upper": upper}
        self.shelf_boxes = []
        for i, cz in enumerate((lower - self.BOARD_T / 2, upper - self.BOARD_T / 2)):
            half = [self.SHELF_X_HALF, board_hy, self.BOARD_T / 2]
            self.shelf_boxes.append(([0.0, board_y, cz], half, f"shelf_board{i}"))
        post_z = self.table_top + self.SHELF_H / 2
        for i, px in enumerate((-self.POST_X, self.POST_X)):
            for j, py in enumerate(self.POST_Y):
                half = [self.POST / 2, self.POST / 2, self.SHELF_H / 2]
                self.shelf_boxes.append(([px, py, post_z], half, f"shelf_post{i}{j}"))
        half = [self.SHELF_X_HALF, (self.BACK_Y[1] - self.BACK_Y[0]) / 2, self.SHELF_H / 2]
        self.shelf_boxes.append(([0.0, sum(self.BACK_Y) / 2, post_z], half, "shelf_back"))
        for pos, half, name in self.shelf_boxes:
            create_box(self,
                       pose=sapien.Pose(pos),
                       half_size=half,
                       color=self.BOARD_GRAY if name.startswith("shelf_board") else self.FRAME_GRAY,
                       is_static=True,
                       name=name)
            self.pen_statics.append((name, *_aabb_lo_hi(pos, np.eye(3), half)))

    # the inner slot stays on the lower tier because an upper inner grasp lands 0.479 m from the
    # shoulder, and the can is pinned there so the tallest good never needs the open top tier
    def _shelf_slots(self, sides):
        slots = []
        for side in ("left", "right"):
            kinds = [k for k, s in sides if s == side]
            inner = "sort_can" if "sort_can" in kinds else kinds[np.random.randint(2)]
            outer = [k for k in kinds if k != inner][0]
            slots.append((inner, side, "lower", "inner"))
            slots.append((outer, side, "lower" if np.random.rand() < 0.5 else "upper", "outer"))
        return slots

    def load_actors(self):
        self._crate_dims()
        order = np.random.permutation(list(self.GOODS))
        sides = self._assign_zones(order)
        self._build_crate()
        self._build_shelf()

        self.goods = []
        for kind, side, tier, slot in self._shelf_slots(sides):
            yaw, cp = self.YAW_CP[np.random.randint(2)]
            pose = sapien.Pose([
                (-1 if side == "left" else 1) * self.SLOT_X[slot],
                np.random.uniform(*self.GOODS_Y),
                self.layer_top[tier] + self.GOODS[kind]["half"][2],
            ], t3d.euler.euler2quat(0, 0, yaw))
            actor = create_actor(self, pose=pose, modelname=kind, convex=True, model_id=0)
            actor.set_mass(0.05)
            self.goods.append(dict(kind=kind, actor=actor, side=side, tier=tier, slot=slot, cp=cp))
            self.add_prohibit_area(actor, padding=0.05)

    def _shelf_grasp(self, good, arm_tag: ArmTag):
        res = self.choose_grasp_pose(good["actor"],
                                     arm_tag=arm_tag,
                                     pre_dis=0.10,
                                     target_dis=0,
                                     contact_point_id=good["cp"])
        if res is None or res[0] is None or res[1] is None:
            raise RuntimeError(
                f"no side grasp for {good['kind']} cp{good['cp']} on {good['tier']} tier")
        half_z = self.GOODS[good["kind"]]["half"][2]
        dz = min(max(0.0, self.PAD_DROP + self.PAD_CLEAR - half_z), max(0.0, half_z - 0.008))
        pre_pose, grasp_pose = list(res[0]), list(res[1])
        pre_pose[2] += dz
        grasp_pose[2] += dz
        return arm_tag, [
            Action(arm_tag, "move", target_pose=pre_pose),
            Action(arm_tag, "move", target_pose=grasp_pose, constraint_pose=self.C_MOVE),
            Action(arm_tag, "close", target_gripper_pos=0.0),
        ]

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

    # place_actor would re-align the object z axis and stand the good back up, so the lying
    # placement solves the frozen ee<-object transform for the end-effector pose instead
    def _lie_pose(self, arm_tag: ArmTag, good, zx, zy):
        ee = self.get_arm_pose(arm_tag)
        t_ee = t3d.affines.compose(ee[:3], t3d.quaternions.quat2mat(ee[3:]), [1, 1, 1])
        t_now = good["actor"].get_pose().to_transformation_matrix()
        hx, hy, hz = self.GOODS[good["kind"]]["half"]
        # no extra yaw: local X ends up vertical, local Y along world X (closing/retracting axis)
        # and local Z along world Y, so the fingers always slide out sideways instead of rolling it
        t_obj = np.eye(4)
        t_obj[:3, :3] = self.R_DOWN @ t_now[:3, :3]
        t_obj[:3, 3] = [zx, zy, self.floor_top + hx + self.PLACE_DIS]
        t_place = t_obj @ np.linalg.inv(t_now) @ t_ee
        return t_place[:3, 3].tolist() + t3d.quaternions.mat2quat(t_place[:3, :3]).tolist()

    def _flip(self, arm_tag: ArmTag, place_pose):
        pose = list(self.get_arm_pose(arm_tag))[:3] + list(place_pose[3:])
        return arm_tag, [Action(arm_tag, "move", target_pose=pose, constraint_pose=self.C_TURN)]

    def _lift(self, arm_tag: ArmTag):
        flip_z = self.table_top + self.FLIP_DZ
        return self._goto(arm_tag, z=max(flip_z, self.get_arm_pose(arm_tag)[2]))

    def _lie_place(self, arm_tag: ArmTag, place_pose):
        pre_pose = list(place_pose)
        pre_pose[2] += self.PLACE_PRE
        return arm_tag, [
            Action(arm_tag, "move", target_pose=pre_pose, constraint_pose=self.C_MOVE),
            Action(arm_tag, "move", target_pose=place_pose, constraint_pose=self.C_MOVE),
            Action(arm_tag, "open", target_gripper_pos=1.0),
        ]

    def play_once(self):
        arms = {"left": ArmTag("left"), "right": ArmTag("right")}
        if self.failure_mode:
            pair = {s: [g for g in self.goods if g["side"] == s][0] for s in arms}
            self.move(self._shelf_grasp(pair["left"], arms["left"]),
                      self._shelf_grasp(pair["right"], arms["right"]))
            self._fail_release([arms["left"], arms["right"]])
            self.info["info"] = {
                "{A}": "sort_can/base0",
                "{B}": "sort_cyl/base0",
                "{C}": "sort_box_blue/base0",
                "{D}": "sort_box_green/base0",
            }
            self.info["outcome"] = "failure"
            return self.info
        for round_idx in (0, 1):
            pair = {s: [g for g in self.goods if g["side"] == s][round_idx] for s in arms}
            self.move(self._shelf_grasp(pair["left"], arms["left"]),
                      self._shelf_grasp(pair["right"], arms["right"]))
            place, zone = {}, {}
            for s in arms:
                zone[s] = self._zone_center(pair[s]["kind"])
                place[s] = self._lie_pose(arms[s], pair[s], *zone[s])

            # back out of the shelf mouth before climbing: a good still held sideways sticks
            # 0.12 m in front of the TCP and would catch the boards above the crate
            self.move(self._wp(arms["left"], y=self.EXIT_Y), self._wp(arms["right"], y=self.EXIT_Y))
            self.move(self._lift(arms["left"]), self._lift(arms["right"]))
            self.move(self._flip(arms["left"], place["left"]),
                      self._flip(arms["right"], place["right"]))
            self.move(self._goto(arms["left"], *zone["left"]),
                      self._goto(arms["right"], *zone["right"]))
            self.move(self._lie_place(arms["left"], place["left"]),
                      self._lie_place(arms["right"], place["right"]))
            self.move(self._wp(arms["left"], z=self.LIFT_DZ), self._wp(arms["right"], z=self.LIFT_DZ))
            self.move(self.back_to_origin(arms["left"]), self.back_to_origin(arms["right"]))

        self.info["info"] = {
            "{A}": "sort_can/base0",
            "{B}": "sort_cyl/base0",
            "{C}": "sort_box_blue/base0",
            "{D}": "sort_box_green/base0",
        }
        return self.info

    # goods land lying down here, so judge by the world AABB of whatever face ended up vertical
    def check_success(self):
        if not self.penetration_ok():
            return False
        for good in self.goods:
            pose = good["actor"].get_pose()
            ext = np.abs(t3d.quaternions.quat2mat(pose.q)) @ np.array(self.GOODS[good["kind"]]["half"])
            zx, zy = self._zone_center(good["kind"])
            if abs(pose.p[0] - zx) + ext[0] > self.ZONE_HALF[0] - 0.002:
                return False
            if abs(pose.p[1] - zy) + ext[1] > self.ZONE_HALF[1] - 0.002:
                return False
            rest = self.floor_top + ext[2]
            if not rest - 0.015 < pose.p[2] < rest + 0.02:
                return False
        return self.is_left_gripper_open() and self.is_right_gripper_open()
