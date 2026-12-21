from ._base_task import Base_Task, _aabb_lo_hi
from .utils import *
import sapien
import numpy as np
import transforms3d as t3d


class sort_goods_into_crate(Base_Task):
    """Dual-arm colour sorting: four rigid goods into the four colour-coded zones of a white crate."""

    CRATE_CENTER = (0.0, -0.22)
    CRATE_H = 0.10
    WALL_T = 0.008
    PART_T = 0.006
    FLOOR_T = 0.006
    ZONE_HALF = (0.1095, 0.0595)
    WHITE = (0.92, 0.92, 0.90)
    GOODS = {
        "sort_can": dict(half=(0.033, 0.033, 0.0475), color=(0.80, 0.05, 0.05)),
        "sort_cyl": dict(half=(0.0375, 0.0375, 0.030), color=(0.95, 0.75, 0.05)),
        "sort_box_blue": dict(half=(0.040, 0.030, 0.035), color=(0.05, 0.25, 0.80)),
        "sort_box_green": dict(half=(0.041, 0.0325, 0.025), color=(0.10, 0.60, 0.15)),
    }
    # resting contact with a support floor lets the solver settle a few mm deeper than the wall
    # limit, so support floors get the soft(+thickness) limit in penetration_ok
    PEN_SOFT = {"crate_floor": 0.004}
    # rows are handed out per side at spawn time, so each arm only ever places into its own column
    ROW_OF = {0: 1, 1: -1}
    SPAWN_X = (0.26, 0.37)
    SPAWN_Y = (-0.17, 0.03)
    # last-resort slots: opposite diagonal corners of the band, both clear of the crate AABB
    SPAWN_CORNERS = ((0.26, 0.03), (0.37, -0.17))

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)
        self._widen_head_camera()
        self.install_pen_guard()

    def _widen_head_camera(self):
        # the stock D435 head view (~48 deg horizontal) clips the crate and the side spawn
        # bands, so pull the head camera back and open the lens for this task's demo video
        cam = self.cameras.static_camera_list[self.cameras.head_camera_id]
        cam.set_fovy(np.deg2rad(48), True)
        forward = np.array([0.0, 0.39, -1.31])
        forward /= np.linalg.norm(forward)
        left = np.array([-1.0, 0.0, 0.0])
        mat44 = np.eye(4)
        mat44[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
        mat44[:3, 3] = [0.0, -0.55, 2.05 + self.table_z_bias]
        cam.entity.set_pose(sapien.Pose(mat44))

    def _zone_center(self, kind):
        sx, sy = self.zone_sign[kind]
        zx = sx * (self.PART_T / 2 + self.ZONE_HALF[0])
        zy = self.CRATE_CENTER[1] + sy * (self.PART_T / 2 + self.ZONE_HALF[1])
        return np.array([zx, zy])

    def _crate_dims(self):
        self.table_top = 0.74 + self.table_z_bias
        self.floor_top = self.table_top + self.FLOOR_T
        self.crate_half = (2 * self.ZONE_HALF[0] + self.PART_T / 2 + self.WALL_T,
                           2 * self.ZONE_HALF[1] + self.PART_T / 2 + self.WALL_T)
        self.pen_soft.update(self.PEN_SOFT)

    def _assign_zones(self, order):
        self.zone_sign = {}
        sides = []
        side_count = {"left": 0, "right": 0}
        for i, kind in enumerate(order):
            side = "left" if i < 2 else "right"
            self.zone_sign[kind] = (-1 if side == "left" else 1, self.ROW_OF[side_count[side]])
            side_count[side] += 1
            sides.append((kind, side))
        return sides

    # requires _crate_dims() and _assign_zones(): the coloured floors are placed at _zone_center()
    def _build_crate(self):
        cx, cy = self.CRATE_CENTER
        hx, hy = self.crate_half
        wz = self.table_top + self.CRATE_H / 2
        walls = [
            ((cx, cy - hy + self.WALL_T / 2), (hx, self.WALL_T / 2)),
            ((cx, cy + hy - self.WALL_T / 2), (hx, self.WALL_T / 2)),
            ((cx - hx + self.WALL_T / 2, cy), (self.WALL_T / 2, hy - self.WALL_T)),
            ((cx + hx - self.WALL_T / 2, cy), (self.WALL_T / 2, hy - self.WALL_T)),
            ((cx, cy), (self.PART_T / 2, hy - self.WALL_T)),
            ((cx, cy), (hx - self.WALL_T, self.PART_T / 2)),
        ]
        for i, ((px, py), (ax, ay)) in enumerate(walls):
            create_box(self,
                       pose=sapien.Pose([px, py, wz]),
                       half_size=[ax, ay, self.CRATE_H / 2],
                       color=self.WHITE,
                       is_static=True,
                       name=f"crate_wall{i}")
            self.pen_statics.append((f"crate_wall{i}",
                                     *_aabb_lo_hi([px, py, wz], np.eye(3),
                                                  [ax, ay, self.CRATE_H / 2])))
        for kind in self.GOODS:
            zx, zy = self._zone_center(kind)
            create_box(self,
                       pose=sapien.Pose([zx, zy, self.table_top + self.FLOOR_T / 2]),
                       half_size=[*self.ZONE_HALF, self.FLOOR_T / 2],
                       color=self.GOODS[kind]["color"],
                       is_static=True,
                       name=f"crate_floor_{kind}")
            self.pen_statics.append((f"crate_floor_{kind}",
                                     *_aabb_lo_hi([zx, zy, self.table_top + self.FLOOR_T / 2],
                                                  np.eye(3),
                                                  [*self.ZONE_HALF, self.FLOOR_T / 2])))

    def _spawn_goods(self):
        order = np.random.permutation(list(self.GOODS))
        spawns = []
        taken = []
        for kind, side in self._assign_zones(order):
            pose = self._sample_spawn(kind, side, taken)
            taken.append((kind, pose))
            spawns.append((kind, side, pose))
        return spawns

    def load_actors(self):
        self._crate_dims()
        spawns = self._spawn_goods()
        self._build_crate()

        self.goods = []
        for kind, side, pose in spawns:
            actor = create_actor(self, pose=pose, modelname=kind, convex=True, model_id=0)
            actor.set_mass(0.05)
            self.goods.append(dict(kind=kind, actor=actor, side=side))
            self.add_prohibit_area(actor, padding=0.05)

    def _footprint(self, kind, x, y, yaw):
        hx, hy, _ = self.GOODS[kind]["half"]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[x + c * sx - s * sy, y + s * sx + c * sy]
                         for sx in (-hx, hx) for sy in (-hy, hy)])

    def _hits_crate(self, foot):
        hx, hy = self.crate_half
        m = 0.005
        return (foot[:, 0].max() > -hx - m and foot[:, 0].min() < hx + m
                and foot[:, 1].max() > self.CRATE_CENTER[1] - hy - m
                and foot[:, 1].min() < self.CRATE_CENTER[1] + hy + m)

    def _sample_spawn(self, kind, side, taken):
        sgn = -1 if side == "left" else 1
        radius = np.hypot(*self.GOODS[kind]["half"][:2])
        for margin in (0.030, 0.012, 0.004):
            for _ in range(300):
                x = sgn * np.random.uniform(*self.SPAWN_X)
                y = np.random.uniform(*self.SPAWN_Y)
                yaw = np.random.uniform(-np.pi, np.pi)
                foot = self._footprint(kind, x, y, yaw)
                if self._hits_crate(foot):
                    continue
                if any(np.hypot(x - opose.p[0], y - opose.p[1])
                       < radius + np.hypot(*self.GOODS[okind]["half"][:2]) + margin
                       for okind, opose in taken):
                    continue
                return sapien.Pose([x, y, 0.74 + self.GOODS[kind]["half"][2]],
                                   t3d.euler.euler2quat(0, 0, yaw))
        # the two corners are 0.228 m apart, so the one farther from the taken pose keeps
        # at least half that separation from the side's other good
        cx, cy = max(self.SPAWN_CORNERS,
                     key=lambda c: min([np.hypot(sgn * c[0] - p.p[0], c[1] - p.p[1]) for _, p in taken]
                                       or [np.inf]))
        return sapien.Pose([sgn * cx, cy, 0.74 + self.GOODS[kind]["half"][2]],
                           t3d.euler.euler2quat(0, 0, np.random.uniform(-np.pi, np.pi)))

    def _fail_release(self, arm_tags):
        """Failure-mode tail shared by the four shelf/crate tasks: lift each held good a random
        small height, then open the gripper so it drops back near its source — outside the
        destination zone/slot/crate. Every planned joint stays legal but check_success fails,
        yielding a valid negative episode. The random lift height varies the drop across seeds."""
        dz = float(np.random.uniform(0.06, 0.14))
        self.move(*[self.move_by_displacement(arm_tag=a, z=dz) for a in arm_tags])
        self.move(*[self.open_gripper(a) for a in arm_tags])
        self.move(*[self.back_to_origin(a) for a in arm_tags])

    def play_once(self):
        left, right = ArmTag("left"), ArmTag("right")
        if self.failure_mode:
            pair = {s: [g for g in self.goods if g["side"] == s][0] for s in ("left", "right")}
            self.move(
                self.grasp_actor(pair["left"]["actor"], arm_tag=left, pre_grasp_dis=0.10, contact_point_id=0),
                self.grasp_actor(pair["right"]["actor"], arm_tag=right, pre_grasp_dis=0.10, contact_point_id=0),
            )
            self._fail_release([left, right])
            self.info["info"] = {
                "{A}": "sort_can/base0",
                "{B}": "sort_cyl/base0",
                "{C}": "sort_box_blue/base0",
                "{D}": "sort_box_green/base0",
            }
            self.info["outcome"] = "failure"
            return self.info
        for round_idx in (0, 1):
            pair = {s: [g for g in self.goods if g["side"] == s][round_idx] for s in ("left", "right")}
            self.move(
                self.grasp_actor(pair["left"]["actor"], arm_tag=left, pre_grasp_dis=0.10, contact_point_id=0),
                self.grasp_actor(pair["right"]["actor"], arm_tag=right, pre_grasp_dis=0.10, contact_point_id=0),
            )
            self.move(
                self.move_by_displacement(arm_tag=left, z=0.15),
                self.move_by_displacement(arm_tag=right, z=0.15),
            )
            lzx, lzy = self._zone_center(pair["left"]["kind"])
            self.move(
                self.place_actor(
                    pair["left"]["actor"],
                    arm_tag=left,
                    target_pose=[lzx, lzy, self.floor_top, 1, 0, 0, 0],
                    functional_point_id=0,
                    constrain="free",
                    pre_dis=0.10,
                ))
            self.move(self.move_by_displacement(arm_tag=left, z=0.08))
            rzx, rzy = self._zone_center(pair["right"]["kind"])
            self.move(
                self.back_to_origin(arm_tag=left),
                self.place_actor(
                    pair["right"]["actor"],
                    arm_tag=right,
                    target_pose=[rzx, rzy, self.floor_top, 1, 0, 0, 0],
                    functional_point_id=0,
                    constrain="free",
                    pre_dis=0.10,
                ),
            )
            self.move(self.move_by_displacement(arm_tag=right, z=0.08))
            self.move(self.back_to_origin(arm_tag=right))

        self.info["info"] = {
            "{A}": "sort_can/base0",
            "{B}": "sort_cyl/base0",
            "{C}": "sort_box_blue/base0",
            "{D}": "sort_box_green/base0",
        }
        return self.info

    def check_success(self):
        if not self.penetration_ok():
            return False
        for good in self.goods:
            pose = good["actor"].get_pose()
            yaw = t3d.euler.quat2euler(pose.q)[2]
            zx, zy = self._zone_center(good["kind"])
            foot = self._footprint(good["kind"], pose.p[0], pose.p[1], yaw)
            if np.abs(foot[:, 0] - zx).max() > self.ZONE_HALF[0] - 0.002:
                return False
            if np.abs(foot[:, 1] - zy).max() > self.ZONE_HALF[1] - 0.002:
                return False
            rest = self.floor_top + self.GOODS[good["kind"]]["half"][2]
            if not rest - 0.015 < pose.p[2] < rest + 0.05:
                return False
        return self.is_left_gripper_open() and self.is_right_gripper_open()
