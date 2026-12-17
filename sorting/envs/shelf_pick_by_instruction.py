import os

from .sort_goods_from_shelf_into_crate import sort_goods_from_shelf_into_crate
from ._base_task import _aabb_lo_hi
from .utils import *
import sapien
import numpy as np
import transforms3d as t3d


class shelf_pick_by_instruction(sort_goods_from_shelf_into_crate):
    """Language-selective shelf unloading: six goods sit grouped by colour on the two-tier shelf and
    the table holds one grey crate with no partitions. The scene target is fixed to the yellow
    cylinder group with exactly 2 yellow cylinders (one per arm); only that group is unloaded and
    the other 4 goods have to stay on the shelf (the colour and count are fixed, not arbitrary)."""

    CRATE_GRAY = (0.55, 0.55, 0.56)
    # same footprint as the zoned crate, only the partitions and the zone colours are gone;
    # the interior half is (0.222, 0.122) and four columns of lying slots fit two per arm
    CRATE_SLOT_X = (-0.165, -0.055, 0.055, 0.165)
    CRATE_SLOT_Y = (-0.275, -0.165)

    # the base shelf's two columns 0.09 m apart already clear the gripper fingers, so they are kept
    # verbatim; the third good per side stacks on the upper tier at the outer column, because an
    # upper inner grasp is 0.479 m from the shoulder and would exceed the 0.47 m reach ceiling
    SHELF_SLOTS = (("inner", "lower"), ("outer", "lower"), ("outer", "upper"))
    SLOT_RANK = {"outer": 0, "inner": 1}
    TOTAL_GOODS = 6
    # 0.0 = "unload every good of the named colour"; raise it to mix in "pick one" episodes, where
    # the expert takes a single instance chosen by the same deterministic rule every time
    PICK_ONE_RATE = 0.0
    STAY_TOL = 0.03

    def _build_crate(self):
        cx, cy = self.CRATE_CENTER
        hx, hy = self.crate_half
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
                       color=self.CRATE_GRAY,
                       is_static=True,
                       name=f"crate_wall{i}")
            self.pen_statics.append((f"crate_wall{i}",
                                     *_aabb_lo_hi([px, py, wz], np.eye(3),
                                                  [ax, ay, self.CRATE_H / 2])))
        create_box(self,
                   pose=sapien.Pose([cx, cy, self.table_top + self.FLOOR_T / 2]),
                   half_size=[hx - self.WALL_T, hy - self.WALL_T, self.FLOOR_T / 2],
                   color=self.CRATE_GRAY,
                   is_static=True,
                   name="crate_floor")
        self.pen_statics.append(("crate_floor",
                                 *_aabb_lo_hi([cx, cy, self.table_top + self.FLOOR_T / 2],
                                              np.eye(3),
                                              [hx - self.WALL_T, hy - self.WALL_T,
                                               self.FLOOR_T / 2])))

    def _colour_counts(self):
        # COLLECT_FIXED_KIND / COLLECT_SINGLE_TARGET / COLLECT_PAIR_SPLIT: 定向补采开关。
        # PAIR_SPLIT: 固定 2 件目标且左右臂各 1 件（双臂并行一轮）；SINGLE_TARGET: 强制 1 件。
        fixed = os.environ.get("COLLECT_FIXED_KIND")
        self.target_kind = fixed if fixed in self.GOODS else list(self.GOODS)[np.random.randint(len(self.GOODS))]
        if os.environ.get("COLLECT_PAIR_SPLIT"):
            target_n = 2
        elif os.environ.get("COLLECT_SINGLE_TARGET"):
            target_n = 1
        else:
            target_n = int(np.random.randint(2, 4))
        others = [k for k in self.GOODS if k != self.target_kind]
        rest = self.TOTAL_GOODS - target_n
        counts = {k: 1 for k in others}
        for _ in range(rest - len(others)):
            counts[others[np.random.randint(len(others))]] += 1
        counts[self.target_kind] = target_n
        self.pick_one = bool(np.random.rand() < self.PICK_ONE_RATE)
        return counts

    def _plan_goods(self):
        counts = self._colour_counts()
        kinds = [k for k, n in counts.items() for _ in range(n)]
        np.random.shuffle(kinds)
        if os.environ.get("COLLECT_PAIR_SPLIT"):
            # 两件目标必须左右各一：同侧时把第二件与对侧一个非目标交换
            half = self.TOTAL_GOODS // 2
            t_idx = [i for i, k in enumerate(kinds) if k == self.target_kind]
            left_t = [i for i in t_idx if i < half]
            right_t = [i for i in t_idx if i >= half]
            if not left_t or not right_t:
                move_i = (left_t or right_t)[1]
                pool = range(half, len(kinds)) if left_t else range(half)
                swap_j = next(j for j in pool if kinds[j] != self.target_kind)
                kinds[move_i], kinds[swap_j] = kinds[swap_j], kinds[move_i]
        plan = []
        for i, kind in enumerate(kinds):
            side = "left" if i < self.TOTAL_GOODS // 2 else "right"
            slot, tier = self.SHELF_SLOTS[i % len(self.SHELF_SLOTS)]
            plan.append(dict(kind=kind, side=side, tier=tier, slot=slot))
        return plan

    # outermost first, lower tier first, then nearest to the base: a fixed rule so that "pick one"
    # episodes never demonstrate two different answers to the same observation and instruction
    def _pick_key(self, g):
        return (0 if g["tier"] == "lower" else 1, self.SLOT_RANK[g["slot"]], g["spawn"][1])

    def load_actors(self):
        self._crate_dims()
        self._build_crate()
        self._build_shelf()

        self.goods = []
        for p in self._plan_goods():
            yaw, cp = self.YAW_CP[np.random.randint(2)]
            pos = [
                (-1 if p["side"] == "left" else 1) * self.SLOT_X[p["slot"]],
                np.random.uniform(*self.GOODS_Y),
                self.layer_top[p["tier"]] + self.GOODS[p["kind"]]["half"][2],
            ]
            actor = create_actor(self, pose=sapien.Pose(pos, t3d.euler.euler2quat(0, 0, yaw)),
                                 modelname=p["kind"], convex=True, model_id=0)
            actor.set_mass(0.05)
            actor.set_name(f"{p['kind']}_{len(self.goods)}")
            self.goods.append(dict(p, actor=actor, cp=cp, spawn=np.array(pos), picked=False))
            self.add_prohibit_area(actor, padding=0.05)

        named = [g for g in self.goods if g["kind"] == self.target_kind]
        chosen = sorted(named, key=self._pick_key)[:1] if self.pick_one else named
        for g in chosen:
            g["picked"] = True
        self.pick_list = chosen

        # each arm owns the two crate columns on its own side, so simultaneous placements never
        # share a slot and the two wrists stay 0.13 m apart across the midline
        for side, col0 in (("left", 0), ("right", 2)):
            arm_picks = sorted([g for g in chosen if g["side"] == side], key=self._pick_key)
            for i, g in enumerate(arm_picks):
                g["crate_xy"] = np.array([self.CRATE_SLOT_X[col0 + i % 2], self.CRATE_SLOT_Y[i // 2]])

    def play_once(self):
        arms = {"left": ArmTag("left"), "right": ArmTag("right")}
        if self.failure_mode:
            g = self.pick_list[0]
            arm = arms[g["side"]]
            self.move(self._shelf_grasp(g, arm))
            self._fail_release([arm])
            self.info["info"] = {"{A}": f"{self.target_kind}_q{len(self.pick_list)}/base0"}
            self.info["outcome"] = "failure"
            return self.info
        picks = {s: sorted([g for g in self.pick_list if g["side"] == s], key=self._pick_key)
                 for s in arms}
        for r in range(max(len(picks["left"]), len(picks["right"]))):
            active = {s: picks[s][r] for s in arms if r < len(picks[s])}
            self.move(*[self._shelf_grasp(g, arms[s]) for s, g in active.items()])
            place, zone = {}, {}
            for s, g in active.items():
                zone[s] = g["crate_xy"]
                place[s] = self._lie_pose(arms[s], g, *zone[s])

            self.move(*[self._wp(arms[s], y=self.EXIT_Y) for s in active])
            self.move(*[self._lift(arms[s]) for s in active])
            self.move(*[self._flip(arms[s], place[s]) for s in active])
            self.move(*[self._goto(arms[s], *zone[s]) for s in active])
            self.move(*[self._lie_place(arms[s], place[s]) for s in active])
            self.move(*[self._wp(arms[s], z=self.LIFT_DZ) for s in active])
            self.move(*[self.back_to_origin(arms[s]) for s in active])

        self.info["info"] = {"{A}": f"{self.target_kind}_q{len(self.pick_list)}/base0"}
        return self.info

    # the goods that were not named must still be on the shelf, otherwise dumping the whole shelf
    # into the crate would also pass and the colour selection would never be learned
    def check_success(self):
        if not self.penetration_ok():
            return False
        cx, cy = self.CRATE_CENTER
        inner_x = self.crate_half[0] - self.WALL_T
        inner_y = self.crate_half[1] - self.WALL_T
        for g in self.goods:
            pose = g["actor"].get_pose()
            if not g["picked"]:
                if np.linalg.norm(pose.p - g["spawn"]) > self.STAY_TOL:
                    return False
                continue
            ext = np.abs(t3d.quaternions.quat2mat(pose.q)) @ np.array(self.GOODS[g["kind"]]["half"])
            if abs(pose.p[0] - cx) + ext[0] > inner_x - 0.002:
                return False
            if abs(pose.p[1] - cy) + ext[1] > inner_y - 0.002:
                return False
            rest = self.floor_top + ext[2]
            if not rest - 0.015 < pose.p[2] < rest + 0.02:
                return False
        return self.is_left_gripper_open() and self.is_right_gripper_open()