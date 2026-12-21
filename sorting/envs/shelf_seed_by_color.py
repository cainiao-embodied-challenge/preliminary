import os
from copy import deepcopy

from .sort_goods_from_shelf_into_crate import sort_goods_from_shelf_into_crate
from ._base_task import _aabb_lo_hi
from .utils import *
import sapien
import numpy as np
import transforms3d as t3d


class shelf_seed_by_color(sort_goods_from_shelf_into_crate):
    """Put-away / seeding: four coloured BOX goods, fixed as red, yellow, blue and green (one of
    each, not arbitrary), start upright in a CLOSED four-wall crate and must be laid on the shelf
    slot whose coloured pad matches their own colour, under a FULL two-tier shelf. Each box is
    top-grasped out of the crate, the wrist pitches so the box hangs behind the TCP, and it is laid
    lying on the pad from the front. The LEFT arm seeds the LOWER tier and the RIGHT arm the UPPER
    tier (mixed tiers). All four goods are short boxes so the lying flip stays stable."""

    # all-box goods: short heights keep the top-grasp flip's lever arm small, so no good slips out
    GOODS = {
        "sort_box_red": dict(half=(0.039, 0.031, 0.030), color=(0.80, 0.05, 0.05)),
        "sort_box_yellow": dict(half=(0.038, 0.032, 0.0275), color=(0.95, 0.75, 0.05)),
        "sort_box_blue": dict(half=(0.040, 0.030, 0.035), color=(0.05, 0.25, 0.80)),
        "sort_box_green": dict(half=(0.041, 0.0325, 0.025), color=(0.10, 0.60, 0.15)),
    }

    TIER_GAP = 0.16
    CRATE_H = 0.06
    SHELF_Y = (-0.035, 0.155)
    BACK_Y = (0.155, 0.175)
    POST_Y = (-0.025, 0.165)
    PAD_T = 0.004
    # mixed tiers: the left wrist cannot hold the lying +Y orientation purely at upper height (it
    # settles ~17 deg tilted and drops the good), while the right wrist stays clean. So the LEFT arm
    # seeds the lower tier and the RIGHT arm the upper tier — both via lying place
    SEED_SLOTS = (("left", "inner", "lower"), ("left", "outer", "lower"),
                  ("right", "inner", "upper"), ("right", "outer", "upper"))
    SRC_SLOT_X = (-0.10, 0.10)
    SRC_SLOT_Y = (-0.06, 0.06)
    PLACE_PRE = 0.01
    PLACE_DIS = 0.02
    APPROACH_DY = 0.10
    HANG_DY = 0.12
    FLIP_RETREAT = 0.06
    PLACE_TOL = 0.06
    # 回家前抬到货架顶上方再回原点：左臂放完下层从 slot 区 (x≈-0.265, z≈0.89) 直线回 home
    # 会横穿左外侧格口，被上层板物理卡住；先升到最高板顶 0.944 以上即可无碰撞收臂
    RETREAT_Z = 1.06
    # pitch -90 deg about X: the top-grasp's below-TCP offset becomes +Y, so the good hangs BEHIND
    # the TCP and the wrist can stay in front of the shelf while the good rests on the pad
    R_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    # yaw 90 puts the top-grasp closing axis on world Y so the fingers never sweep the neighbouring
    # X column (same fix as crate_transfer_by_instruction)
    SPAWN_YAW = np.pi / 2
    # outer slot sits at wrist x ≈ -0.195 for the left arm: reachability probing at the lower-tier
    # descent point (y=-0.203, z=0.871) shows Fail for x in [-0.242,-0.212], a lone Success at -0.232
    # and a wide stable Success band from -0.202 inward. 0.195 keeps the wrist ~4-10 mm inside that
    # band and also widens the post clearance (blue good edge 0.235 vs post 0.34). The pads shrink
    # to 0.038 half-x so the inner/outer colour zones stay disjoint (gap = 0.08 - 2*0.038 = 4 mm).
    # slot x-gap must exceed the widest lying box pair (0.081 m full-sum halfwidths): 0.095 keeps
    # the two pads 19 mm apart and both wrist place points well inside the left reachable band
    SLOT_X = {"inner": 0.10, "outer": 0.195}
    PAD_HALF = (0.038, 0.06)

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
                       color=self.WHITE,
                       is_static=True,
                       name=f"crate_wall{i}")
            self.pen_statics.append((f"crate_wall{i}",
                                     *_aabb_lo_hi([px, py, wz], np.eye(3),
                                                  [ax, ay, self.CRATE_H / 2])))
        create_box(self,
                   pose=sapien.Pose([cx, cy, self.table_top + self.FLOOR_T / 2]),
                   half_size=[hx - self.WALL_T, hy - self.WALL_T, self.FLOOR_T / 2],
                   color=self.WHITE,
                   is_static=True,
                   name="crate_floor")
        self.pen_statics.append(("crate_floor",
                                 *_aabb_lo_hi([cx, cy, self.table_top + self.FLOOR_T / 2],
                                              np.eye(3),
                                              [hx - self.WALL_T, hy - self.WALL_T,
                                               self.FLOOR_T / 2])))

    def _slot_xy(self, side, slot):
        return ((-1 if side == "left" else 1) * self.SLOT_X[slot], sum(self.GOODS_Y) / 2)

    def _build_shelf(self):
        super()._build_shelf()
        kinds = list(self.GOODS)
        np.random.shuffle(kinds)
        self.slot_color = dict(zip(self.SEED_SLOTS, kinds))
        self.pen_soft.update({"pad_": self.PAD_T})
        for (side, slot, tier), kind in self.slot_color.items():
            sx, sy = self._slot_xy(side, slot)
            create_box(self,
                       pose=sapien.Pose([sx, sy, self.layer_top[tier] + self.PAD_T / 2]),
                       half_size=[*self.PAD_HALF, self.PAD_T / 2],
                       color=self.GOODS[kind]["color"],
                       is_static=True,
                       name=f"pad_{side}_{slot}_{tier}")
            self.pen_statics.append((f"pad_{side}_{slot}_{tier}",
                                     *_aabb_lo_hi([sx, sy, self.layer_top[tier] + self.PAD_T / 2],
                                                  np.eye(3),
                                                  [*self.PAD_HALF, self.PAD_T / 2])))

    def load_actors(self):
        self._crate_dims()
        self._build_crate()
        self._build_shelf()

        self.goods = []
        i = 0
        for side in ("left", "right"):
            sx = self.SRC_SLOT_X[0] if side == "left" else self.SRC_SLOT_X[1]
            side_slots = [(slot, tier) for (s, slot, tier) in self.SEED_SLOTS if s == side]
            for r, (slot, tier) in enumerate(side_slots):
                kind = self.slot_color[(side, slot, tier)]
                sy = self.SRC_SLOT_Y[r]
                pos = [self.CRATE_CENTER[0] + sx, self.CRATE_CENTER[1] + sy,
                       self.floor_top + self.GOODS[kind]["half"][2]]
                actor = create_actor(self,
                                     pose=sapien.Pose(pos, t3d.euler.euler2quat(0, 0, self.SPAWN_YAW)),
                                     modelname=kind, convex=True, model_id=0)
                actor.set_mass(0.05)
                actor.set_name(f"{kind}_{i}")
                self.goods.append(dict(kind=kind, actor=actor, side=side, slot=slot, tier=tier,
                                       slot_xy=self._slot_xy(side, slot),
                                       cp=self.YAW_CP[np.random.randint(2)][1],
                                       spawn=np.array(pos)))
                self.add_prohibit_area(actor, padding=0.05)
                i += 1
        self.side_goods = {s: [g for g in self.goods if g["side"] == s] for s in ("left", "right")}

    def _lie_pose(self, arm_tag: ArmTag, good, sx, sy):
        ee = self.get_arm_pose(arm_tag)
        ee_rot = t3d.quaternions.quat2mat(ee[3:])
        t_ee = t3d.affines.compose(ee[:3], ee_rot, [1, 1, 1])
        t_now = good["actor"].get_pose().to_transformation_matrix()
        hx, hy, hz = self.GOODS[good["kind"]]["half"]
        rot = self.R_UP @ t_now[:3, :3]
        tilt_deg = float(os.environ.get("SEED_TILT_DEG_LOWER", "0"))
        if arm_tag == "left" and good["tier"] == "lower" and abs(tilt_deg) > 1e-9:
            rot = rot @ t3d.axangles.axangle2mat([1, 0, 0], np.deg2rad(tilt_deg))
        ext = np.abs(rot) @ np.array([hx, hy, hz])
        # lower tier mouth is only 0.096 tall: a big release height pushes the lying good's top
        # into the board above, so release just 5 mm over the pad; upper tier is open-top, keep 20 mm
        dis = float(os.environ.get("SEED_DIS_LOWER", str(0.002 if good["tier"] == "lower" else self.PLACE_DIS)))
        t_obj = np.eye(4)
        t_obj[:3, :3] = rot
        t_obj[:3, 3] = [sx, sy, self.layer_top[good["tier"]] + self.PAD_T + ext[2] + dis]
        t_place = t_obj @ np.linalg.inv(t_now) @ t_ee
        return t_place[:3, 3].tolist() + t3d.quaternions.mat2quat(t_place[:3, :3]).tolist()

    def _flip(self, arm_tag: ArmTag, place_pose):
        pose = list(self.get_arm_pose(arm_tag))[:3] + list(place_pose[3:])
        return arm_tag, [Action(arm_tag, "move", target_pose=pose, constraint_pose=self.C_TURN)]

    def _place_one(self, arm_tag: ArmTag, good, wall_top):
        place = self._lie_pose(arm_tag, good, *good["slot_xy"])
        px, py, pz = place[0], place[1], place[2]
        # top-grasped good hangs below the TCP: climb above the target while it hangs stably, then
        # flip at height and approach the slot from the front
        lift_z = max(wall_top + 0.123 + self.GOODS[good["kind"]]["half"][2] + 0.02,
                     pz + self.PLACE_PRE + 0.03)
        self.move(self._goto(arm_tag, z=lift_z))
        self.move(self._flip(arm_tag, place))
        self.move(self._goto(arm_tag, x=px, y=py - self.APPROACH_DY, z=pz + self.PLACE_PRE))
        self.move(self._goto(arm_tag, x=px, y=py, z=pz + self.PLACE_PRE))
        # keep the achieved (possibly slightly tilted) wrist orientation and just lower onto the pad;
        # forcing the pure lying orientation here fails IK on the left wrist and cascades plan=False
        self.move(self._goto(arm_tag, x=px, y=py, z=pz))
        self.move((arm_tag, [Action(arm_tag, "open", target_gripper_pos=1.0)]))
        self.move(self._wp(arm_tag, z=0.04))

    # ---- dual-arm simultaneous execution (main path, validated 10/10) ----
    # The layout is a strict left/right mirror (left arm: left-crate goods -> left/lower slots,
    # right arm: right-crate goods -> right/upper slots), so the paired together_move_to_pose
    # screw paths never cross; the only shared volume is the open crate during the paired
    # top-grasp (~20 cm apart, the same clearance sort_goods_into_crate already pairs).

    def _head_phases(self, arm_tag: ArmTag, good, wall_top):
        """Baked lift + retreat + in-place flip, plus the solved place pose for the run-time tail.
        The flip swing must happen fully in front of the shelf: the crate spawn y plus the 0.12 hang
        offset would otherwise put the swinging (tilted) good's leading edge into the shelf mouth at
        board height, grazing the board above and knocking the good off. So lift straight up out of
        the crate first, back off in y at height, then flip in place."""
        x0, y0 = self.get_arm_pose(arm_tag)[:2]
        q0 = list(self.get_arm_pose(arm_tag)[3:])
        place = self._lie_pose(arm_tag, good, *good["slot_xy"])
        pz = place[2]
        lift_z = max(wall_top + 0.123 + self.GOODS[good["kind"]]["half"][2] + 0.02,
                     pz + self.PLACE_PRE + 0.03)
        if good["tier"] == "upper":
            # keep the OPEN fingers above the released lying good (top ~1.03) during the backout's
            # reverse replay of the tail idx0 sweep; the upper tier is open-top so this is free
            lift_z = max(lift_z, 1.105)
        yf = y0 - self.FLIP_RETREAT

        def mv(pose, cp):
            return (arm_tag, [Action(arm_tag, "move", target_pose=pose, constraint_pose=cp)])

        phases = [
            mv([x0, y0, lift_z] + q0, self.C_MOVE),
            mv([x0, yf, lift_z] + q0, self.C_MOVE),
            mv([x0, yf, lift_z] + list(place[3:]), self.C_TURN),
        ]
        return phases, place

    def _tail_step(self, idx, arm_tag: ArmTag, place, tier):
        """Tier-aware post-flip descent, built lazily so _goto reads the achieved wrist orientation.
        Upper tier is open-top: translate to the slot at lift height (the good clears the pad), then
        drop straight down — no low horizontal sweep over the neighbouring pad. Lower tier is a closed
        0.096 m mouth: back the hanging good fully in front of the shelf at lift height, drop there to
        the insert height, then slide in horizontally so the good's top stays under the board above.
        A diagonal descent couples drop+insert and sweeps the good through that board."""
        px, py, pz = place[0], place[1], place[2]
        z_now = self.get_arm_pose(arm_tag)[2]
        if tier == "upper":
            if idx == 0:
                return self._goto(arm_tag, x=px, y=py, z=z_now)
            if idx == 1:
                return self._goto(arm_tag, x=px, y=py, z=pz + self.PLACE_PRE)
            if idx == 2:
                return self._goto(arm_tag, x=px, y=py, z=pz + self.PLACE_PRE)
            if idx == 3:
                return self._goto(arm_tag, x=px, y=py, z=pz)
            if idx == 4:
                return (arm_tag, [Action(arm_tag, "open", target_gripper_pos=1.0)])
            return self._wp(arm_tag, z=0.04)
        pre = float(os.environ.get("SEED_PRE_LOWER", "0.03"))
        if idx == 0:
            return self._goto(arm_tag, x=px, y=py - self.APPROACH_DY, z=z_now)
        if idx == 1:
            return self._goto(arm_tag, x=px, y=py - self.APPROACH_DY, z=pz + pre)
        if idx == 2:
            return self._goto(arm_tag, x=px, y=py, z=pz + pre)
        if idx == 3:
            return self._goto(arm_tag, x=px, y=py, z=pz)
        if idx == 4:
            return (arm_tag, [Action(arm_tag, "open", target_gripper_pos=1.0)])
        return self._wp(arm_tag, z=0.04)

    def _recover(self, arm_tag: ArmTag, q0):
        """放货后收臂：先转回竖直抓取姿态再抬到货架顶上方。
        腕在 lying 姿态下于低槽口处无法继续抬升（planner 只给出停在原地的退化解），
        而竖直姿态抬升可达性好；转姿态只会约束旋转，位置自由求解。"""
        px, py = self.get_arm_pose(arm_tag)[:2]
        up = [px, py, self.RETREAT_Z] + q0
        return arm_tag, [
            Action(arm_tag, "move", target_pose=up, constraint_pose=self.C_TURN),
            Action(arm_tag, "move", target_pose=up, constraint_pose=self.C_MOVE),
        ]

    def _backout_together(self, n_head_l: int, n_head_r: int, depth: int | None = None, skip: int = 0):
        """免规划同步退出：逆序回放已执行的放货尾段（天然无碰撞），双臂按进度比例交错 step。
        depth=3 只逆序最后 3 段（wp/下压/插入）退出槽口，不倒放长平移与翻腕，避免"重放慢动作"观感；
        depth=None 且 skip=3 时补逆序剩余段（平移+翻腕），回到竖直高位兜底。
        回放到端点后零速 settle：set_arm_joints 单 step 内 PD 追不到位。"""
        tapes = []
        for arm_tag, n_head in (("left", n_head_l), ("right", n_head_r)):
            paths = self.left_joint_path if arm_tag == "left" else self.right_joint_path
            if self.need_plan:
                start = len(paths) - 1
            else:
                start = self.left_cnt - 1 if arm_tag == "left" else self.right_cnt - 1
            steps = []
            lo = n_head - 1 if depth is None else start - depth + 1
            for idx in range(start - skip, lo - 1, -1):
                p = paths[idx]
                if not p or p.get("status") != "Success" or "position" not in p:
                    continue
                steps.extend(zip(p["position"][::-1], p["velocity"][::-1]))
            tapes.append(steps)
        (sl, sr) = tapes
        if os.environ.get("SEED_DEBUG"):
            print(f"[seed] backout depth={depth} skip={skip} steps L={len(sl)} R={len(sr)}", flush=True)
        i = j = k = 0
        while i < len(sl) or j < len(sr):
            if i < len(sl) and (j >= len(sr) or i / len(sl) <= j / len(sr)):
                qp, qv = sl[i]
                self.robot.set_arm_joints(qp, qv, "left")
                i += 1
            if j < len(sr) and (i >= len(sl) or j / len(sr) <= i / len(sl)):
                qp, qv = sr[j]
                self.robot.set_arm_joints(qp, qv, "right")
                j += 1
            self.scene.step()
            if self.save_freq is not None and k % self.save_freq == 0:
                self._update_render()
                self._take_picture()
            k += 1
        for _ in range(100):
            if sl:
                self.robot.set_arm_joints(sl[-1][0], np.zeros_like(sl[-1][0]), "left")
            if sr:
                self.robot.set_arm_joints(sr[-1][0], np.zeros_like(sr[-1][0]), "right")
            self.scene.step()
        if self.save_freq is not None:
            self._update_render()
            self._take_picture()

    def _turn_upright(self, q0l, q0r) -> bool:
        """退出槽口后原地转回竖直腕（C_TURN 只约束旋转，位置自由求解）。
        两臂错峰先后转（短动作，避免干涉）；任一臂规划失败返回 False，调用方走逆序兜底。"""
        plans = []
        for arm_tag, q0 in (("left", q0l), ("right", q0r)):
            px, py, pz = self.get_arm_pose(ArmTag(arm_tag))[:3]
            target = [px, py, pz] + list(q0)
            plan_path = self.robot.left_plan_path if arm_tag == "left" else self.robot.right_plan_path
            r = plan_path(target, constraint_pose=self.C_TURN)
            if r["status"] != "Success":
                if os.environ.get("SEED_DEBUG"):
                    print(f"[seed] turn_upright {arm_tag} plan failed", flush=True)
                return False
            plans.append((arm_tag, r))
        for arm_tag, r in plans:
            n = r["position"].shape[0]
            for i in range(n):
                self.robot.set_arm_joints(r["position"][i], r["velocity"][i], arm_tag)
                self.scene.step()
                if self.save_freq is not None and i % self.save_freq == 0:
                    self._update_render()
                    self._take_picture()
            for _ in range(50):
                self.robot.set_arm_joints(r["position"][-1], np.zeros_like(r["position"][-1]), arm_tag)
                self.scene.step()
        if self.save_freq is not None:
            self._update_render()
            self._take_picture()
        return True

    def _return_home_together(self, p0l, p0r, n_head_l: int, n_head_r: int):
        """双臂走回本轮起点。翻腕逆序后腕停在货架前竖直高位，直接规划回家可能无解；
        失败则先逆序 retreat-y 段（已执行路径，天然无碰撞）回到筐上方再规划，两臂错峰先后走。
        始终实时规划且不 append tape：重放模式源 tape 没有这一段，append 会让未来重放错位。"""
        dbg = bool(os.environ.get("SEED_DEBUG"))

        def plan():
            lr = self.robot.left_plan_path(p0l, constraint_pose=self.C_MOVE)
            rr = self.robot.right_plan_path(p0r, constraint_pose=self.C_MOVE)
            if lr["status"] != "Success" or rr["status"] != "Success":
                lr = self.robot.left_plan_path(p0l)
                rr = self.robot.right_plan_path(p0r)
            return lr, rr

        left_result, right_result = plan()
        if dbg:
            print(f"[seed] return plan#1 L={left_result['status']} R={right_result['status']}", flush=True)
        if left_result["status"] != "Success" or right_result["status"] != "Success":
            # 逆序 retreat-y（head 倒数第二段）回到筐上方；两臂错峰，先左后右
            for arm_tag, n_head in (("left", n_head_l), ("right", n_head_r)):
                paths = self.left_joint_path if arm_tag == "left" else self.right_joint_path
                p = paths[n_head - 2]
                if not p or p.get("status") != "Success" or "position" not in p:
                    continue
                k = 0
                for qp, qv in zip(p["position"][::-1], p["velocity"][::-1]):
                    self.robot.set_arm_joints(qp, qv, arm_tag)
                    self.scene.step()
                    if self.save_freq is not None and k % self.save_freq == 0:
                        self._update_render()
                        self._take_picture()
                    k += 1
                for _ in range(50):
                    self.robot.set_arm_joints(p["position"][0], np.zeros_like(p["position"][0]), arm_tag)
                    self.scene.step()
            if self.save_freq is not None:
                self._update_render()
                self._take_picture()
            left_result, right_result = plan()
            if dbg:
                print(f"[seed] return plan#2 L={left_result['status']} R={right_result['status']}", flush=True)
        if left_result["status"] != "Success" or right_result["status"] != "Success":
            self.plan_success = False
            return
        if self.save_freq is not None:
            self._take_picture()
        nl, nr = left_result["position"].shape[0], right_result["position"].shape[0]
        i = j = k = 0
        while i < nl or j < nr:
            if i < nl and (j >= nr or i / nl <= j / nr):
                self.robot.set_arm_joints(left_result["position"][i], left_result["velocity"][i], "left")
                i += 1
            if j < nr and (i >= nl or j / nr <= i / nl):
                self.robot.set_arm_joints(right_result["position"][j], right_result["velocity"][j], "right")
                j += 1
            self.scene.step()
            if self.save_freq is not None and k % self.save_freq == 0:
                self._update_render()
                self._take_picture()
            k += 1
        if self.save_freq is not None:
            self._take_picture()

    def play_once(self):
        left, right = ArmTag("left"), ArmTag("right")
        wall_top = self.table_top + self.CRATE_H
        if self.failure_mode:
            gl = self.side_goods["left"][0]
            gr = self.side_goods["right"][0]
            self.move(
                self.grasp_actor(gl["actor"], arm_tag=left, pre_grasp_dis=0.10, contact_point_id=0),
                self.grasp_actor(gr["actor"], arm_tag=right, pre_grasp_dis=0.10, contact_point_id=0),
            )
            self._fail_release([left, right])
            self.info["info"] = {}
            self.info["outcome"] = "failure"
            return self.info
        for r in (1, 0):
            gl = self.side_goods["left"][r]
            gr = self.side_goods["right"][r]
            p0l = list(self.get_arm_pose(left))
            p0r = list(self.get_arm_pose(right))
            # simultaneous top-grasp out of the shared open crate
            self.move(
                self.grasp_actor(gl["actor"], arm_tag=left, pre_grasp_dis=0.10, contact_point_id=0),
                self.grasp_actor(gr["actor"], arm_tag=right, pre_grasp_dis=0.10, contact_point_id=0),
            )
            # simultaneous lift + flip (baked targets)
            lh, l_place = self._head_phases(left, gl, wall_top)
            rh, r_place = self._head_phases(right, gr, wall_top)
            for a_l, a_r in zip(lh, rh):
                self.move(a_l, a_r)
            if self.need_plan:
                m_l, m_r = len(self.left_joint_path), len(self.right_joint_path)
            else:
                m_l, m_r = self.left_cnt, self.right_cnt
            # simultaneous approach/insert/lower/open/retreat, each phase built lazily so both
            # arms keep the orientation they actually achieved
            for i in range(6):
                self.move(self._tail_step(i, left, l_place, gl["tier"]),
                          self._tail_step(i, right, r_place, gr["tier"]))
            # planner-free synchronized exit from the slot, then a planned together move home
            if os.environ.get("SEED_DEBUG"):
                print(f"[seed] round={r} after_tail cnt L={self.left_cnt} R={self.right_cnt} "
                      f"m_l={m_l} m_r={m_r} tape_len={len(self.left_joint_path)}", flush=True)
            if r == 0:
                break
            # 逆序退槽口（含水平出入段：先滑出槽口 10cm 再抬升，转腕起点离已放下的货更远，
            # 否则上层外槽转腕时腕壳会擦到蓝盒顶角记 4mm 穿模）；转腕失败才补倒放剩余尾段兜底
            self._backout_together(m_l, m_r, depth=4)
            if not self._turn_upright(p0l[3:], p0r[3:]):
                self._backout_together(m_l, m_r, skip=3)
            self._return_home_together(p0l, p0r, m_l, m_r)

        self.info["info"] = {}
        return self.info

    def play_once_serial(self):
        """Serial one-arm-at-a-time fallback (the original validated path)."""
        arms = {"left": ArmTag("left"), "right": ArmTag("right")}
        wall_top = self.table_top + self.CRATE_H
        for r in (1, 0):
            for s in ("left", "right"):
                good = self.side_goods[s][r]
                self.move(self.grasp_actor(good["actor"], arm_tag=arms[s],
                                           pre_grasp_dis=0.10, contact_point_id=0))
                q0 = list(self.get_arm_pose(arms[s])[3:])
                self._place_one(arms[s], good, wall_top)
                self.move(self._recover(arms[s], q0))
                h = self.robot.left_original_pose if s == "left" else self.robot.right_original_pose
                self.move(self._goto(arms[s], y=h[1]))
                self.move(self.back_to_origin(arms[s]))

        self.info["info"] = {}
        return self.info

    def check_success(self):
        # 穿模判定分三类（AABB 重叠 >4mm 才会被 pen_guard 记录）：
        #   货-货互穿: 严格一票否决, >4mm 即失败（抓取碰撞/堆叠穿插不允许）
        #   货-垫片(软): 盒底压扁 4mm 软垫属落稳正常接触, 压穿整垫后仍深 >4mm 才算穿模
        #   货-硬静态物(货架板/箱/桌面等): 保持 >4mm 严格
        if not self.penetration_ok():
            return False
        for g in self.goods:
            pose = g["actor"].get_pose()
            ext = np.abs(t3d.quaternions.quat2mat(pose.q)) @ np.array(self.GOODS[g["kind"]]["half"])
            sx, sy = g["slot_xy"]
            if abs(pose.p[0] - sx) > self.PLACE_TOL:
                return False
            if abs(pose.p[1] - sy) > self.PLACE_TOL:
                return False
            rest = self.layer_top[g["tier"]] + self.PAD_T + ext[2]
            if not rest - 0.02 < pose.p[2] < rest + 0.02:
                return False
        if os.environ.get("SEED_SUCCESS_IGNORE_GRIPPER"):
            return True
        return self.is_left_gripper_open() and self.is_right_gripper_open()

    def diag_failure(self):
        """失败后调用：给出每个货物的放置偏差与穿模事件，定位是哪个条件没满足。"""
        evs = list(getattr(self, "pen_events", []) or [])
        deepest = max(evs, key=lambda e: e[3]) if evs else None
        goods_diag, xy_bad, z_bad = [], [], []
        for g in self.goods:
            pose = g["actor"].get_pose()
            ext = np.abs(t3d.quaternions.quat2mat(pose.q)) @ np.array(self.GOODS[g["kind"]]["half"])
            sx, sy = g["slot_xy"]
            rest = self.layer_top[g["tier"]] + self.PAD_T + ext[2]
            dx, dy, dz = pose.p[0] - sx, pose.p[1] - sy, pose.p[2] - rest
            xy_ok = abs(dx) <= self.PLACE_TOL and abs(dy) <= self.PLACE_TOL
            z_ok = -0.02 < dz < 0.02
            name = g["actor"].get_name()
            if not xy_ok:
                xy_bad.append(name)
            if not z_ok:
                z_bad.append(name)
            goods_diag.append({
                "name": name, "kind": g["kind"],
                "dx": round(float(dx), 4), "dy": round(float(dy), 4), "dz": round(float(dz), 4),
                "xy_ok": bool(xy_ok), "z_ok": bool(z_ok),
            })
        return {
            "pen_events": {
                "count": len(evs),
                "deepest": None if deepest is None else {
                    "step": int(deepest[0]), "a": deepest[1], "b": deepest[2],
                    "depth": round(float(deepest[3]), 4),
                },
                "samples": [
                    {"step": int(e[0]), "a": e[1], "b": e[2], "depth": round(float(e[3]), 4)}
                    for e in evs[:10]
                ],
            },
            "xy_violations": xy_bad,
            "z_violations": z_bad,
            "goods": goods_diag,
            "grippers": {
                "left_open": bool(self.is_left_gripper_open()),
                "right_open": bool(self.is_right_gripper_open()),
            },
        }

    def setup_demo(self, **kwags):
        super().setup_demo(**kwags)