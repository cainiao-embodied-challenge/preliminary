import mplib.planner
import mplib
import numpy as np
import pdb
import os
import math
import traceback
import numpy as np
import toppra as ta
from mplib.sapien_utils import SapienPlanner, SapienPlanningWorld
from sapien.physx import PhysxRigidStaticComponent
import transforms3d as t3d
import envs._GLOBAL_CONFIGS as CONFIGS


try:
    # ********************** CuroboPlanner (optional) **********************
    from curobo.types.math import Pose as CuroboPose
    import time
    from curobo.types.robot import JointState
    from curobo.wrap.reacher.motion_gen import (
        MotionGen,
        MotionGenConfig,
        MotionGenPlanConfig,
        PoseCostMetric,
    )
    from curobo.util import logger
    import torch
    import yaml
    from curobo.util import logger
    logger.setup_logger(level="error", logger_name="curobo")

    class CuroboPlanner:

        def __init__(
            self,
            robot_origion_pose,
            active_joints_name,
            all_joints,
            yml_path=None,
        ):
            super().__init__()
            ta.setup_logging("CRITICAL")  # hide logging
            logger.setup_logger(level="error", logger_name="'curobo")

            if yml_path != None:
                self.yml_path = yml_path
            else:
                raise ValueError("[Planner.py]: CuroboPlanner yml_path is None!")
            self.robot_origion_pose = robot_origion_pose
            self.active_joints_name = active_joints_name
            self.all_joints = all_joints

            # translate from baselink to arm's base
            with open(self.yml_path, "r") as f:
                yml_data = yaml.safe_load(f)
            self.frame_bias = yml_data["planner"]["frame_bias"]

            # motion generation
            if True:
                world_config = {
                    "cuboid": {
                        "table": {
                            "dims": [0.7, 2, 0.04],  # x, y, z
                            "pose": [
                                self.robot_origion_pose.p[1],
                                0.0,
                                0.74 - self.robot_origion_pose.p[2],
                                1,
                                0,
                                0,
                                0.0,
                            ],  # x, y, z, qw, qx, qy, qz
                        },
                    }
                }
            motion_gen_config = MotionGenConfig.load_from_robot_config(
                self.yml_path,
                world_config,
                interpolation_dt=1 / 250,
                num_trajopt_seeds=1,
            )

            self.motion_gen = MotionGen(motion_gen_config)
            self.motion_gen.warmup()
            motion_gen_config = MotionGenConfig.load_from_robot_config(
                self.yml_path,
                world_config,
                interpolation_dt=1 / 250,
                num_trajopt_seeds=1,
                num_graph_seeds=1,
            )
            self.motion_gen_batch = MotionGen(motion_gen_config)
            self.motion_gen_batch.warmup(batch=CONFIGS.ROTATE_NUM)

        def plan_path(
            self,
            curr_joint_pos,
            target_gripper_pose,
            constraint_pose=None,
            arms_tag=None,
        ):  
            world_base_pose = np.concatenate([
                np.array(self.robot_origion_pose.p),
                np.array(self.robot_origion_pose.q),
            ])
            world_target_pose = np.concatenate([np.array(target_gripper_pose.p), np.array(target_gripper_pose.q)])
            target_pose_p, target_pose_q = self._trans_from_world_to_base(world_base_pose, world_target_pose)
            if not ("aloha-agilex" in self.yml_path):
                target_pose_p[0] += self.frame_bias[0]
                target_pose_p[1] += self.frame_bias[1]
                target_pose_p[2] += self.frame_bias[2]
            else: # patch for aloha-agilex
                T_target = t3d.affines.compose(target_pose_p, t3d.quaternions.quat2mat(target_pose_q), [1, 1, 1])
                T_bias = t3d.affines.compose(self.frame_bias, np.eye(3), [1, 1, 1])

                if arms_tag == "left":
                    rot = t3d.axangles.axangle2mat([0, 0, 1], -0.02)
                elif arms_tag == "right":
                    rot = t3d.axangles.axangle2mat([0, 0, 1], -0.01)
                else:
                    raise ValueError(f"Invalid arms_tag: {arms_tag}")

                T_rot = t3d.affines.compose([0, 0, 0], rot, [1, 1, 1])
                T_new = T_rot @ T_bias @ T_target
                target_pose_p = T_new[:3, 3]
                target_pose_q = t3d.quaternions.mat2quat(T_new[:3, :3])

            goal_pose_of_ee = CuroboPose.from_list(list(target_pose_p) + list(target_pose_q))
            joint_indices = [self.all_joints.index(name) for name in self.active_joints_name if name in self.all_joints]
            joint_angles = [curr_joint_pos[index] for index in joint_indices]
            joint_angles = [round(angle, 5) for angle in joint_angles]  # avoid the precision problem
            start_joint_states = JointState.from_position(
                torch.tensor(joint_angles).cuda().reshape(1, -1),
                joint_names=self.active_joints_name,
            )
            # plan
            plan_config = MotionGenPlanConfig(max_attempts=10)
            if constraint_pose is not None:
                pose_cost_metric = PoseCostMetric(
                    hold_partial_pose=True,
                    hold_vec_weight=self.motion_gen.tensor_args.to_device(constraint_pose),
                )
                plan_config.pose_cost_metric = pose_cost_metric

            result = self.motion_gen.plan_single(start_joint_states, goal_pose_of_ee, plan_config)

            # output
            res_result = dict()
            if result.success.item() == False:
                res_result["status"] = "Fail"
                return res_result
            else:
                res_result["status"] = "Success"
                res_result["position"] = np.array(result.interpolated_plan.position.to("cpu"))
                res_result["velocity"] = np.array(result.interpolated_plan.velocity.to("cpu"))
                return res_result

        def plan_batch(
            self,
            curr_joint_pos,
            target_gripper_pose_list,
            constraint_pose=None,
            arms_tag=None,
        ):
            """
            Plan a batch of trajectories for multiple target poses.

            Input:
                - curr_joint_pos: List of current joint angles (1 x n)
                - target_gripper_pose_list: List of target poses [sapien.Pose, sapien.Pose, ...]

            Output:
                - result['status']: numpy array of string values indicating "Success"/"Fail" for each pose
                - result['position']: numpy array of joint positions with shape (n x m x l)
                  where n is number of target poses, m is number of waypoints, l is number of joints
                - result['velocity']: numpy array of joint velocities with same shape as position
            """

            num_poses = len(target_gripper_pose_list)
            # transformation from world to arm's base
            world_base_pose = np.concatenate([
                np.array(self.robot_origion_pose.p),
                np.array(self.robot_origion_pose.q),
            ])
            poses_list = []
            for target_gripper_pose in target_gripper_pose_list:
                world_target_pose = np.concatenate([np.array(target_gripper_pose.p), np.array(target_gripper_pose.q)])
                base_target_pose_p, base_target_pose_q = self._trans_from_world_to_base(world_base_pose, world_target_pose)

                if not ("aloha-agilex" in self.yml_path):
                    base_target_pose_p[0] += self.frame_bias[0]
                    base_target_pose_p[1] += self.frame_bias[1]
                    base_target_pose_p[2] += self.frame_bias[2]
                else: # patch for aloha-agilex
                    T_target = t3d.affines.compose(base_target_pose_p, t3d.quaternions.quat2mat(base_target_pose_q), [1, 1, 1])
                    T_bias = t3d.affines.compose(self.frame_bias, np.eye(3), [1, 1, 1])

                    if arms_tag == "left":
                        rot = t3d.axangles.axangle2mat([0, 0, 1], -0.02)
                    elif arms_tag == "right":
                        rot = t3d.axangles.axangle2mat([0, 0, 1], -0.01)
                    else:
                        raise ValueError(f"Invalid arms_tag: {arms_tag}")

                    T_rot = t3d.affines.compose([0, 0, 0], rot, [1, 1, 1])
                    T_new = T_rot @ T_bias @ T_target
                    base_target_pose_p = T_new[:3, 3]
                    base_target_pose_q = t3d.quaternions.mat2quat(T_new[:3, :3])

                base_target_pose_list = list(base_target_pose_p) + list(base_target_pose_q)
                poses_list.append(base_target_pose_list)

            poses_cuda = torch.tensor(poses_list, dtype=torch.float32).cuda()
            goal_pose_of_ee = CuroboPose(poses_cuda[:, :3], poses_cuda[:, 3:])
            joint_indices = [self.all_joints.index(name) for name in self.active_joints_name if name in self.all_joints]
            joint_angles = [curr_joint_pos[index] for index in joint_indices]
            joint_angles = [round(angle, 5) for angle in joint_angles]  # avoid the precision problem
            joint_angles_cuda = (torch.tensor(joint_angles, dtype=torch.float32).cuda().reshape(1, -1))
            joint_angles_cuda = torch.cat([joint_angles_cuda] * num_poses, dim=0)
            start_joint_states = JointState.from_position(joint_angles_cuda, joint_names=self.active_joints_name)
            # plan
            plan_config = MotionGenPlanConfig(max_attempts=10)
            if constraint_pose is not None:
                pose_cost_metric = PoseCostMetric(
                    hold_partial_pose=True,
                    hold_vec_weight=self.motion_gen.tensor_args.to_device(constraint_pose),
                )
                plan_config.pose_cost_metric = pose_cost_metric

            try:
                result = self.motion_gen_batch.plan_batch(start_joint_states, goal_pose_of_ee, plan_config)
            except Exception as e:
                return {"status": ["Failure" for i in range(10)]}

            # output
            res_result = dict()
            # Convert boolean success values to "Success"/"Failure" strings
            success_array = result.success.cpu().numpy()
            status_array = np.array(["Success" if s else "Failure" for s in success_array], dtype=object)
            res_result["status"] = status_array

            if np.all(res_result["status"] == "Failure"):
                return res_result

            res_result["position"] = np.array(result.interpolated_plan.position.to("cpu"))
            res_result["velocity"] = np.array(result.interpolated_plan.velocity.to("cpu"))
            return res_result

        def plan_grippers(self, now_val, target_val):
            num_step = 200
            dis_val = target_val - now_val
            step = dis_val / num_step
            res = {}
            vals = np.linspace(now_val, target_val, num_step)
            res["num_step"] = num_step
            res["per_step"] = step
            res["result"] = vals
            return res

        def _trans_from_world_to_base(self, base_pose, target_pose):
            '''
                transform target pose from world frame to base frame
                base_pose: np.array([x, y, z, qw, qx, qy, qz])
                target_pose: np.array([x, y, z, qw, qx, qy, qz])
            '''
            base_p, base_q = base_pose[0:3], base_pose[3:]
            target_p, target_q = target_pose[0:3], target_pose[3:]
            rel_p = target_p - base_p
            wRb = t3d.quaternions.quat2mat(base_q)
            wRt = t3d.quaternions.quat2mat(target_q)
            result_p = wRb.T @ rel_p
            result_q = t3d.quaternions.mat2quat(wRb.T @ wRt)
            return result_p, result_q
    
except Exception:
    # CuRobo is optional; MPLib is the fallback backend on AMD/ROCm.
    CuroboPlanner = None


# ********************** MplibPlanner **********************
class MplibPlanner:
    # links=None, joints=None
    def __init__(
        self,
        urdf_path,
        srdf_path,
        move_group,
        robot_origion_pose,
        robot_entity,
        planner_type="mplib_RRT",
        scene=None,
    ):
        super().__init__()
        ta.setup_logging("CRITICAL")  # hide logging

        links = [link.get_name() for link in robot_entity.get_links()]
        joints = [joint.get_name() for joint in robot_entity.get_active_joints()]

        if scene is None:
            self.planner = mplib.Planner(
                urdf=urdf_path,
                srdf=srdf_path,
                move_group=move_group,
                user_link_names=links,
                user_joint_names=joints,
                use_convex=False,
            )
            self.planner.set_base_pose(robot_origion_pose)
        else:
            planning_world = SapienPlanningWorld(scene, [robot_entity])
            self.planner = SapienPlanner(planning_world, move_group)

        vel_raw = os.environ.get("ROBOTWIN_MPLIB_VEL_LIMIT")
        acc_raw = os.environ.get("ROBOTWIN_MPLIB_ACC_LIMIT")
        if vel_raw is not None or acc_raw is not None:
            n_move = len(self.planner.move_group_joint_indices)
            if vel_raw is not None:
                self.planner.joint_vel_limits = np.full(n_move, float(vel_raw), dtype=float)
            if acc_raw is not None:
                self.planner.joint_acc_limits = np.full(n_move, float(acc_raw), dtype=float)

        self.planner_type = planner_type
        self.plan_step_lim = 2500
        self.TOPP = self.planner.TOPP

    def show_info(self):
        print("joint_limits", self.planner.joint_limits)
        print("joint_acc_limits", self.planner.joint_acc_limits)

    def plan_pose(
        self,
        now_qpos,
        target_pose,
        use_point_cloud=False,
        use_attach=False,
        arms_tag=None,
        try_times=2,
        log=True,
    ):
        result = {}
        result["status"] = "Fail"

        now_try_times = 1
        while result["status"] != "Success" and now_try_times < try_times:
            result = self.planner.plan_pose(
                goal_pose=target_pose,
                current_qpos=np.array(now_qpos),
                time_step=1 / 250,
                planning_time=5,
                # rrt_range=0.05
                # =================== mplib 0.1.1 ===================
                # use_point_cloud=use_point_cloud,
                # use_attach=use_attach,
                # planner_name="RRTConnect"
            )
            now_try_times += 1

        if result["status"] != "Success":
            if log:
                print(f"\n {arms_tag} arm planning failed ({result['status']}) !")
        else:
            n_step = result["position"].shape[0]
            if n_step > self.plan_step_lim:
                if log:
                    print(f"\n {arms_tag} arm planning wrong! (step = {n_step})")
                result["status"] = "Fail"

        return result

    def plan_screw(
        self,
        now_qpos,
        target_pose,
        use_point_cloud=False,
        use_attach=False,
        arms_tag=None,
        log=False,
    ):
        """
        Interpolative planning with screw motion.
        Will not avoid collision and will fail if the path contains collision.
        """
        result = self.planner.plan_screw(
            goal_pose=target_pose,
            current_qpos=now_qpos,
            time_step=1 / 250,
            # =================== mplib 0.1.1 ===================
            # use_point_cloud=use_point_cloud,
            # use_attach=use_attach,
        )

        # plan fail
        if result["status"] != "Success":
            if log:
                print(f"\n {arms_tag} arm planning failed ({result['status']}) !")
            # return result
        else:
            n_step = result["position"].shape[0]
            # plan step lim
            if n_step > self.plan_step_lim:
                if log:
                    print(f"\n {arms_tag} arm planning wrong! (step = {n_step})")
                result["status"] = "Fail"

        return result

    def plan_path(
        self,
        now_qpos,
        target_pose,
        use_point_cloud=False,
        use_attach=False,
        arms_tag=None,
        log=True,
    ):
        """
        Interpolative planning with screw motion.
        Will not avoid collision and will fail if the path contains collision.
        """
        if self.planner_type == "mplib_RRT":
            result = self.plan_pose(
                now_qpos,
                target_pose,
                use_point_cloud,
                use_attach,
                arms_tag,
                try_times=10,
                log=log,
            )
        elif self.planner_type == "mplib_screw":
            result = self.plan_screw(now_qpos, target_pose, use_point_cloud, use_attach, arms_tag, log)

        return result

    def plan_grippers(self, now_val, target_val):
        num_step = 200  # TODO
        dis_val = target_val - now_val
        per_step = dis_val / num_step
        res = {}
        vals = np.linspace(now_val, target_val, num_step)
        res["num_step"] = num_step
        res["per_step"] = per_step  # dis per step
        res["result"] = vals
        return res

# ********************** MplibWrapperPlanner **********************

# A wrapper that mimics CuroboPlanner interface but uses mplib internally

class MplibWrapperPlanner(MplibPlanner):
    """
    A wrapper planner that mimics CuroboPlanner interface but uses mplib internally.
    This allows using mplib with the same interface as CuroboPlanner.
    """
    def __init__(
        self,
        robot_origion_pose,
        active_joints_name,
        all_joints,
        urdf_path=None,
        srdf_path=None,
        move_group=None,
        robot_entity=None,
        planner_type="mplib_RRT",
        scene=None,
        use_cartesian=False,
        collision_mode=None,
    ):
        super().__init__(urdf_path, srdf_path, move_group, robot_origion_pose, robot_entity, planner_type, scene)
        ta.setup_logging("CRITICAL")  # hide logging

        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        self.scene_for_planning = scene
        self.robot_for_planning = robot_entity
        self.use_cartesian = bool(use_cartesian)
        self.collision_mode = collision_mode or os.environ.get("ROBOTWIN_MPLIB_COLLISION", "none")
        if self.collision_mode not in ("scene", "table", "none"):
            raise ValueError(f"Unsupported ROBOTWIN_MPLIB_COLLISION mode: {self.collision_mode}")
        self._planning_objects_synced = False

    def _sync_planning_world(self):
        """Populate the planning world after the task has loaded static actors.

        Base_Task creates the planner in load_robot() before load_actors(), and
        Mplib's SapienPlanningWorld snapshots scene actors at construction.
        Re-sync on first plan so benches/chutes/crates added later are visible.
        Dynamic task objects are deliberately excluded; SAPIEN physics handles
        them, while static obstacles guide collision-aware path planning.
        """
        if self.scene_for_planning is None or self._planning_objects_synced:
            return
        world = self.planner.planning_world
        for name in list(world.get_object_names()):
            world.remove_object(name)
        if self.collision_mode in ("scene", "table"):
            scene = self.scene_for_planning
            entities = scene.get_entities() if hasattr(scene, "get_entities") else scene.get_all_actors()
            for entity in entities:
                if self.collision_mode == "table" and entity.name not in ("table", "wall", "ground"):
                    continue
                comp = entity.find_component_by_type(PhysxRigidStaticComponent)
                if comp is None:
                    continue
                fcl = world.convert_physx_component(comp)
                if fcl is not None:
                    world.add_object(fcl)
        if self.collision_mode in ("scene", "none"):
            # The upstream CuRobo setup used simplified collision spheres and
            # did not reject detailed mesh self-collisions. Keep robot-vs-world
            # checks in "scene" mode while allowing robot self-overlap.
            link_names = [link.get_name() for link in self.robot_for_planning.get_links()]
            acm = world.get_allowed_collision_matrix()
            acm.set_entry(link_names, link_names, True)
        self._planning_objects_synced = True

    @staticmethod
    def _slerp(q0, q1, t):
        q0 = np.asarray(q0, dtype=float); q1 = np.asarray(q1, dtype=float)
        q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1, dot = -q1, -dot
        if dot > 0.9995:
            q = q0 + t * (q1 - q0)
            return q / np.linalg.norm(q)
        theta0 = math.acos(min(1.0, max(-1.0, dot)))
        theta = theta0 * t
        q2 = q1 - dot * q0
        q2 = q2 / np.linalg.norm(q2)
        return np.cos(theta) * q0 + np.sin(theta) * q2

    def _plan_cartesian_path(self, current_qpos, goal_pose, move_idx, continuous, limits, ik_mask):
        """Straight-line Cartesian IK path used before joint-space RRT fallback.

        CuRobo's task-space optimizer guided the original expert along smooth
        end-effector motions. A free joint-space RRT can take an arc through a
        chute rail; this helper follows a Cartesian translation/slerp with
        local IK seeds and rejects any branch outside the safe joint range.
        """
        try:
            import transforms3d as t3d
            self.planner.robot.set_qpos(np.asarray(current_qpos, dtype=float), True)
            pin = self.planner.pinocchio_model
            pin.compute_forward_kinematics(np.asarray(current_qpos, dtype=float))
            link_idx = self.planner.link_name_2_idx[self.planner.move_group]
            start = pin.get_link_pose(link_idx)
            sp, sq = np.asarray(start.p, dtype=float), np.asarray(start.q, dtype=float)
            gp, gq = np.asarray(goal_pose.p, dtype=float), np.asarray(goal_pose.q, dtype=float)
            R0 = t3d.quaternions.quat2mat(sq)
            R1 = t3d.quaternions.quat2mat(gq)
            angle = float(np.arccos(np.clip((np.trace(R0.T @ R1) - 1.0) / 2.0, -1.0, 1.0)))
            dist = float(np.linalg.norm(gp - sp))
            steps = max(4, min(80, int(np.ceil(max(dist / 0.01, angle / 0.08)))))
            prev = np.asarray(current_qpos, dtype=float).copy()
            path = []
            safe = 1.5 * math.pi
            for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
                wp_p = sp + (gp - sp) * t
                wp_q = self._slerp(sq, gq, t)
                wp = mplib.pymp.Pose(wp_p, wp_q)
                q_next, ok, _ = pin.compute_IK_CLIK(link_idx, wp, prev, ik_mask)
                if not ok:
                    return None
                q_next = np.asarray(q_next, dtype=float).reshape(-1).copy()
                q_next[ik_mask] = prev[ik_mask]
                for local, j in enumerate(move_idx):
                    if continuous[local]:
                        delta = (q_next[j] - prev[j] + math.pi) % (2 * math.pi) - math.pi
                        q_next[j] = prev[j] + delta
                        if abs(q_next[j]) > safe:
                            return None
                    elif not (limits[local, 0] - 1e-4 <= q_next[j] <= limits[local, 1] + 1e-4):
                        return None
                path.append(q_next[move_idx].copy())
                prev = q_next
            path = np.asarray(path, dtype=float)
            try:
                times, pos, vel, acc, duration = self.planner.TOPP(path, 1 / 250)
            except Exception:
                return None
            if len(pos) > self.plan_step_lim:
                return None
            return {"status": "Success", "time": times, "position": np.asarray(pos, dtype=float),
                    "velocity": np.asarray(vel, dtype=float), "acceleration": np.asarray(acc, dtype=float),
                    "duration": duration, "plan_method": "cartesian"}
        except Exception as exc:
            if os.environ.get("ROBOTWIN_MPLIB_DEBUG") == "1":
                print(f"[mplib] cartesian fallback: {exc!r}", flush=True)
            return None

    def _plan_pose_with_closest_ik(self, current_qpos, pose_obj, arms_tag=None, try_times=10):
        """Plan a world-frame pose while keeping continuous joints canonical.

        MPLib 0.2.1 wraps revolute IK goals into [q_min, q_min + 2*pi), which
        for ALOHA's placeholder [-10, 10] limits is [-10, -3.7168). Repeated
        motions can therefore drift several turns even though the physical
        pose is valid. Canonicalize every candidate solution to [-pi, pi],
        choose the one nearest the current joints, and reject any planned path
        that leaves the safe +/-1.5*pi window.
        """
        self._sync_planning_world()
        self._sync_planning_world()
        goal_pose = self.planner._transform_goal_to_wrt_base(pose_obj)
        move_idx = np.asarray(self.planner.move_group_joint_indices, dtype=int)
        limits = np.asarray(self.planner.joint_limits, dtype=float)[move_idx]
        continuous = (limits[:, 1] - limits[:, 0]) > (2 * math.pi - 1e-3)
        current = np.asarray(current_qpos, dtype=float).reshape(-1)
        current_move = current[move_idx]
        safe = 1.5 * math.pi
        # Hold every non-move-group joint (other arm, wheels, gripper, ...)
        # at its measured value. Without this mask MPLib randomizes all 38
        # articulation joints while solving a six-joint arm IK.
        ik_mask = np.ones(current.size, dtype=bool)
        ik_mask[move_idx] = False
        if self.use_cartesian:
            cartesian = self._plan_cartesian_path(current, goal_pose, move_idx, continuous, limits, ik_mask)
            if cartesian is not None:
                return cartesian
        result = {"status": "Fail"}
        for _ in range(try_times):
            status, candidates = self.planner.IK(
                goal_pose, current, mask=ik_mask, return_closest=False, n_init_qpos=20,
            )
            if status != "Success" or candidates is None:
                result = {"status": status}
                continue
            canonical = []
            for candidate in candidates:
                goal = np.asarray(candidate, dtype=float).reshape(-1).copy()
                if goal.size != len(self.planner.joint_limits):
                    continue
                goal_move = goal[move_idx]
                goal_move[continuous] = (goal_move[continuous] + math.pi) % (2 * math.pi) - math.pi
                goal[move_idx] = goal_move
                # Prefer the candidate whose canonical joint branch is closest
                # to the current measured pose.
                canonical.append((float(np.linalg.norm(goal_move - current_move)), goal))
            canonical.sort(key=lambda item: item[0])
            for _, goal in canonical[:4]:
                trial = self.planner.plan_qpos(
                    [goal], current, time_step=1 / 250, rrt_range=0.1, planning_time=2.0,
                    fix_joint_limits=True, simplify=True,
                )
                if trial.get("status") != "Success":
                    result = {"status": trial.get("status", "Fail")}
                    continue
                position = np.asarray(trial["position"], dtype=float)
                if position.shape[0] > self.plan_step_lim:
                    result = {"status": "Fail: path exceeds step limit"}
                    continue
                if np.max(np.abs(position)) > safe + 1e-4:
                    print(f"[mplib] rejecting wrapped path arm={arms_tag} "
                          f"min={np.round(position.min(axis=0), 3).tolist()} "
                          f"max={np.round(position.max(axis=0), 3).tolist()}", flush=True)
                    result = {"status": "Fail: wrapped path"}
                    continue
                trial["position"] = position
                trial["velocity"] = np.asarray(trial["velocity"], dtype=float)
                trial["plan_method"] = "rrt"
                return trial
        return result

    def plan_path(
        self,
        curr_joint_pos,
        target_gripper_pose,
        constraint_pose=None,
        arms_tag=None,
    ):
        """Plan a single path"""

        pose_list = list(target_gripper_pose.p) + list(target_gripper_pose.q)
        pose_obj = mplib.pymp.Pose(pose_list[:3], pose_list[3:])

        # MPLib 0.2.1 / SapienPlanner requires the full articulation qpos
        # (including inactive/non-move-group joints); it extracts the move group itself.
        joint_angles_array = np.asarray(curr_joint_pos, dtype=float).reshape(-1)

        result = self._plan_pose_with_closest_ik(joint_angles_array, pose_obj, arms_tag=arms_tag)

        # Ensure result format matches CuroboPlanner output
        if result.get("status") == "Success":
            if not isinstance(result.get("position"), np.ndarray):
                result["position"] = np.array(result["position"])
            if not isinstance(result.get("velocity"), np.ndarray):
                result["velocity"] = np.array(result["velocity"])

        return result

    def plan_batch(
        self,
        curr_joint_pos,
        target_gripper_pose_list,
        constraint_pose=None,
        arms_tag=None
    ):
        """Plan multiple paths - matching CuroboPlanner's interface"""

        poses_list = []
        for i, target_gripper_pose in enumerate(target_gripper_pose_list):
            # 直接使用原始位姿
            pose_list = list(target_gripper_pose.p) + list(target_gripper_pose.q)
            poses_list.append(pose_list)

        # Map move-group joints back into full articulation qpos after each success.
        joint_indices = [self.all_joints.index(name) for name in self.active_joints_name
                         if name in self.all_joints]
        current_qpos = np.asarray(curr_joint_pos, dtype=float).reshape(-1)

        # Plan for each pose
        results = {
            "status": [],
            "position": [],
            "velocity": []
        }

        for i, pose in enumerate(poses_list):
            pose_obj = mplib.pymp.Pose(pose[:3], pose[3:])

            result = self._plan_pose_with_closest_ik(current_qpos.copy(), pose_obj, arms_tag=arms_tag)

            results["status"].append("Success" if result["status"] == "Success" else "Failure")
            if result["status"] == "Success":
                results["position"].append(result["position"])
                results["velocity"].append(result["velocity"])
                if i + 1 < len(poses_list):
                    next_qpos = current_qpos.copy()
                    next_qpos[joint_indices] = np.asarray(result["position"])[-1]
                    current_qpos = next_qpos
            else:
                results["position"].append(np.array([]))
                results["velocity"].append(np.array([]))

        # Convert to proper format
        results["status"] = np.array(results["status"], dtype=object)
        results["position"] = np.array(results["position"], dtype=object)
        results["velocity"] = np.array(results["velocity"], dtype=object)

        return results
