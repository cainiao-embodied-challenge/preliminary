#!/usr/bin/env python
"""场景复现冒烟验证：载入场景(机械臂+传送带+包裹+相机)，渲染全部相机一帧保存 PNG。

用法:
    python scene_smoke.py <task> [seed]
例:
    python scene_smoke.py place_parcels_conveyor 0

输出:
    smoke_out/<task>/seed<N>/*.png      全部相机的 RGB 渲染帧
    控制台打印场景几何摘要(包裹数量/位置/朝向)
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import argparse
import importlib
import yaml
import cv2
import numpy as np

from envs import _GLOBAL_CONFIGS as G

SCENES = [
    "place_parcels_conveyor",
    "place_parcel_single",
    "place_parcels_nolabel",
    "place_parcels_same",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=SCENES)
    ap.add_argument("seed", type=int, nargs="?", default=0)
    a = ap.parse_args()

    with open(os.path.join(G.CONFIGS_PATH, "scene_verify.yml"), "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = a.task
    with open(os.path.join(G.CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb = yaml.safe_load(f)
    robot_file = emb[args["embodiment"][0]]["file_path"]
    args["left_robot_file"] = robot_file
    args["right_robot_file"] = robot_file
    args["dual_arm_embodied"] = True
    args["embodiment_name"] = args["embodiment"][0]
    with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    args["left_embodiment_config"] = robot_cfg
    args["right_embodiment_config"] = robot_cfg

    mod = importlib.import_module(f"envs.{a.task}")
    env = getattr(mod, a.task)()
    env.setup_demo(now_ep_num=a.seed, seed=a.seed, **args)
    print(f"[smoke] scene ready: task={a.task} seed={a.seed}")

    env._update_render()
    env.cameras.update_picture()
    rgba = env.cameras.get_rgba()

    outdir = os.path.join(ROOT, "smoke_out", a.task, f"seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)
    for name, d in rgba.items():
        img = d["rgba"][:, :, :3]
        cv2.imwrite(os.path.join(outdir, f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"[smoke] saved {name}.png {img.shape}")

    parcels = getattr(env, "parcels", [])
    print(f"[smoke] parcels={len(parcels)}")
    for i, p in enumerate(parcels):
        pose = p.get_pose()
        print(f"[smoke] parcel{i} pos={np.round(pose.p, 4).tolist()} q={np.round(pose.q, 4).tolist()}")
    env.close_env()
    print("[smoke] OK", flush=True)


if __name__ == "__main__":
    import torch.multiprocessing as mp

    mp.set_start_method("spawn", force=True)
    main()