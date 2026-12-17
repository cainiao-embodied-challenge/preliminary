#!/usr/bin/env python
"""场景复现冒烟验证：载入场景(机械臂+固定物体+相机)，渲染全部相机一帧保存 PNG。

用法:
    python scene_smoke.py <task> [seed]
例:
    python scene_smoke.py shelf_seed_by_color 0

输出:
    smoke_out/<task>/seed<N>/*.png      全部相机的 RGB 渲染帧
    控制台打印场景几何摘要(货物尺寸/位置、货架层高、箱体尺寸)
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
    "crate_transfer_by_instruction",
    "shelf_pick_by_instruction",
    "sort_goods_from_shelf_into_crate",
    "shelf_seed_by_color",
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
    print(f"[smoke] scene ready: task={a.task} seed={a.seed} table_top={env.table_top:.3f}")

    env._update_render()
    env.cameras.update_picture()
    rgba = env.cameras.get_rgba()

    outdir = os.path.join(ROOT, "smoke_out", a.task, f"seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)
    for name, d in rgba.items():
        img = d["rgba"][:, :, :3]
        cv2.imwrite(os.path.join(outdir, f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"[smoke] saved {name}.png {img.shape}")


    goods = getattr(env, "goods", [])
    goods_half = getattr(env, "GOODS", {})
    print(f"[smoke] goods={len(goods)}")
    for g in goods:
        p = g["actor"].get_pose().p
        kind = g.get("kind", "?")
        half = goods_half.get(kind, {}).get("half", None)
        print(f"        {kind:<16} pos={np.round(p, 3)} half={half}")
    if hasattr(env, "layer_top"):
        print(f"[smoke] shelf layer_top={env.layer_top}")
    if hasattr(env, "CRATE_CENTER"):
        print(f"[smoke] crate center={env.CRATE_CENTER}")
    env.close_env()
    print("[smoke] OK: 复现场景验证通过，请检查 smoke_out 目录下各相机 PNG")


if __name__ == "__main__":
    main()
