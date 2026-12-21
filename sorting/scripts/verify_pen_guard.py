#!/usr/bin/env python
"""专家预检：验证 play_once 专家轨迹在新 pen_guard 穿模检测下全部通过。

用法:
    python scripts/verify_pen_guard.py [--full] [--task TASK] [--seeds 1]
默认: 4 场景 x 评测固定 5 seed(索引 0,10,20,30,40)。
--full: 各场景全 80 采集 seed。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import argparse
import importlib
import time
import traceback
import yaml

from envs import _GLOBAL_CONFIGS as G

SCENES = [
    "crate_transfer_by_instruction",
    "shelf_pick_by_instruction",
    "sort_goods_from_shelf_into_crate",
    "shelf_seed_by_color",
]
FIXED_INDICES = (0, 10, 20, 30, 40)


def load_args(task):
    with open(os.path.join(G.CONFIGS_PATH, "scene_verify.yml"), "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = task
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
    return args


def seed_list(task, full):
    with open(os.path.join(ROOT, "seeds", f"{task}_seed.txt")) as f:
        seeds = [int(x) for x in f.read().split()]
    if full:
        return seeds
    return [seeds[i] for i in FIXED_INDICES]


def run_one(task, seed):
    args = load_args(task)
    mod = importlib.import_module(f"envs.{task}")
    env = getattr(mod, task)()
    try:
        env.setup_demo(now_ep_num=seed, seed=seed, **args)
        env.play_once()
        ok = env.check_success()
        pens = getattr(env, "pen_events", [])
        # failing judgement events are the ones over the limit; just summarise counts
        worst = max((float(e[3]) for e in pens), default=0.0)
        unst = sorted({(e[1], e[2]) for e in pens if e[2] not in
                       {s[0] for s in getattr(env, "pen_statics", [])}})
        loaded = len(getattr(env, "pen_statics", []))
        return ok, loaded, len(pens), round(worst, 4), unst
    finally:
        try:
            env.close_env()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--task", choices=SCENES, default=None)
    a = ap.parse_args()
    tasks = [a.task] if a.task else SCENES

    total_pass = total_fail = 0
    lines = []
    for task in tasks:
        seeds = seed_list(task, a.full)
        t0 = time.time()
        task_pass = task_fail = 0
        for seed in seeds:
            t1 = time.time()
            try:
                ok, loaded, npen, worst, unst = run_one(task, seed)
                status = "PASS" if ok else "FAIL"
                if ok:
                    task_pass += 1
                else:
                    task_fail += 1
                ev = f" pen_events={npen} worst={worst}"
                if unst:
                    ev += f" goods_overlap={unst[0][0]}-{unst[0][1]}"
                msg = f"[{status}] {task} seed={seed} statics={loaded}{ev} ({time.time()-t1:.0f}s)"
            except Exception:
                task_fail += 1
                msg = f"[ERR ] {task} seed={seed}\n{traceback.format_exc()}"
            print(msg)
            lines.append(msg)
        total_pass += task_pass
        total_fail += task_fail
        print(f"== {task}: pass={task_pass}/{len(seeds)} fail={task_fail} ({time.time()-t0:.0f}s)")
    print(f"TOTAL: pass={total_pass} fail={total_fail}")


if __name__ == "__main__":
    main()