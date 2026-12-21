"""palletizing_v3 评测侧计分引擎（环境/资产冻结，仅评测层）。

职责（全部非侵入，只读 env 公开 API + 运行时 monkeypatch）：
  * install_no_early_stop(task, cfg)：拦截 env `_fail` 的 4 个过程闸（碰撞/失封/带箱交付/源垛位移），
    只记 fault 统计、不置 done；time_limit / stable_success / expert 错误照常终止。
    natural_collision（默认 True）另放行 take_action 的碰撞否决：去掉人为冻结物理的系统干预，
    让 PhysX 自然接触力裁决碰撞（遵循自然规律），不覆盖策略指令。
    env 文件/物理/资产零改动 —— 这是冻结 env 下"关早停/去干预"的唯一途径（take_action 在 done 时 raise）。
  * settle_wait(task, cfg)：结算前静止等待窗，待纸箱稳定（直接步进物理，不前进 episode tick）。
  * score_scene(task, variant, cfg)：以终态几何计过程分（逐箱）+ 任务分（完成/合规/空间 3 子分）。
  * 等权聚合 helper。

几何复用 envs/palletizing_v3/metrics.py 的 _corners/_clip/_area/_coverage/_union_area（只读加载，不改 env）。
配置常量见 eval_cfg/pallet_v3_scoring.yaml（ScoringConfig 默认 + YAML 覆盖）。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import importlib.util
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent
_METRICS_PATH = _ROOT / 'envs/palletizing_v3/metrics.py'
_spec = importlib.util.spec_from_file_location('pallet_v3_metrics_ro', _METRICS_PATH)
_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metrics)
_corners = _metrics._corners
_clip = _metrics._clip
_area = _metrics._area
_coverage = _metrics._coverage
_union_area = _metrics._union_area

# 过程闸：可恢复局部失误，不提前终止（仅记 fault）。time_limit/stable_success/expert 错误不在此列。
PROCESS_GATES = frozenset({
    'motion_collision', 'suction_seal_lost', 'delivery_while_attached', 'source_stack_displacement',
})


@dataclass
class ScoringConfig:
    w_process: float = 0.5
    w_task: float = 0.5
    w_completion: float = 1.0 / 3.0
    w_compliance: float = 1.0 / 3.0
    w_space: float = 1.0 / 3.0
    w_space_height: float = 0.5
    w_space_footprint: float = 0.5
    tilt_tol_rad: float = 0.07
    boundary_tol_m: float = 0.002
    linear_vel_tol: float = 0.02
    angular_vel_tol: float = 0.1
    projection_full_eps: float = 1e-7
    settle_wait_seconds: float = 1.0
    veto_iteration_cap: int = 3
    space_enabled: bool = True
    natural_collision: bool = True


def load_scoring_config(path=None) -> ScoringConfig:
    cfg = ScoringConfig()
    path = Path(path) if path else _ROOT / 'eval_cfg/pallet_v3_scoring.yaml'
    if not path.is_file():
        return cfg
    import yaml
    doc = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    w = doc.get('weights', {}) or {}
    t = doc.get('tolerances', {}) or {}
    s = doc.get('settlement', {}) or {}
    sp = doc.get('space', {}) or {}
    cfg.w_process = float(w.get('process', cfg.w_process))
    cfg.w_task = float(w.get('task', cfg.w_task))
    cfg.w_completion = float(w.get('completion', cfg.w_completion))
    cfg.w_compliance = float(w.get('compliance', cfg.w_compliance))
    cfg.w_space = float(w.get('space', cfg.w_space))
    cfg.w_space_height = float(w.get('space_height', cfg.w_space_height))
    cfg.w_space_footprint = float(w.get('space_footprint', cfg.w_space_footprint))
    cfg.tilt_tol_rad = float(t.get('tilt_tol_rad', cfg.tilt_tol_rad))
    cfg.boundary_tol_m = float(t.get('boundary_tol_m', cfg.boundary_tol_m))
    cfg.linear_vel_tol = float(t.get('linear_vel_tol', cfg.linear_vel_tol))
    cfg.angular_vel_tol = float(t.get('angular_vel_tol', cfg.angular_vel_tol))
    cfg.projection_full_eps = float(t.get('projection_full_eps', cfg.projection_full_eps))
    cfg.settle_wait_seconds = float(s.get('settle_wait_seconds', cfg.settle_wait_seconds))
    cfg.veto_iteration_cap = int(s.get('veto_iteration_cap', cfg.veto_iteration_cap))
    cfg.natural_collision = bool(s.get('natural_collision', cfg.natural_collision))
    cfg.space_enabled = bool(sp.get('enabled', cfg.space_enabled))
    return cfg


def install_no_early_stop(task, cfg=None):
    """评测侧运行时拦截 _fail：过程闸只记 fault 不置 done。env 文件不动。

    natural_collision（cfg.natural_collision，默认 True）：放行 take_action 的碰撞否决。
    原否决 `if collision_guard.check(commands): return True` 会人为冻结物理（tick 不增、
    obs 不变），使策略反复下同一碰撞指令而死锁——这本身是系统干预。放行后让 PhysX 自然
    接触力裁决碰撞（遵循自然规律），物理照常步进、obs 变化、策略得以自适应继续。不覆盖
    策略任何指令，不改 env 文件/URDF/PhysX/密封逻辑。碰撞仍按上升沿非侵入记录。

    仅施加于计分的策略 episode（专家预检之后）。策略 episode 不调用 collision_guard.plan，
    故放行 check 只去掉 take_action:298 的否决，不影响专家规划（plan 内部亦调用 check）。
    """
    if getattr(task, '_no_early_stop_installed', False):
        return task
    original_fail = task._fail
    faults: list = []
    task._process_faults = faults

    def _fail(code, **details):
        if code in PROCESS_GATES:
            faults.append({'code': code, 'tick': task.ticks, 'phase': task.phase})
            task._event('process_fault', fault=code, tick=task.ticks)
            return
        original_fail(code, **details)

    task._fail = _fail

    natural = True if cfg is None else bool(getattr(cfg, 'natural_collision', True))
    guard = getattr(task, 'collision_guard', None)
    if natural and guard is not None:
        original_check = guard.check
        in_collision = [False]

        def check(q):
            collisions = original_check(q)
            now = bool(collisions)
            if now and not in_collision[0]:
                faults.append({'code': 'motion_collision', 'tick': task.ticks, 'phase': task.phase})
                task._event('process_fault', fault='motion_collision', tick=task.ticks)
            in_collision[0] = now
            return []  # 放行否决：take_action 照常步进物理，由 PhysX 接触力处理碰撞

        guard.check = check

    task._no_early_stop_installed = True
    return task


def process_fault_stats(task) -> dict:
    faults = getattr(task, '_process_faults', []) or []
    return dict(sorted(Counter(f['code'] for f in faults).items()))


def settle_wait(task, cfg: ScoringConfig):
    """结算前静止等待：直接步进物理让纸箱稳定，不前进 episode tick、不触发 done。"""
    if task.robot is None or task.world is None:
        return
    hz = int(task.config['control_hz'])
    sub = int(task.config['physics_hz']) // hz
    n = max(0, round(cfg.settle_wait_seconds * hz))
    for _ in range(n):
        for _ in range(sub):
            task.robot.step(task.world.boxes)
            task.world.conveyor.step(task.robot.held)
            task.scene.step()


def loop_limit(task, cfg: ScoringConfig, max_ticks=None) -> int:
    base = max_ticks or int(task.config.get('limits', {}).get('max_ticks', 60000)) + 2
    return int(base) * max(1, int(cfg.veto_iteration_cap))


def _boundary_excursion(footprint, pallets) -> float:
    """footprint 角点超出最近托盘边的最大距离（米）；托盘轴对齐。"""
    fp = np.asarray(footprint, dtype=float)
    best = float('inf')
    for p in pallets:
        c = np.asarray(p.center, dtype=float)
        sz = np.asarray(p.size, dtype=float)
        lo, hi = c[:2] - sz[:2] / 2, c[:2] + sz[:2] / 2
        outside = np.maximum(np.maximum(lo - fp, fp - hi), 0.0)
        best = min(best, float(outside.max()))
    return 0.0 if best == float('inf') else best


def _clamp01(x) -> float:
    return float(min(1.0, max(0.0, x)))


def score_scene(task, variant, cfg: ScoringConfig, wall_seconds=None) -> dict:
    """以终态几何计过程分 + 任务分。须在 settle_wait 之后、close_env 之前调用。"""
    config = task.config
    factor = float(config['scale']) / 1000.0
    count = int(task.count)
    plan_ids = [p.box_id for p in task.plan]
    samples = {s['id']: s for s in task.world.samples()}
    pallets = list(task.world.pallets.values())
    pallet_fps = [_corners(p.center, p.size) for p in pallets]
    target_fp = _corners(task.target.center, task.target.size)
    audit = task.audit()
    layers = audit.get('layers', {}) or {}
    violations = audit.get('violations', []) or []
    held_id = task.robot.held.id if (task.robot and task.robot.held) else None
    on_belt = set(task.world.conveyor.supported())
    delivered = set(task.delivered)
    sizes = {sku: np.asarray(config['cartons'][sku]['size_mm']) * factor for sku in ('S', 'M', 'L')}

    def proj(sample, fps):
        return float(_coverage(_corners(sample['center'], sample['size'], sample['yaw']), fps))

    per_box = []
    if variant in ('T3', 'T4'):
        for bid in plan_ids:
            sent = bid in delivered
            per_box.append({'id': bid, 'sku': task.placements[bid].sku,
                            'score': 1.0 if sent else 0.0, 'delivered': sent,
                            'reason': 'delivered' if sent else 'not_delivered'})
    else:
        for bid in plan_ids:
            sku = task.placements[bid].sku
            s = samples.get(bid)
            grounded = layers.get(bid) is not None
            entry = {'id': bid, 'sku': sku, 'grounded': bool(grounded)}
            if s is None:
                entry.update(score=0.0, reason='missing')
            elif bid in on_belt:
                entry.update(score=0.0, reason='on_conveyor')
            elif bid == held_id:
                entry.update(score=0.0, reason='held')
            elif not grounded:
                entry.update(score=0.0, reason='not_on_pallet')
            else:
                tilt = float(s['tilt'])
                p = proj(s, pallet_fps)
                entry['tilt'] = tilt
                entry['projection'] = p
                entry['on_target'] = bool(proj(s, [target_fp]) >= 1.0 - cfg.projection_full_eps)
                if tilt > cfg.tilt_tol_rad:
                    entry.update(score=0.0, reason='tipped')
                else:
                    entry.update(score=p, reason='placed')
            per_box.append(entry)
    process_score = sum(b['score'] for b in per_box) / count if count else 0.0

    # 全局合规（托盘上 grounded 纸箱）：倾倒 / 越界 / 大压小，用评测侧可配容差。
    grounded_ids = [bid for bid in samples if layers.get(bid) is not None]
    tilt_max = max((float(samples[b]['tilt']) for b in grounded_ids), default=0.0)
    tilt_ok = tilt_max <= cfg.tilt_tol_rad
    excursion = max((_boundary_excursion(_corners(samples[b]['center'], samples[b]['size'], samples[b]['yaw']), pallets)
                     for b in grounded_ids), default=0.0)
    boundary_ok = excursion <= cfg.boundary_tol_m + 1e-9
    large_on_small = sum(1 for v in violations if 'large on small' in v)
    los_ok = large_on_small == 0
    compliance = 1.0 if (tilt_ok and boundary_ok and los_ok) else 0.0

    # 任务完成（终态几何）。
    if variant in ('T3', 'T4'):
        completed = len(delivered) == count
    else:
        all_on_target = all(
            layers.get(bid) is not None and samples.get(bid) is not None
            and proj(samples[bid], [target_fp]) >= 1.0 - cfg.projection_full_eps
            and float(samples[bid]['tilt']) <= cfg.tilt_tol_rad
            for bid in plan_ids)
        stable = all(
            np.linalg.norm(samples[b]['linear_velocity']) < cfg.linear_vel_tol
            and np.linalg.norm(samples[b]['angular_velocity']) < cfg.angular_vel_tol
            for b in samples if b not in task.retired)
        completed = bool(all_on_target and stable and audit.get('passed'))

    # 空间利用率最优分（码托以 plan 最优布局为参照；拆托默认满分）。
    if variant in ('T3', 'T4') or not cfg.space_enabled:
        space = 1.0
        space_detail = {'default_full': True}
    elif not (completed and compliance >= 1.0):
        space = 0.0
        space_detail = {'prerequisite_met': False}
    else:
        plan_fps, plan_top = [], 0.0
        for p in task.plan:
            sz = sizes[p.sku]
            c = np.asarray(p.center, dtype=float)
            plan_fps.append(_corners(c, sz, p.yaw))
            plan_top = max(plan_top, float(c[2] + sz[2] / 2))
        plan_height_mm = plan_top / factor
        plan_area = float(_union_area(plan_fps))
        actual_height_mm = float(audit.get('height_mm', 0.0))
        actual_area = float(_union_area([_corners(samples[b]['center'], samples[b]['size'], samples[b]['yaw'])
                                         for b in grounded_ids]))
        hs = _clamp01(plan_height_mm / max(actual_height_mm, 1e-9))
        fs = _clamp01(plan_area / max(actual_area, 1e-9))
        space = cfg.w_space_height * hs + cfg.w_space_footprint * fs
        space_detail = {'prerequisite_met': True, 'plan_height_mm': plan_height_mm,
                        'actual_height_mm': actual_height_mm, 'plan_footprint_m2': plan_area,
                        'actual_footprint_m2': actual_area, 'height_score': hs, 'footprint_score': fs}

    completion_score = 1.0 if completed else 0.0
    # 时限规则：未完成（超时限仍未完成）→ 任务分直接 0；完成 → 正常加权。
    task_score = (cfg.w_completion * completion_score + cfg.w_compliance * compliance + cfg.w_space * space
                  if completed else 0.0)
    overall = cfg.w_process * process_score + cfg.w_task * task_score

    hz = int(config['control_hz'])
    tick = int(task.ticks)
    success_events = [e for e in task.events if e.get('code') == 'stable_success']
    completion_tick = success_events[0]['tick'] if success_events else (tick if completed else None)

    return {
        'process_score': float(process_score), 'task_score': float(task_score), 'overall_score': float(overall),
        'completion': completion_score, 'compliance': float(compliance), 'space_utilization': float(space),
        'completed': bool(completed), 'per_box': per_box,
        'compliance_flags': {'tilt_ok': bool(tilt_ok), 'boundary_ok': bool(boundary_ok),
                             'large_on_small_ok': bool(los_ok), 'tilt_max_rad': float(tilt_max),
                             'boundary_excursion_m': float(excursion), 'large_on_small_count': int(large_on_small)},
        'space_detail': space_detail, 'fault_stats': process_fault_stats(task),
        'sim_seconds': tick / hz, 'wall_seconds': wall_seconds,
        'completion_tick': completion_tick,
        'completion_seconds': (completion_tick / hz) if completion_tick is not None else None,
        'count': count, 'delivered': len(delivered), 'received': len(task.received),
    }


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None