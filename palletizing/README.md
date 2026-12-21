# Palletizing V3 仿真环境交付包

UR5 单臂 + 吸盘抓手的纸箱**码垛 / 拆垛**仿真环境（`palletizing_v3`），从 RoboTwin 仓库抽取的**独立可运行子集**。包含：专家演示面板、命令行专家演示、专家数据采集与 native 交付、**native → LeRobot v3.0 转换**、**评测计分标准与评测脚本用法（§9/§10）**。

- **来源**：RoboTwin `main` HEAD `ea8b211`（上游已跟踪文件无改动；本包为本地 v3 扩展的抽取）。
- **范围**：核心仿真（A）+ 采集/交付（B）+ LeRobot v3.0 转换 + **评测计分标准与评测脚本（C，见 §9/§10）**。模型权重不随包发布；C 部分代码以源仓修复后的最终版为准（同步状态见 §11）。
- **相机配置（重要）**：**本包提供的标准采集数据 = 无深度（no-depth）+ 3 路 RGB 相机——`head`（基座上方）/ `wrist`（左腕）/ `overview`（总览/第三视角），640×480 @ 10Hz，不含任何深度**。released π0.5 模型的训练数据即按此模态采集；采集须用 `--no-depth --overview`（§5.1），评测与模型 demo 的 `get_obs` 必须 `include_overview=True`。脚本的历史默认（head/wrist 两路 + depth、无 overview）仅为向后兼容，**不是本包交付/模型所用模态**。
- **路径**：全包代码/配置**不含任何机器特定绝对路径**，统一以包根为基准的相对路径定位（见 §3）。
- **任务变种**：T1 取箱码垛 / T2 分拣码垛（双缓冲）/ T3 拆规则垛 / T4 拆混合垛。
- **纸箱规格**：S(200×170×170mm, 0.12kg) / M(244×219×165mm, 0.18kg) / L(416×365×324mm, 0.6kg)。
- **数据模态（本包标准）**：**提供的采集数据为无深度 + 3 路 RGB（head/wrist/overview）**，采集与转换均用 `--no-depth --overview`。脚本保留历史默认作向后兼容开关：`--no-depth` 关闭深度（RGB-only native）、`--overview` 开启总览相机（native `cam_third_view`）；不加这两个开关时退回历史模态（head/wrist + depth、无 overview），**非本包标准交付**（详见 §5.1、§7.2）。

---

## 1. 目录结构

```
palletizing/
├── palletizing_readme.md          # 本文件
├── eval_pallet_v3.py              # ★bridge 评测入口(单场景 rollout + 计分 + 复现闸;见 §10.2)
├── pallet_v3_scoring.py           # ★计分模块(过程分/任务分/综合分;no-early-stop/settle;见 §9)
├── envs/
│   ├── __init__.py                # ★已精简(见 §3)
│   ├── palletizing_v3/            # 核心仿真环境(11 个 .py;冻结,指纹见 §3)
│   │   ├── __init__.py            # VERSION = '3.0.0'
│   │   ├── task.py                # ★PalletTaskV3 主环境(get_obs 支持 include_depth / include_overview)
│   │   ├── config.py              # load_config → env_cfg/palletizing_v3/tasks.yml
│   │   ├── scene.py               # Workcell 场景(传送带/托盘/缓冲A·B/纸箱,程序化建模)
│   │   ├── robot.py               # SuctionUR5(加载 ur5-wsg URDF,吸盘吸/放两态)
│   │   ├── motion.py              # mplib 运动规划 / IK / 碰撞
│   │   ├── packing.py             # 码放规划 make_plan
│   │   ├── metrics.py             # 成功判据(max_drift/max_tilt/hold_seconds)
│   │   ├── dataset.py             # STRIDE / policy_observation / 数据常量(深度、总览相机为可选)
│   │   ├── native.py              # native 数据契约(深度/总览相机可选;只读)
│   │   └── native_io.py           # native 帧读写(深度/总览相机可选)
│   └── utils/                     # 采集写出 helper(B)
│       ├── __init__.py            # ★已精简(见 §3)
│       ├── pkl2hdf5.py            # 原始 RoboTwin HDF5 写出器(采集合并用)
│       └── images_to_video.py     # cv2 视频编码
├── env_cfg/
│   └── palletizing_v3/
│       └── tasks.yml              # 唯一环境配置(robot/scene/cartons/limits;冻结)
├── eval_cfg/
│   └── pallet_v3_scoring.yaml     # ★计分常量(权重/容差/settle;见 §9.5)
├── assets/
│   └── embodiments/
│       └── ur5-wsg/               # 机器人模型(~31MB,robot.py 硬引用)
│           ├── ur5_wsg_gripper.urdf
│           ├── ur5.srdf
│           ├── config.yml  collision_wsg.yml  curobo.yml  curobo_tmp.yml
│           └── meshes/
│               ├── ur5/{collision/*.stl, visual/*.dae·*.glb}
│               ├── gripper/*.stl
│               └── robotiq_85/{collision/*.stl, visual/*.dae, *.stl}
├── demo/
│   └── palletizing_v3/            # 网页面板(无 __init__,命名空间包)
│       ├── server.py              # Flask create_app(policy_spec/manifest);专家+模型驱动;默认 count=None 官方流(§9.7)
│       ├── runtime.py             # prepare():Vulkan/EGL ICD 环境初始化
│       ├── collection.py          # 面板采集(底层调 scripts.collect_pallet_v3)
│       ├── recording.py           # 总览相机 MP4 录制(subprocess → ffmpeg)
│       ├── index.html             # 面板前端(箱数留空=按种子随机)
│       ├── DEMO.md                # 面板详细使用说明
│       └── static/
│           ├── app.js  view3d.js  layout.css  style.css
│           └── vendor3d/three-0.170.0/   # three.js(3D 渲染,含 OrbitControls/GLTFLoader)
├── policies/                      # ★模型推理插件(评测/demo 共用;需 lerobot-py312)
│   ├── __init__.py
│   ├── pallet_v3_pi05_core.py     # Pi05Core:加载 ckpt / seed / qlimits 物理截断 / 推理
│   ├── pallet_v3_pi05_worker.py   # native worker(unix socket;pack_rgb+sha256;--device)
│   ├── pallet_v3_pi05_bridge.py   # BridgePolicy:评测/demo 侧客户端(cameras 含 overview)
│   └── pallet_v3_wire.py          # socket 帧协议(send_frame / recv_frame)
├── seeds/                         # ★官方固定评测场景(每 T 5 seed;见 §10.1)
│   ├── provenance.json            # 选种规则 / 环境指纹 / 固定 seed 与索引
│   ├── T{1,2,3,4}_specs.json      # 固定场景 spec(count/sku/mix/stress/suction/expected_jitter)
│   ├── T{1,2,3,4}_seed.txt        # 完整候选 seed 池
│   └── README.md                  # 选种说明
├── scripts/
│   ├── __init__.py
│   ├── pallet_demo_v3.py          # ★专家演示入口(命令行 + --panel 网页面板)
│   ├── demo_pallet_v3_model.py    # ★模型 demo 入口(worker + 面板;见 §10.3)
│   ├── collect_pallet_v3.py       # ★专家数据采集入口(native;--no-depth / --overview)
│   ├── export_pallet_v3_native.py # 离线 raw → native 交付(collect 内部也调用)
│   ├── convert_pallet_v3_lerobot.py  # ★native → LeRobot v3.0(需 lerobot-py312,见 §7)
│   ├── merge_pallet_v3_shard.py      # native 分片合并(RoboTwin_py310,见 §7)
│   ├── eval_submission.sh         # ★一键提交评测入口(见 §10.1)
│   ├── eval_submission.py         # 提交评测编排(固定+随机场景 / 多 GPU / 等权聚合)
│   ├── eval_policy.sh             # 评测路由(palletizing_v3 → eval_policy_pallet.py)
│   ├── eval_policy_pallet.py      # 提交评测客户端(XPolicyLab adapter;count=None 官方流)
│   ├── run_pallet_v3_eval.py      # bridge 评测编排(起 worker + eval_pallet_v3 客户端)
│   ├── run_pallet_v3_batch.py     # 批量场景 spec 构造(_make_spec)
│   ├── make_pallet_v3_eval_seeds.py  # 固定 seed 生成器(等距选种 + 指纹闸)
│   ├── smoke_pallet_v3_bridge.py  # bridge 冒烟测试(冷加载/jitter 复现/推理/RGB/GPU)
│   └── README_eval_submission.md  # 提交评测说明(指纹已按本包重烤,见 §3)
├── XPolicyLab/                    # ★评测框架(提交路径;adapter 标准见其 AGENTS.md)
│   ├── policy/Lerobot_Pi05/       # π0.5 适配器(model.py / deploy.py / eval.sh)
│   ├── client_server/{tcp,ws}/    # 模型客户端/服务端(legacy_tcp 等)
│   ├── utils/  scripts/           # 数据处理 / checkpoint 解析 / 维度信息
│   └── model_template.py  XPolicyLab.py  setup_policy_server.py
├── templates/                     # 评测配置模板
│   ├── eval_scheduler.yaml  inference.yaml  infer_params.yaml
│   └── submission_README.md
├── docs/
│   └── EVAL_CONTRACT.md           # 评测契约(停止规则 / 计分 / 输出)
├── mission/
│   └── recollect_seeds/T{1,2,3,4}.txt  # 补采 seed 清单
└── data/
    ├── decode_image_bit.py        # 图像编解码(pkl2hdf5 依赖,无 __init__,命名空间包)
    └── palletizing_v3*/           # 采集/交付数据(运行产生;见 §5)
```

> 采集产生的数据默认写到运行根目录下的 `data/<task_name>/<variant>/`（见 §5），不在本包内预置。

---

## 2. 文件用途速查

| 文件 / 目录 | 用途 |
|---|---|
| `envs/palletizing_v3/task.py` | 主环境 `PalletTaskV3`：`setup_demo(variant, seed, render, count, sku)` 建场景，`expert_step()` 推进一个 60Hz 控制 tick，`report()` 出成功/失败判据，`frames()` 取相机帧；`get_obs(include_images, include_depth, include_overview)` 控制是否采集深度与总览相机 |
| `envs/palletizing_v3/config.py` | `load_config(path=None)`，默认读 `env_cfg/palletizing_v3/tasks.yml` |
| `envs/palletizing_v3/scene.py` | `Workcell`：传送带、目标托盘、缓冲 A/B、纸箱，全部程序化建模（无外部箱体资产） |
| `envs/palletizing_v3/robot.py` | `SuctionUR5`：加载 `assets/embodiments/ur5-wsg/ur5_wsg_gripper.urdf`，6 关节 + 吸盘吸/放 |
| `envs/palletizing_v3/motion.py` | mplib 规划世界、IK、碰撞检测 |
| `envs/palletizing_v3/packing.py` | `make_plan`：码放/拆垛顺序与位姿规划 |
| `envs/palletizing_v3/metrics.py` | 成功判据：放歪 ≤ `max_drift_m`(3mm)、倾斜 ≤ `max_tilt_rad`(0.06)、保持 `hold_seconds`(1.0) |
| `envs/palletizing_v3/dataset.py` | 数据常量（`STRIDE`、相机/关节定义）、`policy_observation`、深度与总览相机可选校验；demo server 与采集均依赖 |
| `envs/palletizing_v3/native.py` / `native_io.py` | RoboTwin native 数据格式契约与帧读写（head/wrist 必备，depth 与 overview `cam_third_view` 可选；只读，勿改） |
| `envs/utils/pkl2hdf5.py` | 原始 HDF5 写出器，采集时把逐帧样本合并成 `episode_*.hdf5` |
| `envs/utils/images_to_video.py` | cv2 把帧序列编码成 mp4 |
| `data/decode_image_bit.py` | 图像 bit 编解码（`images_encoding` / `decode_image_bit`） |
| `env_cfg/palletizing_v3/tasks.yml` | 机器人 base/initial_qpos、场景 pallet_center/缓冲、纸箱 S/M/L、limits、相机分辨率等 |
| `assets/embodiments/ur5-wsg/` | UR5 + WSG 夹爪 URDF/SRDF/meshes，mplib 与渲染共用 |
| `demo/palletizing_v3/server.py` | Flask 面板后端：场景重建、专家驱动、单步、调速、相机流、录制、采集 |
| `demo/palletizing_v3/runtime.py` | `prepare()`：检测 sapien，设置 Vulkan/EGL ICD 环境变量（headless 渲染必需） |
| `demo/palletizing_v3/recording.py` | 总览相机 H.264 MP4 录制（640×480, 10fps，按仿真时间） |
| `scripts/pallet_demo_v3.py` | 演示入口：命令行跑专家 / `--panel` 起网页面板 |
| `scripts/collect_pallet_v3.py` | 采集入口：seed 搜索 + 确定性专家重放 → native 交付（支持 `--no-depth` / `--overview`） |
| `scripts/export_pallet_v3_native.py` | 离线把已验证 raw 交付成 native（不初始化 SAPIEN/渲染器） |
| `scripts/convert_pallet_v3_lerobot.py` | native → **LeRobot v3.0** 数据集（官方 lerobot SDK 写出；支持 `--no-depth` / `--overview`）；须在 `lerobot-py312` 环境跑，见 §7 |
| `scripts/merge_pallet_v3_shard.py` | 把 disjoint seed 带的 **native** 分片纯追加进主 native 交付（episode 字节不重写）；在 `RoboTwin_py310` 跑，见 §7 |

---

## 3. 有意偏离与路径相对化（务必知悉）

### 3.1 两个 `__init__.py` 精简

本包除以下 **两个 `__init__.py`** 与 §3.2 的路径改写外，所有文件与源仓库**字节级一致**。这两个 init 被**有意精简**，否则独立子集无法 import：

| 文件 | 上游原内容 | 本包改为 | 原因 |
|---|---|---|---|
| `envs/__init__.py` | `from .utils import *` + `from ._GLOBAL_CONFIGS import *` | 仅注释（最小包标记） | 上游会拖入 objaverse 资产目录与 SAPIEN bootstrap，v3 完全不用 |
| `envs/utils/__init__.py` | star-import `action/create_actor/rand_create_cluttered_actor/...` | 仅注释（最小包标记） | `rand_create_cluttered_actor` 在**模块加载时**读 `assets/objects/objaverse/list.json`（未包含），会 `FileNotFoundError` |

- v3 环境（`envs/palletizing_v3/`）**零引用** `envs.utils` / `envs._GLOBAL_CONFIGS`，自身完全自洽。
- 采集脚本通过**合成私有包**加载 `pkl2hdf5`（见 `collect_pallet_v3.py` 的 `_writer_module()`），**不经过** `envs/utils/__init__.py`，因此精简不影响采集。
- 若日后要并入完整 RoboTwin 仓库运行，可恢复上游原版 `__init__.py`（届时 objaverse 资产齐全）。


---

## 4. 运行环境依赖

代码包不含 conda 环境，需自备。**两个环境 ABI 互斥，按用途分开**：

- **仿真 / 采集 / 演示 / native 分片合并**：`RoboTwin_py310`（Python 3.10），关键包：
  `sapien`、`mplib`、`transforms3d`、`numpy`、`h5py`、`pyyaml`、`Pillow`、`flask`、`opencv-python`(cv2)、`open3d`
- **native → LeRobot v3.0 转换**（仅 `convert_pallet_v3_lerobot.py`）：`lerobot-py312`（Python 3.12），关键包：
  官方 `lerobot` SDK（须写出 **v3.0**，即 `CODEBASE_VERSION == 'v3.0'`）、`datasets`、`av`、`h5py`、`numpy`、`opencv-python`。
  转换脚本**硬性拒绝**非 3.12 / 非 lerobot 环境，并校验 SDK 的 `CODEBASE_VERSION` 必须为 `v3.0`，否则不产出任何数据（详见 §7）。
- **系统**：`ffmpeg`（面板总览 MP4 录制用；采集视频走 cv2，不强依赖 ffmpeg）
- **渲染**：headless 服务器需 Vulkan/EGL ICD。`demo/palletizing_v3/runtime.py` 的 `prepare()` 在系统存在 `*radeon*.json` ICD 时保留系统 AMD/Mesa ICD；仅在 NVIDIA/AMD ICD 都缺失时才回退到 sapien 自带的 `nvidia_icd.json` 与 `10_nvidia.json`。
- **GPU**：专家演示与采集为 CPU + 物理仿真，**不需要 GPU**（渲染走 Vulkan，可在 headless 跑）；LeRobot 转换亦为离线 CPU 处理，不需要 GPU。

> §5/§6 的命令均在**本包根目录**（`palletizing/`）下、用 `RoboTwin_py310` 的 python 执行；§7 转换用 `lerobot-py312` 的 python。脚本以 `ROOT = Path(__file__).resolve().parents[1]` 定位根，故必须保持本目录结构。

---

## 5. 如何采集 v3 专家数据

主脚本：`scripts/collect_pallet_v3.py`。两阶段：① seed 搜索（把通过的 seed 记入 `seed.txt`）；② 确定性专家逐 seed 重放，逐帧合并写出 native（hdf5 + mp4 + scene_info + instruction）。

> **本包标准采集模态 = 无深度 + 3 路 RGB（务必加 `--no-depth --overview`）**
> 本包提供/交付的标准采集数据，以及 released π0.5 模型的训练数据，均为 **无深度（no-depth）+ 3 路 RGB 相机：`head`（基座上方）/ `wrist`（左腕）/ `overview`（总览/第三视角），640×480 @ 10Hz，不含任何深度**。
> 因此采集本包标准数据**必须**带 `--no-depth --overview`；转换同样带 `--no-depth --overview`（§7.2）；评测/模型 demo 的 `get_obs` 必须 `include_overview=True`。
> 脚本不加这两个开关时的历史默认（head/wrist 两路 + depth、无 overview）**仅为向后兼容**，不是本包交付/模型所用模态。下面「基本用法」第一条即标准命令。

### 基本用法

```bash
cd palletizing/          # 本包根目录
PY=/path/to/RoboTwin_py310/bin/python

# ★ 本包标准模态：无深度 + 3 路 RGB（head/wrist/overview）。采 T1 共 10 条成功专家轨迹，从 seed0 起搜
$PY scripts/collect_pallet_v3.py --task T1 --episodes 10 --start-seed 0 --no-depth --overview

# 四个变种各采 10 条（标准模态）
$PY scripts/collect_pallet_v3.py --task all --episodes 10 --no-depth --overview

# 精确指定 seed 重放(不搜索,复现特定场景；标准模态)
$PY scripts/collect_pallet_v3.py --task T3 --seed 0,3,7 --no-depth --overview

# 指定箱数与箱型(T1/T3 规则任务；标准模态)
$PY scripts/collect_pallet_v3.py --task T1 --episodes 5 --count 8 --sku L --no-depth --overview

# —— 以下为向后兼容的历史模态（head/wrist + depth、无 overview），非本包标准交付 ——
# 采 T1 共 10 条（历史默认：含深度、无总览）
$PY scripts/collect_pallet_v3.py --task T1 --episodes 10 --start-seed 0
```

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--task` | `all` | `T1`/`T2`/`T3`/`T4`/`all` |
| `--task-name` | `palletizing_v3` | 命名空间（输出目录名） |
| `--episodes` | 50 | 目标成功条数 |
| `--start-seed` | 0 | 搜索起始 seed |
| `--max-attempts` | 150 | 搜索尝试上限 |
| `--seed` | 无 | 逗号分隔精确 seed（覆盖 `--episodes`/`--start-seed`，不搜索） |
| `--count` | 随 seed 随机 | 箱数 5–20（T2/T4 混合布局上限 12） |
| `--sku` | 随 seed 轮转 S/M/L | T1/T3 规则箱型；T2/T4 混合忽略 |
| `--config-path` | base `tasks.yml` | 换配置副本（如纠偏/大 δ/stress 变体） |
| `--no-video` | 关 | 不录 mp4 |
| `--no-depth` | 关（脚本历史默认采深度） | **本包标准数据必须开启**。关闭深度采集与存储：raw/native 只保留 RGB 与校准，不含 `depth`/`depth_m`（native 体积显著减小）；转换端自动识别为 RGB-only |
| `--overview` | 关（脚本历史默认不采总览） | **本包标准数据必须开启**。额外采集总览相机（raw `cameras/overview`、native `vision/cam_third_view`），并在 raw 目录写出 `overview.mp4`；与 head/wrist 合成 3 路 RGB |
| `--data-root` | `data/` | 输出根 |
| `--output` | `<data-root>/<task-name>/_raw` | 审计 raw 根 |
| `--delivery-root` | `<data-root>/<task-name>` | native 交付根 |
| `--resume` | True | 续采（跳过已交付 seed） |

### 输出布局

```
data/<task_name>/
├── _raw/<variant>/seed_XXXXXXXXXX/
│   ├── episode.h5                                # 审计 raw(60Hz)；--no-depth 时 cameras 无 depth_m
│   ├── head.mp4  wrist.mp4 [overview.mp4]        # --overview 时多一个 overview.mp4
│   └── report.json
└── <variant>/                                    # native 交付
    ├── seed.txt                                  # 已交付 seed(升序)
    ├── scene_info.json                           # 逐 episode 场景报告
    ├── instruction/episode_XXXXXXX.json          # 语言指令
    ├── data/episode_XXXXXXX.hdf5                 # 状态/动作/相机帧；--no-depth 无 depths；--overview 含 cam_third_view
    └── video/episode_XXXXXXX.mp4                 # 交付视频：开启 --overview 时为总览(front_camera)，否则为 head_camera
```

### 5.1 数据模态：本包标准（无深度 + 3 路 RGB）与历史兼容开关

> **本包标准 / 模型训练评测模态 = 无深度 + 3 路 RGB**：本包提供与交付的标准采集数据、以及 released π0.5 策略的输入，均为 **head + wrist + overview 三路 RGB（640×480 @ 10Hz），不含任何深度**。采本包标准数据**必须** `--no-depth --overview`；转换**必须** `--no-depth --overview`（§7.2）；评测/模型 demo 侧 `get_obs(include_overview=True)` 必须开启总览，否则 3 相机 checkpoint 会因缺 overview 帧报错。

脚本保留两个**向后兼容开关**：不加开关时退回历史模态（head/wrist 两路 + depth、无 overview），**该历史默认不是本包标准交付/模型所用模态**。两开关对本包标准数据而言均为「必须开启」：

- **深度（脚本历史默认开启；本包标准须 `--no-depth` 关闭）**
  - 采集：`task.get_obs(..., include_depth=False)` 不再渲染/写入 `depth_m`；raw `cameras/*` 与 native `vision/*` 都没有 `depths` 数据集。
  - 校验/导出：`dataset.py` / `native.py` / `native_io.py` 按字段存在性校验（有深度才检查深度数值域与一致性，无深度则跳过），同一任务类型内要求各 episode 深度存在性一致。
  - 转换：`--no-depth` 只导 RGB+state/action+tcp_pose；若 native 本身无深度，转换器也会自动降级为 RGB-only，并在 `conversion.json` 记录 `depth_exported=false`、`native_depth_present=false`（请求与实际情况都会显式写明）。
- **总览相机（脚本历史默认关闭；本包标准须 `--overview` 开启）**
  - 采集：`task.get_obs(..., include_overview=True)` 额外抓取场景 `overview` 相机（640×480 RGB + 内外参），raw 写入 `cameras/overview` 并输出 `overview.mp4`；native 写入 `vision/cam_third_view`。
  - 导出/转换：`convert_pallet_v3_lerobot.py --overview` 会导出 `observation.images.overview` **video 特征**（要求 native 是用 `--overview` 采的，否则报错提示重采）；不加 `--overview` 时即使 native 带 `cam_third_view` 也保持原 head/wrist 输出 schema。
  - LeRobot v3 中视频列不放在 `data/*.parquet`，而在 `meta/info.json features`、`meta/episodes/*.parquet` 的视频映射列及 `videos/observation.images.overview/**/*.mp4` 中；官方 SDK 读取时每帧返回 `observation.images.overview`。

示例（**本包标准模态**：T2 无深度 + 3 路 RGB 采集并转换）：

```bash
PY312=/path/to/lerobot-py312/bin/python

$PY scripts/collect_pallet_v3.py --task T2 --task-name my_t2_rgb_overview \
    --episodes 1 --seed 7042 --no-depth --overview
$PY scripts/export_pallet_v3_native.py --task-name my_t2_rgb_overview
$PY312 scripts/convert_pallet_v3_lerobot.py --input data/my_t2_rgb_overview \
    --task T2 --task-name my_t2_rgb_overview --no-depth --overview
```

> 注意：代码版本变化会改变源文件指纹（`source_sha256`），新采数据请放在独立 `--task-name` 命名空间，勿与历史批次混用/合并。

### 离线交付（可选）

采集与交付分离时，用 `scripts/export_pallet_v3_native.py` 把已验证 raw 单独交付成 native（不初始化 SAPIEN/渲染器）：

```bash
$PY scripts/export_pallet_v3_native.py --task-name palletizing_v3
# 可选 --raw-root / --delivery-root 指定路径
```

> 注：`collect_pallet_v3.py` 内部发布时已自动调用本导出器，正常采集无需单独跑。

---

## 6. 如何开启本地 demo 演示

入口：`scripts/pallet_demo_v3.py`。两种模式。

### 6.1 命令行专家演示（无网页，直接出报告/帧）

```bash
cd palletizing/
PY=/path/to/RoboTwin_py310/bin/python

# 跑 T1 专家演示(seed0),输出 report.json + 相机帧 png
$PY scripts/pallet_demo_v3.py --task T1 --seed 0

# 四个变种都跑
$PY scripts/pallet_demo_v3.py --task all --seed 0

# 只摆场景不推进(预览),或无渲染
$PY scripts/pallet_demo_v3.py --task T3 --seed 0 --preview
$PY scripts/pallet_demo_v3.py --task T1 --seed 0 --no-render
```

结果写到 `result/palletizing_v3/<variant>-<seed>-<时间戳>/`（`report.json` + 各相机 png）。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--task` | `T1` | `T1`/`T2`/`T3`/`T4`/`all` |
| `--seed` | 0 | 场景 seed |
| `--count` | 无 | 箱数 |
| `--sku` | 无 | `S`/`M`/`L`（规则任务） |
| `--max-ticks` | 30000 | 推进上限 |
| `--preview` | 关 | 只建场景不跑专家 |
| `--no-render` | 关 | 无渲染 |

### 6.2 网页面板（3D 交互 + 相机 + 单步 + 录制）

```bash
cd palletizing/
PY=/path/to/RoboTwin_py310/bin/python

# 前台起面板(默认端口 8784,选一个空闲端口)
$PY scripts/pallet_demo_v3.py --panel --port 8785

# 后台起(输出 PID 与日志路径,日志在 result/palletizing_v3/)
$PY scripts/pallet_demo_v3.py --panel --port 8785 --background
```

- 浏览器访问 `http://127.0.0.1:8785`（远程服务器先做端口转发，如 `ssh -L 8785:127.0.0.1:8785 <host>`）。
- 面板功能（详见 `demo/palletizing_v3/DEMO.md`）：
  - 切换 T1/T2/T3/T4，设置 seed、箱数(5–12)、规则任务箱型，重建场景；
  - 3D 旋转/缩放/平移、俯/前/侧视、透明箱、箱件/托盘选择（查看不推进物理）；
  - 三路相机：全景 / Wrist（左腕）/ Head（基座上方）；
  - 开始 / 暂停 / **单步**（推进一个 60Hz tick）/ 调速（0.25×–4×）；
  - 勾选「视频录制（总览）」后开始演示，录 640×480/10fps H.264 MP4，结束可下载；
  - 面板内采集（勾选采集选项，底层调 `collect_pallet_v3`）。
- `--background` 必须配 `--panel`；启动打印 `{pid, port, log}`，并写 `result/palletizing_v3/panel-<port>-<uuid>.json`。
- 面板**不热加载**服务端代码：改了 `server.py` 等需重启面板进程。

> 本包面板默认**专家驱动**（用箱件真值规划，不代表学习模型成绩）。模型推理演示（driver=model）属 C 部分，启动器 `scripts/demo_pallet_v3_model.py` 与 `policies/` **已同步**（§11），用法见 §10.3；面板箱数默认留空走 count=None 官方流（§9.7）。

---

## 7. native → LeRobot v3.0 转换

采集交付的是 RoboTwin **native** 格式（§5 的 `data/<task_name>/<variant>/`：hdf5 + mp4 + scene_info + instruction）。
训练（如 π0.5）需要 **LeRobot v3.0** 数据集，由 `scripts/convert_pallet_v3_lerobot.py` 用**官方 lerobot SDK** 离线写出。

### 7.1 数据格式与环境（硬性要求）

- **格式必须为 LeRobot v3.0**：脚本校验官方 SDK 的 `CODEBASE_VERSION == 'v3.0'`，若 SDK 写出的是其它版本则**拒绝转换、不产出任何数据**。
- **必须在 `lerobot-py312` 环境跑**（Python 3.12 + 官方 `lerobot` SDK + `datasets`/`av`/`h5py`/`numpy`/`opencv`）。脚本**硬性拒绝**非 3.12 / 非 lerobot 解释器（`RoboTwin_py310` 不能跑转换）。
- 转换**只读** native 交付与 `data/decode_image_bit.py` 参考编解码器，**不 import** `envs`/`native.py`/采集器，故无需 SAPIEN/渲染器/GPU。
- 输出 schema（与采集契约一致）：`embodiment=single_ur5_suction`、`ee_semantics=binary_vacuum`、6 关节、相机 `head`/`wrist`（640×480，必备）、`overview`（**本包标准必备**，需 native 含 `cam_third_view` 且命令行带 `--overview`）、depth（**本包标准不含**；仅历史数据 native 有深度且未带 `--no-depth` 时才导出）、`observation.state` 7 维、`action` 7 维（absolute_qtarget）、`fps=10`。**本包标准 = 无深度 + head/wrist/overview 三路 RGB**。
- **深度/总览的可选行为**：`--no-depth` 只导出 RGB + state/action + tcp_pose；若 native 本身无深度（采集时 `--no-depth`），即便没带 `--no-depth` 转换也会自动按无深度导出，并在 `conversion.json` 写明 `depth_requested` / `depth_exported` / `native_depth_present`。`--overview` 会把 native `cam_third_view` 导成 `observation.images.overview` video 特征（`overview_requested` / `overview_exported` / `native_overview_present` 写入报告）；若请求 `--overview` 但 native 无总览会直接拒绝。脚本默认（两开关都不加）保持原来的 head/wrist + depth 行为，仅供向后兼容历史数据，**非本包标准模态**；本包标准转换须带 `--no-depth --overview`。
- **拒绝覆盖**已存在的输出；转换失败时源文件保留、部分输出保留且绝不覆盖。

### 7.2 转换命令

> **本包标准模态转换须带 `--no-depth --overview`**（与采集一致：无深度 + 3 路 RGB head/wrist/overview）。下面第一条全部变种命令即标准命令；不带开关的写法仅用于向后兼容历史 depth+2 路数据。

```bash
cd palletizing/
PY312=/path/to/lerobot-py312/bin/python     # 注意:不是 RoboTwin_py310

# 先探针:确认官方 SDK 确实写出 v3.0(不产出数据)
$PY312 scripts/convert_pallet_v3_lerobot.py --probe-sdk

# ★ 本包标准模态：把 native 交付(data/palletizing_v3)全部变种转成 LeRobot v3.0（无深度 + 3 路 RGB）→ lerobot_data/
$PY312 scripts/convert_pallet_v3_lerobot.py --task all --no-depth --overview

# 只转 T1;指定输入/输出根（标准模态）
$PY312 scripts/convert_pallet_v3_lerobot.py --task T1 --no-depth --overview \
    --input data/palletizing_v3 --output-root lerobot_data

# 先转前 5 条成功做早期检查(输出 <variant>_preview；标准模态)
$PY312 scripts/convert_pallet_v3_lerobot.py --task T1 --preview 5 --no-depth --overview

# —— 向后兼容：历史 depth + head/wrist 两路数据（非本包标准）——
$PY312 scripts/convert_pallet_v3_lerobot.py --task all
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--input`/`--data` | `data/palletizing_v3` | **native 交付根**（不是 `_raw` 采集根） |
| `--task` | `all` | `T1`/`T2`/`T3`/`T4`/`all` |
| `--task-name` | `palletizing_v3` | 命名空间 |
| `--output-root` | `lerobot_data` | LeRobot 输出根 |
| `--images` | 关 | 用官方无损 image 特征替代 video 特征 |
| `--no-depth` | 关（脚本历史默认） | **本包标准转换必须开启**。只导 RGB + state/action + tcp_pose（π0.5 不用 depth）；native 有 depth 时仍保留在 native hdf5；native 无 depth（采集时 `--no-depth`）则自动 RGB-only 导出并在 `conversion.json` 标明 |
| `--overview` | 关（脚本历史默认） | **本包标准转换必须开启**。额外汇出 `observation.images.overview`（来自 native `cam_third_view`，640×480 video）；要求 native 由 `--overview` 采集，否则报错拒绝；不加则保持 head/wrist schema |
| `--preview N` | 0 | 只审计/转换前 N 条成功 → `<variant>_preview` |
| `--failures` | 关 | 把保留的物理失败 episode（`_failed`）也转出 → `<T>_failed` |
| `--stage-root DIR` | 无 | 先在本地盘（如 `/dev/shm/...`）建数据集，完成后整树拷到 `--output-root` |
| `--stage-audit DIR` | 无 | 审计前把 native/raw 对拷到本地目录（NFS 2 趟而非 5 趟） |
| `--audit-workers` | 6 | 并发审计子进程数（按本地盘容量约束） |
| `--reuse-audit JSON` | 无 | 复用未完成 `conversion.json` 的 episodes/hashes 跳过重审（仅单任务） |
| `--probe-sdk` | 关 | 只校验官方 SDK 写 v3.0，不建数据集 |

### 7.3 native 分片合并（可选，转换前）

同一变种配额可由两条**互不重叠 seed 带**的采集线并行填充。`scripts/merge_pallet_v3_shard.py` 把分片 native 交付**纯追加**进主 native 交付（主 episode 索引不变，只重命名分片文件，**episode 字节不重写**）。**在 `RoboTwin_py310` 跑**（只需 h5py + `dataset.py`，不需要 lerobot）。合并后再按 §7.2 转换。

```bash
cd palletizing/
PY=/path/to/RoboTwin_py310/bin/python

# 先 dry-run 看计划
$PY scripts/merge_pallet_v3_shard.py --variant T2 --dry-run
# 实际合并:--main 主 native 根,--shard 分片 native 根
$PY scripts/merge_pallet_v3_shard.py --variant T2 \
    --main data/palletizing_v3 --shard data/_shardB/palletizing_v3
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--main` | `data/palletizing_v3` | 主 native 交付根 |
| `--shard` | `data/_shardB/palletizing_v3` | 分片 native 交付根（seed 带须整体高于主带） |
| `--variant` | `T2` | 合并的变种 |
| `--dry-run` | 关 | 只打印计划不写文件 |

---

## 8. 快速自检

确认包可运行（headless，无需 GPU）：

```bash
cd palletizing/
PY=/path/to/RoboTwin_py310/bin/python

# import 链
$PY -c "import sys; sys.path.insert(0,'.'); \
from envs.palletizing_v3.task import PalletTaskV3; \
from demo.palletizing_v3.server import create_app; \
import scripts.collect_pallet_v3; print('IMPORT_OK')"

# 建场景 + 走 200 专家步
$PY -c "import sys; sys.path.insert(0,'.'); \
from demo.palletizing_v3.runtime import prepare; prepare(); \
from envs.palletizing_v3.task import PalletTaskV3; \
t=PalletTaskV3(); t.setup_demo('T1',0,render=False,count=5); \
[t.expert_step() for _ in range(200) if not t.done]; \
print('SMOKE_OK', t.ticks, t.phase); t.close_env()"
```

交付时已验证：`IMPORT_OK` + `SMOKE_OK`（T1, 200 步, phase=S00:approach, 无 failure）。

---

## 9. 评测计分标准（过程分 + 任务分，环境完全冻结）

评测只改**评测/计分脚本**，仿真环境、URDF/资产、吸盘物理、PhysX 参数、控制接口全部冻结（源指纹 `source_sha256` 校验）。计分引擎为根级 `pallet_v3_scoring.py`，常量集中在 `eval_cfg/pallet_v3_scoring.yaml`（非 env_cfg，仅评测侧可调）。

### 9.1 停止规则（无系统干预早停）

- 每个场景**只以"最长时间"或"任务完成"停止**：`max_ticks` T1/T3/T4 = 48000（60Hz 控制 = 800 仿真秒），T2 = 60000（1000 仿真秒）。
- 碰撞、失封、掉落等过程闸**不再提前终止**：评测侧运行时拦截（`install_no_early_stop`），只记录 `fault_stats`；碰撞否决被放行（`natural_collision: true`），由 PhysX 自然接触力裁决，**不覆盖策略指令**（遵循自然规律）。
- 关节指令在物理限位处**饱和截断**（真实机器人行为），不因超限 raise 崩溃。
- 结算前有 `settle_wait_seconds = 1.0` 的静止等待窗（待纸箱稳定），再按**终态几何**计分。

### 9.2 过程分（逐纸箱终态，取均值，∈[0,1]）

- **码托 T1/T2**：单箱分 = **投影面积比** = 箱 footprint 与托盘 footprint 并集的交集面积 ÷ 箱 footprint 面积（复用 `envs/palletizing_v3/metrics.py` 的几何函数，只读）。
  - grounded 判别：`audit()['layers']` 有到托盘的支撑链；掉地面 / 在传送带 / 被夹持未放 → 0。
  - 倾倒闸：终态倾斜角 > `tilt_tol_rad = 0.07` → 0（非"平稳放置"）。
  - 完全在托盘内 → 1；越界部分按比例 < 1。
- **拆托 T3/T4**：单箱被传送带送出（`id ∈ delivered`）= 1，否则 0。
- 场景过程分 = Σ 单箱分 ÷ count。

### 9.3 任务分（3 子分加权，默认各 1/3）

| 子分 | 定义 |
|---|---|
| **完成分 completion** | T1/T2：全部 count 箱 grounded 在目标托盘、平稳不倒塌（complete + audit.passed + stable）→ 1，否则 0；T3/T4：`len(delivered) == count` → 1，否则 0 |
| **合规分 compliance** | 无倾倒（max tilt ≤ 0.07 rad）+ 全部未越界（角点超出托盘边 ≤ `boundary_tol_m = 0.002` m）+ 零"大压小"→ 1，否则 0（三项用评测侧可配容差重算） |
| **空间利用率 space** | T3/T4 默认 1。T1/T2 仅在 completion=1 且 compliance=1 时计分：`height_score = clamp(plan_height / actual_height)`、`footprint_score = clamp(plan_footprint_union / actual_footprint_union)`，space = 0.5·height + 0.5·footprint（以 plan 最优布局为参照，越紧凑越高分） |

### 9.4 时限规则与聚合

- **超 max_ticks 仍未完成 → 任务分 = 0**，过程分按终态已放置纸箱计（不因超时抹掉过程进展）。
- 场景综合分 = **0.5·过程分 + 0.5·任务分**（过程/任务等权）。
- **4 任务等权、任务内各场景等权**：综合 = 全场景综合分均值；`by_task` = 该任务场景均值。

### 9.5 可配置常量（`eval_cfg/pallet_v3_scoring.yaml`）

`weights`（process/task=0.5；completion/compliance/space≈1/3；space_height/footprint=0.5）；`tolerances`（tilt_tol_rad=0.07、boundary_tol_m=0.002、linear_vel_tol=0.02 m/s、angular_vel_tol=0.1 rad/s）；`settlement`（settle_wait_seconds=1.0、veto_iteration_cap=3、natural_collision=true）；`space.enabled=true`。改常量不改代码。

### 9.6 每场景输出明细

`report.json` / `evaluation.json` 逐场景含：`process_score`、`task_score`、`overall_score`、`completion/compliance/space_utilization`、`per_box:[{id,sku,score,reason,projection,tilt,grounded}]`、`compliance_flags`、`fault_stats:{code:count}`（碰撞/失封等过程故障计数）、`sim_seconds/wall_seconds`、**`completion_seconds`（任务完成耗时，未完成为 null）**、`repro_check`（L1 源指纹 / L2 jitter / L3 箱数与 stress 复现闸）。

### 9.7 场景约定（务必一致）

场景由 seed 完全决定：`make_task(count=None)` 时**先从 seed 随机流抽 count（5–12），再抽 jitter**（传送带速度、入口偏移/偏摆、托盘偏移、初始关节抖动）。**显式传 `count=N` 会跳过那次抽取，使同 seed 的 jitter 整体错位——即"同 seed 不同场景"**。训练数据采集（默认 `--count` 缺省）、官方 fixed specs、提交评测均用 **count=None 流**；demo/评测对比时必须用同一约定，否则成绩不可比。**本包 demo 面板已默认对齐**：箱数留空即走 count=None 官方流（启动默认场景、手动重建、官方清单 preset 均是）；仅手动填箱数（探索用）会偏离。

---

## 10. 评测脚本如何使用

> C 部分代码（评测客户端、计分引擎、模型 worker/bridge、模型 demo 启动器）以源仓修复后的最终版同步为准（§11）；以下用法与源仓当前接口一致。评测需 `lerobot-py312`（torch + lerobot[pi05]）+ GPU 跑策略，`RoboTwin_py310` 跑仿真客户端。

### 10.1 一键提交评测（推荐）

```bash
cd palletizing/
# 干跑：校验编排/契约块/计分字段，不占 GPU
bash scripts/eval_submission.sh --model-path /path/to/checkpoint --dry-run

# 正式：每变种 5 固定 + 5 随机场景（契约默认），GPU 空闲闸
bash scripts/eval_submission.sh --model-path /path/to/checkpoint \
    --tasks all --gpus 0 --fixed-episodes 5 --random-episodes 5
```

- 内部经 `scripts/eval_policy.sh → eval_policy_pallet.py`（XPolicyLab `Lerobot_Pi05` 适配器，TCP 无损传输）驱动策略；固定场景 spec 由 `scripts/make_pallet_v3_eval_seeds.py` 从采集 episode 生成（count=None 流，§9.7）。
- 输出 `eval_result/eval_submission/<run>/`：`summary.json`/`summary.txt`（等权综合分头条，二值 success 降为次要）+ `scenes/<T>/<group>/.../report.json`（§9.6 全明细）。
- 常用参数：`--infer-params`（推理参数 yaml）、`--action-chunk-steps`（n_exec，默认 10）、`--cameras`（默认按 checkpoint VISUAL 特征派生 head/wrist/overview）、`--max-ticks`、`--output-dir`、`--allow-busy-gpus`。

#### 固定场景清单（每变种 5 个 seed，契约冻结）

由 `scripts/make_pallet_v3_eval_seeds.py` 生成，存于 `seeds/T*_specs.json`（逐 seed 完整 spec）+ `seeds/provenance.json`（选择规则与指纹）。**选择规则**：对该变种全部 clean（stress=1.0、suction_scale=1.0）候选 seed 升序排列后**等距取 5 个**（索引 `round(i*(n-1)/4)`）。随机 5 场景从剩余候选池抽取并经专家可解性预检。

| 变种 | 固定 5 seed | 各 seed 场景（count / 箱型） | 候选池 |
|---|---|---|---|
| **T1** 取箱码垛 | **9, 393, 782, 6459, 9988** | 9: 8×S · 393: 10×S · 782: 6×L · 6459: 6×S · 9988: 6×M | 51 |
| **T2** 分拣码垛 | **14, 7042, 8666, 9252, 9954** | 14: 6(S1/M2/L3) · 7042: 8(S2/M2/L4) · 8666: 10(S2/M3/L5) · 9252: 10(S2/M3/L5) · 9954: 12(S2/M4/L6) | 52 |
| **T3** 拆规则垛 | **17, 4837, 29228, 59992, 99078** | 17: 10×L · 4837: 6×M · 29228: 8×L · 59992: 7×M · 99078: 5×S | 59 |
| **T4** 拆混合垛 | **8, 366, 965, 8981, 9988** | 8: 10(S2/M3/L5) · 366: 5(S1/M2/L2) · 965: 9(S2/M3/L4) · 8981: 9(S2/M3/L4) · 9988: 6(S1/M2/L3) | 46 |

- 所有固定场景均按 **count=None 流**复现（§9.7）：spec 里的 count 是记录值，重建时由 seed 随机流抽出（与训练数据采集同约定）。
- `seeds/T*_seed.txt` 是**完整候选池**（不止 5 个）；固定 5 个以 `provenance.json` 的 `fixed_seeds` 为准。
- **指纹注意**：本包 `seeds/*_specs.json` 的 `expected_source_sha256` 已按包内相对化源重烘焙（`978c5336…`），与源工作仓（`e91b2a3a…`）数值不同但**场景/jitter 完全一致**；跨仓对比成绩时以场景参数为准，勿直接比指纹字符串。

### 10.2 bridge / native-worker 路径（与模型 demo 同构）

```bash
# 1) 起策略 worker（lerobot-py312，unix socket）
PY312=/path/to/lerobot-py312/bin/python
$PY312 policies/pallet_v3_pi05_worker.py \
    --socket /dev/shm/pallet_eval/worker.sock \
    --checkpoint /path/to/checkpoint --device cuda:1 --n-exec 10 --n-samples 1

# 2) 起仿真评测客户端（RoboTwin_py310）
PY=/path/to/RoboTwin_py310/bin/python
PALLET_V3_PI05_SOCKET=/dev/shm/pallet_eval/worker.sock \
$PY eval_pallet_v3.py --policy policies/pallet_v3_pi05_bridge.py:bridge_factory \
    --specs specs.json --task T1 --device cuda:1 --output result/palletizing_v3/<run>
```

- `specs.json`：`{"episodes":[{variant,seed,count,sku|mix,stress,suction_scale,...}]}`；带 `expected_jitter/expected_source_sha256` 时启用复现闸（§9.6）。
- 分片编排用 `scripts/run_pallet_v3_eval.py`（自动起 worker + 客户端 + 重试）。
- 推理节奏：60Hz 控制 / 10Hz 相机与推理（STRIDE=6），每次推理执行 n_exec=10 个 chunk 元素，元素在 6 tick 内线性展开；`get_obs(include_overview=True)`（3 路 RGB，§5.1）。

### 10.3 模型 demo（面板，与评测同计分同停止规则）

```bash
$PY scripts/demo_pallet_v3_model.py --port 8790 --device cuda:1 \
    --checkpoint /path/to/checkpoint --n-exec 10 --run-dir /dev/shm/pallet_demo
# 浏览器开 http://127.0.0.1:8790，reset(variant,seed,driver=model) → run
```

demo 与评测脚本行为一致：无早停、只以 max-time/完成停止、终态计分并输出 §9.6 明细。**场景约定（§9.7）**：面板箱数**默认留空 = count=None 官方流**（与训练 / 固定 specs / 提交评测一致，reset 不传 count 即可）；仅手动填箱数（count=N，探索用）会跳到不同 jitter 流，成绩对比须同约定。

---

## 11. 同步状态与未包含

**已就绪（与源仓字节级一致，除 §3 有意偏离与下述指纹重烤）**：
- **A 核心仿真**（`envs/palletizing_v3`、`env_cfg/palletizing_v3`、`assets/embodiments/ur5-wsg`、`envs/utils` 采集子集）——**冻结**，评测不改环境。
- **B 采集/交付/转换**（`collect_pallet_v3.py`、`export_pallet_v3_native.py`、`merge_pallet_v3_shard.py`、`convert_pallet_v3_lerobot.py`、`make_pallet_v3_eval_seeds.py`、`run_pallet_v3_batch.py`）。
- **C 评测/模型推理链（已同步源仓修复后最终版）**：根级 `eval_pallet_v3.py`、`pallet_v3_scoring.py` + `eval_cfg/pallet_v3_scoring.yaml`；`scripts/eval_policy_pallet.py`、`eval_submission.py`、`eval_policy.sh`、`eval_submission.sh`、`run_pallet_v3_eval.py`、`demo_pallet_v3_model.py`、`smoke_pallet_v3_bridge.py`；`policies/`（core/worker/bridge/wire）；`XPolicyLab`（`Lerobot_Pi05` 适配器 + `client_server`）。已含 no-early-stop、qlimits 物理截断、`include_overview` 三相机对齐、等权聚合与逐箱明细。
- **demo 面板**（`demo/palletizing_v3`）：专家 + 模型双驱动、计分包装、与评测同停止规则；**箱数默认留空 = 按种子随机（count=None 官方流，§9.7）**，手动填箱数会改变 jitter 流，仅作探索。
- **官方固定场景** `seeds/`（`provenance.json`、`T*_specs.json`、`T*_seed.txt`，每 T 5 seed，见 §10.1）。

**有意保留的目标仓差异（勿用源仓值覆盖）**：`seeds/provenance.json`、`seeds/T*_specs.json` 的 `expected_source_sha256` 与 `scripts/README_eval_submission.md` 的 `source_fingerprint` 已按本包相对化环境**重烤**为 `978c5336…`（源仓为 `e91b2a3a…`）。环境代码本身字节级一致，仅 §3 的两个 init 精简与 `curobo.yml` 路径相对化。

> C 链代码已同步并通过包内 `py_compile` 与计分配置加载校验；端到端模型评测仍需权重 + GPU + `lerobot-py312`（不随包发布），用法见 §10。

**不随包发布**：模型权重（checkpoint）、训练数据集（`lerobot_data/`）、评测结果（`eval_result/`、`result/`）。