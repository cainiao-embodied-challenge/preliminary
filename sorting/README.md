# sorting 分拣场景复现包

4 个语言指令分拣场景共享同一套双臂 aloha-agilex 机械臂、公共基类与资产，每个场景一个环境类 + 一份采集种子。四个场景的目标颜色与件数均为固定配置（不是任意颜色/件数）：

| 任务 (task) | 场景与指令 |
|---|---|
| crate_transfer_by_instruction | 双箱转运: 桌面两侧各一个无隔板长箱(左箱有货, 右箱空); **目标固定为 1 个红色罐**, 双臂经桌面中线接力把它从左箱搬到右箱 |
| shelf_pick_by_instruction | 语言选择性下架: 货架 6 个货物按颜色分组, 桌面无隔板灰箱; **目标固定为 2 个黄色圆柱**(左右臂各 1 个), 其余 4 个异色货物必须留架 |
| sort_goods_from_shelf_into_crate | 货架取货入箱: 货架 4 个货物**固定为红罐/黄柱/蓝盒/绿盒各 1 个**, 侧抓+腕部翻转 90°, 放入桌面四色分区箱对应色区 |
| shelf_seed_by_color | 按色分拣上架: 4 个彩色盒**固定为红/黄/蓝/绿各 1 个**, 从墙边箱顶夹取, 腕部翻转平放上架到对应颜色垫片(左臂下层/右臂上层) |

## 目录结构
```
sorting/
├── README.md / requirements.txt / scene_smoke.py
├── seeds/<task>_seed.txt          # 每个任务数据采集使用的 80 个摆放松子(存档快照)
├── data/decode_image_bit.py       # 视频帧编解码工具(envs 运行依赖)
├── description/                   # 物体描述与任务指令模板(语言指令生成依赖)
├── scripts/collect_data.py        # 数据采集入口(仿真攒种子 + 回放存盘 + 生成语言指令)
├── scripts/eval_submission.{sh,py} # 一键评测入口（固定 20 + 现场随机 20，LeRobot PI05）
├── scripts/eval_policy.{sh,eval_policy_multitask.py,server.py,xpolicylab.py,update_embodiment_config_path.py}
│                                  # 底层策略评测框架 / curobo 绝对路径配置生成
├── env_cfg/task_config/           # 公共配置 + 每任务 <task>_cam.yml 采集配置 + _eval_step_limit.yml
├── env_cfg/robot/                 # XPolicyLab 机械臂 profile 配置
├── envs/                          # 4 个场景环境 + 公共基类/camera/utils/robot + vendored curobo
├── XPolicyLab/                    # 精简策略运行框架（含内置 policy/Lerobot_Pi05 适配器）
├── docs/EVAL_CONTRACT.md          # 评测契约与提交包规范
├── templates/                     # 提交方推理参数/提交说明模板
└── assets/                        # 共享物体网格 + embodiments/aloha-agilex 机械臂 URDF(744M)
```

## 环境安装
1. 建议使用 conda 管理 Python 3.10 环境；支持 NVIDIA CUDA 或 AMD ROCm GPU（driver 需支持 Vulkan）。
2. 安装 python 依赖:
   `pip install -r requirements.txt`
3. 安装 vendored curobo(运动规划, 版本 0.7.8):
   `cd envs/curobo && pip install -e . && cd ../..`
4. 生成 curobo 资产绝对路径配置(克隆后必跑一次, 在 sorting 根目录执行):
   `python scripts/update_embodiment_config_path.py`
   (由 `assets/embodiments/aloha-agilex/curobo_*_tmp.yml` 模板生成 `curobo_left/right.yml`;
   curobo 要求绝对路径。其余命令也均在 sorting 根目录下执行。)

> GPU 后端的统一切换：`export ROBOTWIN_GPU_PROFILE=amd` 自动使用 MPLib + SAPIEN 默认光栅化；`nvidia` 使用 CuRobo（已安装时）+ RT；默认 `auto` 会按 PyTorch HIP/CUDA 自动判断。AMD 服务器无需安装 CuRobo。`ROBOTWIN_PLANNER_BACKEND` 与 `ROBOTWIN_CAMERA_SHADER` 仍可做细粒度覆盖。依赖版本已使用 `sapien==3.0.1`。


## 复现验证
```
cd sorting
python scene_smoke.py crate_transfer_by_instruction 0
python scene_smoke.py shelf_pick_by_instruction 0
python scene_smoke.py sort_goods_from_shelf_into_crate 0
python scene_smoke.py shelf_seed_by_color 0
```
脚本为对应 seed 重建完整场景(桌子、机械臂、货物与货架/箱体)并渲染全部相机一帧, PNG 保存在 `smoke_out/<task>/seed<N>/`, 控制台打印货物位置与几何摘要。

## 数据采集
```
cd sorting
python scripts/collect_data.py crate_transfer_by_instruction crate_transfer_by_instruction_cam
python scripts/collect_data.py shelf_pick_by_instruction shelf_pick_by_instruction_cam
python scripts/collect_data.py sort_goods_from_shelf_into_crate sort_goods_from_shelf_into_crate_cam
python scripts/collect_data.py shelf_seed_by_color shelf_seed_by_color_cam
```
- 流程: 先仿真攒成功 seed(写入 `data/<cfg>/<task>/aloha_agilex/seed.txt` 与 `_traj_data/`),
  攒够 `episode_num`(当前 80)后统一回放存盘 hdf5 + mp4 + 语言指令。中断后重跑会读 seed.txt 自动续采。
- 相机: 头部 D435 + 左右腕 D435 + 固定第三视角 `front_camera` D435（`_camera_config.yml`，320×240）。
  采集与 LeRobot 数据集均保留这 4 路；评测端将 `front_camera` 映射为 `cam_third_view`，策略实际
  使用哪些视觉输入由 checkpoint `config.json` 的 VISUAL `input_features` 决定（3 路或 4 路均可）。
- 输出: `data/<cfg>/<task>/aloha_agilex/{data,video,instruction}/`, 每集指令写入
  `instruction/episode_<idx>.json`(seen 采样指令 + unseen 泛化指令)。
- `seeds/<task>_seed.txt` 是训练时实际使用的 80 个 seed 快照; 如需按该快照重放,
  将其复制为 `data/<cfg>/<task>/aloha_agilex/seed.txt` 并把 yml 的 `use_seed` 改为 `true`。

### 数据分发说明
- 本仓库只包含代码、环境资产与配置, **不包含采集得到的数据文件**(hdf5 / mp4 / instruction)。
  训练数据由主办方另行提供(不随本仓库分发, 具体批次与获取方式见主办方通知)。
- 数据由本仓库 `scripts/collect_data.py` 在对应 commit 下生成, 也可自行采集;
  每条数据的场景布局可由 `seeds/*.txt` 逐条复现。
- 提交方须在提交包 `docs/data_report.md` 写明所用数据批次/来源、对应 sorting commit、seeds、
  条数与是否补采, 以便主办方复评时核对场景与数据的一致性。

## 语言指令体系
- `description/task_instruction/<task>.json`: 每任务一份指令模板(full_description/schema/
  preference/seen/unseen)。seen 模板与训练数据集的 task 文本逐字一致。
- `description/objects_description/*.json`: 货物描述词表, seen 为训练数据原文用词,
  unseen 为同义改写(评测泛化用)。
- `description/utils/generate_episode_instructions.py`: 按占位符采样生成每集指令。
  采集时由 `scripts/collect_data.py` 自动调用; 也可独立运行(需先完成采集生成
  `data/<cfg>/<task>/aloha_agilex/scene_info.json`):
  `python description/utils/generate_episode_instructions.py <task> <cfg> --seed 7`。
- 占位符约定: `{A}` 等大写占位符对应 env `play_once()` 返回的 episode info
  (指向 objects_description 下的 json 路径), 小写单字母(如 `{a}`)为左右臂, 由生成器自动补全。

## 场景几何与摆放
- 桌子 0.74 m, 双 tier 开放货架(层高 0.42 m / 0.58 m)与货物/箱体/垫片均为本包资产或程序化搭建。
- crate_transfer_by_instruction: 两个无隔板长箱(长轴沿 Y)分别位于桌面两侧 x=±0.35,
  中间留空档; 左箱 4 个货物按 2×2 摆放, **目标固定为 1 个红色罐**(其余 3 个异色货物留原处)。
  双臂都够不到对侧箱, 转运必须经桌面中线接力(左臂取货放中线, 右臂接起放入目标箱)。
- shelf_pick_by_instruction: 货架两层共 6 个货物按颜色分组; 桌面灰箱无隔板。
  **目标固定为 2 个黄色圆柱**(左右臂各 1 个), 其余 4 个异色货物必须留在架上。
- sort_goods_from_shelf_into_crate: 货架两层放 4 个货物, **固定为红罐/黄柱/蓝盒/绿盒各 1 个**,
  侧面抓取后腕部俯仰 90° 使货物平挂于夹爪下, 放入桌面四色分区箱对应色区。
- shelf_seed_by_color: 4 个彩色盒**固定为红/黄/蓝/绿各 1 个**, 初始位于墙边箱顶;
  夹取后腕部翻转平放, 放到货架对应颜色垫片上(左臂下层/右臂上层)。
- 摆放随机性由 seed 唯一决定(`np.random.seed(seed)`), 相同 seed 复现完全一致。
  `seeds/*.txt` 是训练机采集时实际使用的成功 seed 快照(四个场景均为完整 80 条),
  `scene_smoke.py <task> <seed>` 可逐 seed 复现。

## 与官方 RoboTwin 的差异（本包 envs 已包含, 无需另打补丁）
- 4 个分拣任务环境与公共基类(crate 转运/选择性下架/分区货架/按色上架)为本包新增。
- `envs/camera/camera.py`: 新增 world 全景相机取帧 `get_world_rgb()`(评测回放用)。
- `envs/utils/parse_hdf5.py` 依赖 `data/decode_image_bit.py`。
- `_camera_config.yml` 为实际训练机位配置(head/wrist 均 D435, 320×240)。
- `_eval_step_limit.yml` 的步数限制已合并进各场景逻辑, 评测时参考:
  shelf_seed_by_color 1000 步、sort_goods_from_shelf_into_crate 1500 步、
  shelf_pick_by_instruction 1800 步、crate_transfer_by_instruction 2000 步。
- 评测成功判定(`check_success()`)为**目标区位置判定**: 需搬运货物落在目标箱体/货架槽位/
  垫片的目标区域内且高度贴近支撑面, 未参与搬运的货物保持在初始位置, 双臂夹爪张开不夹带货物;
  货物就位后不再撤销。四个任务统一执行穿模判定(货-货互穿严格一票否决、货-硬静态物穿透
  一票否决); shelf_seed_by_color 额外允许货-垫片软接触按压, 阈值为 8mm(垫片厚度 4mm +
  通用基线 4mm)。判定细节见各场景 `envs/<task>.py`。

## 机械臂
aloha-agilex 双臂(aloha 6 自由度臂 + 夹爪, agilex 升降底盘), URDF/网格位于
`assets/embodiments/aloha-agilex/`, 夹具参数见 `env_cfg/task_config/_embodiment_config.yml`
引用的 `config.yml`。

## 推理评测(接自己的策略)

### 一键评测入口（官方 20 固定 + 20 现场随机）
提交方/用户只需提供 LeRobot PI05 微调 checkpoint 目录，推理框架固定使用 stock LeRobot 0.7.x
（`PI05Policy.from_pretrained` + `make_pre_post_processors`，transformers 5.x、无补丁；基座
`https://huggingface.co/lerobot/pi05_base`），兼容 NVIDIA CUDA 与 AMD ROCm。入口自动探测仿真
conda 环境、带 LeRobot 0.7.x 的策略 conda 环境与 GPU：
```bash
cd sorting
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
# 可选：传入推理参数文件 / 覆盖少量参数
bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir> \
  --infer-params templates/infer_params.yaml \
  --dtype bf16 --action-chunk-steps 25 --gpus 0
```
- 模型路径：LeRobot checkpoint 目录（`config.json` + `model.safetensors` +
  `policy_preprocessor.json/.safetensors` + `policy_postprocessor.json/.safetensors`），
  也可指向包含 `pretrained_model/` 或 `checkpoints/...` 的父目录自动查找。
- 评测构成（共 40 条）：
  - **固定 20 条（每场景 5 条，每次一致）**：按 `seeds/<task>_seed.txt` 快照取值：
    shelf_seed_by_color `[0,84,21,32,42]`、sort_goods_from_shelf_into_crate `[0,10,20,30,40]`、
    shelf_pick_by_instruction `[14,81,91,101,111]`、crate_transfer_by_instruction `[13,113,140,153,164]`（该场景索引 39 替代 40）；
  - **随机 20 条（每场景 5 条，每次现场随机生成）**：每次评测现场生成新候选 seed
    （排除四场景全部采集 seed、场景间不重复），先用脚本化专家 `play_once()` + `check_success()`
    预检可解性，不可解 seed 自动跳过并补足到 5 条；`summary` 只记录实际评测 seed 与成功率，
    不固化/不保存候选池（`--random-seed` 可复现本次随机批次，默认每次自动生成）。
- 推理参数：默认 `action_type=joint`(14 维)、`frequency=30`、默认三路相机
  `cam_head/cam_left_wrist/cam_right_wrist`（checkpoint 含 `cam_third_view` 时自动补入第四路）、
  四场景固定指令；可覆盖 dtype(`auto|bf16|fp32`)、`action_chunk_steps`（0=checkpoint 默认）、
  `inference_seed`、`random_seed`、`cameras`、`prompts` 等。`norm_stats` / `tokenizer_path` 保持
  `null`（LeRobot 0.7.x 使用 checkpoint 自带 processor/tokenizer），详见 `templates/infer_params.yaml`。
- 输出：`eval_result/eval_submission/<时间戳>/summary.json`、`summary.txt`（分场景 fixed/random/total
  成功数、完成数、成功率、实际评测 seeds）与逐场景日志 `scenes/<task>/{fixed,random}/eval.log`；
  退出码非 0 表示有场景失败或未跑满。
- 环境探测：默认自动寻找带 `torch` + `lerobot>=0.7.1` 的 conda Python 环境
  （stock `PI05Policy.from_pretrained` + `make_pre_post_processors`，transformers 5.x，无补丁）；
  也可用 `LEROBOT_PI05_PYTHON=/path/to/python`、`--policy-env` 或
  `--eval-env-conda-env` 显式指定。内置适配器与仿真客户端统一使用 `legacy_tcp`。

底层策略运行框架与协议: `scripts/eval_policy_multitask.py` / `eval_policy_server.py` / `eval_policy.sh` /
`eval_policy_xpolicylab.py`。仿真侧接口与官方 RoboTwin 一致(envs setup_demo/play_once)。
`XPolicyLab/` 为精简版，包含 `policy/demo_policy` 模板与内置 `policy/Lerobot_Pi05/`（LeRobot 0.7.x
stock PI05 适配器，直接加载 checkpoint 自带的 pre/post processor，传输 `legacy_tcp`），提交方无需修改。
评测前先安装框架依赖: `pip install -e sorting/XPolicyLab`。

### 评测契约与提交包规范
- 协议/目录树/对接方式/复评流程: `docs/EVAL_CONTRACT.md`
- 模板: `templates/infer_params.yaml`、`templates/inference.yaml`、`templates/submission_README.md`、`templates/eval_scheduler.yaml`

### 提交方对接约定(固定部分由本仓库 git 提供)
提交方按初赛提交材料目录树提交 `团队名称_初赛提交材料/`(目录树与必填字段见
`docs/EVAL_CONTRACT.md` §2/§3 与 `templates/submission_README.md`)。

仿真环境(`envs/`、`env_cfg/`、`description/`、`assets/`)、seeds、
评测脚本(`scripts/eval_submission.*`、`scripts/eval_policy*.py`)、`XPolicyLab/` 框架(含内置
`Lerobot_Pi05` 适配器)均由本仓库提供, 提交方不得修改也不要重复提交。

1. 对接方式: 默认一键入口 `bash scripts/eval_submission.sh --model-path <LeRobot_PI05_ckpt_dir>
   [--infer-params <yaml/json>]`。提交方将 LeRobot PI05 微调 checkpoint 放在 `models/`
   （`config.json`/`model.safetensors`/`policy_preprocessor.json`/`policy_postprocessor.json`），
   推理参数放在 `configs/infer_params.yaml` / `configs/inference.yaml`（按 `templates/` 模板
   填全），并在 README 写明 `model_path`、`action_type=joint`、`frequency=30`、一键评测命令与自评结果。
2. 提交包 `README.md` 必须写清: 任务编号↔场景映射(task_name/task_config/seeds)、
   `model_path` 与 `model.safetensors` sha256、`action_type`、`frequency`、推理启动命令、
   `configs/inference.yaml` 路径、本地运行/评测命令、
   数据来源(所用 sorting commit、seeds、是否补采)、自评结果表(格式同 `templates/submission_README.md`),
   并写明 **"最终成绩以主办方复评结果为准"**。
3. `configs/inference.yaml` 按模板填全(含 action_type/frequency/
   预处理/device/dtype/seed/deterministic 等), 不得留空; `code/requirements.txt` 用精确版本;
   `code/INSTALL.md` 写明复现步骤与 Python/CUDA/ROCm/驱动/SAPIEN/PyTorch 版本。
4. 提交方提交前用一键入口做冒烟与自评: `bash scripts/eval_submission.sh --model-path <ckpt>
   --infer-params <yaml>`（固定 20 + 现场随机 20，共 40 条）；主办方复评使用同一入口与相同的
   固定 20 seed 规则，随机 20 每次现场生成（排除采集 80 seed、专家预检过滤不可解布局）。
   固定 20 可逐 seed 对齐；随机 20 按同分布成功率对比。有争议按 `docs/EVAL_CONTRACT.md` §4 仲裁。