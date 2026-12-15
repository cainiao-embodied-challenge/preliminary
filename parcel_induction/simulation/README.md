# place_parcels_conveyor 仿真场景复现包（induction 上件）

传送带包裹上件：双臂从右侧料框取包裹，经桌面接力交接，放到左侧传送带上。
一个核心环境类派生 4 个采集场景，区别只在包裹数量/形状/标签朝向：

| 场景 (task) | 配置 (task_config) | 说明 |
|---|---|---|
| place_parcels_conveyor | parcels_nat50_cam | 单包裹：100% 标签朝下，需翻面交接后标签朝上放带 |
| place_parcel_single | place_parcel_single_cam | 单包裹，标签全朝上 |
| place_parcels_nolabel | place_parcels_nolabel_cam | 多包裹串行，标签全朝上 |
| place_parcels_same | place_parcels_same_cam | 同形状多包裹串行，标签全朝上 |

## 目录结构
```
induction/
├── README.md / requirements.txt / scene_smoke.py
├── seeds/                          # 各场景数据采集使用的 seed（空格分隔）
├── data/decode_image_bit.py        # 视频帧编解码工具(envs 运行依赖)
├── scripts/collect_data.py         # 数据采集入口
├── env_cfg/task_config/            # 场景/相机/机械臂配置
├── description/                    # 物体描述与任务指令模板(语言指令生成依赖)
├── envs/                           # 仿真环境代码(含本场景与公共基类、vendored curobo)
└── assets/
    ├── objects/parcel{,_multi}/    # 包裹资产(程序化生成纹理的 glb, 带标签贴纸)
    └── embodiments/aloha-agilex/   # 双臂 aloha-agilex 机械臂 URDF/网格(744M)
```

## 环境安装
1. 建议 python 3.10 + NVIDIA GPU + driver 支持 Vulkan。
2. 安装 python 依赖:
   `pip install -r requirements.txt`
3. 安装 vendored curobo(运动规划, 版本 0.7.8):
   `cd envs/curobo && pip install -e . && cd ../..`
4. 生成 curobo 资产绝对路径配置(克隆后必跑一次, 在 induction 根目录执行):
   `python scripts/update_embodiment_config_path.py`
   (由 `assets/embodiments/aloha-agilex/curobo_*_tmp.yml` 模板生成 `curobo_left/right.yml`;
   curobo 要求绝对路径。其余命令也均在 induction 根目录下执行。)

## 复现验证
```
cd induction
python scene_smoke.py place_parcels_conveyor 0
```
脚本重建完整场景(桌子、机械臂、传送带、料框与包裹)并渲染全部相机一帧,
PNG 保存在 `smoke_out/place_parcels_conveyor/seed0/`, 控制台打印包裹位置与朝向。
4 个场景都可作为第一个参数传入。

## 数据采集
```
python scripts/collect_data.py place_parcels_conveyor parcels_nat50_cam
```
- 流程: 先仿真攒成功 seed(写入 `data_cam/<cfg>/<task>/aloha_agilex/seed.txt` 与 `_traj_data/`),
  攒够 `episode_num` 后统一回放存盘 hdf5 + mp4 + 语言指令。
- `episode_num` 在对应 yml 中修改(当前 50)。中断后重跑会读 seed.txt 自动续采。
- 相机: 头部 D435 + 手腕 D435_Wide90 + 第三视角 D435_Wide75
  (广角相机型号定义在 `_camera_config.yml`, 第三视角由 `camera.py` 的
  third_camera_* 配置驱动, 均已含在本包内)。
- 输出: `data_cam/<cfg>/<task>/aloha_agilex/{data,video,instruction}/`。

### 数据分发说明
- 本仓库只包含代码、环境资产与配置, **不包含采集得到的数据文件**(hdf5 / mp4 / instruction)。
  训练数据由主办方另行提供(不随本仓库分发, 具体批次与获取方式见主办方通知)。
- 数据由本仓库 `scripts/collect_data.py` 在对应 commit 下生成, 也可自行采集;
  每条数据的场景布局可由 `seeds/*.txt` 逐条复现。
- 提交方须在提交包 `docs/data_report.md` 写明所用数据批次/来源、对应 induction commit、seeds、
  条数与是否补采, 以便主办方复评时核对场景与数据的一致性。

## 场景几何与摆放
- 桌子 0.74 m; 传送带在桌面左侧(程序化 box 搭建, 含支腿/护栏/斜坡),
  右侧料框放待上件包裹; 桌面中继点 (0.03, -0.11)。
- 包裹: parcel_multi 资产 5 种尺寸变体(model_data1~5.json), 顶面白色标签贴纸;
  conveyor 场景为单包裹且初始化 100% 标签朝下(姿态绕水平轴翻 180°, 叠加滑槽斜坡后标签法线朝下),
  交接走立姿桌面接力翻面分支: 右手将包裹侧立于中继点(标签朝左手)并持续夹持,
  左手从上方顶抓竖立包裹, 右手撤离, 左手翻转 90° 后标签朝上放平到传送带。
- 摆放随机性由 seed 唯一决定(`np.random.seed(seed)`), 相同 seed 复现完全一致。
  `seeds/*.txt` 是训练机采集时实际使用的 seed 快照(conveyor 为采集进行中实时快照,
  数量见对应文件; 其余为完整 50/100 条), `scene_smoke.py <task> <seed>` 可逐 seed 复现。

## 与官方 RoboTwin 的差异（本包 envs 已包含, 无需另打补丁）
基线: 官方 RoboTwin commit ea8b211 (2026-09-24)。改动:
- `envs/robot/robot.py`: 新增 `get_actual_gripper_val()`(按实测关节位置读夹爪开度,
  修复放下包裹后粘连)。
- `envs/camera/camera.py`: 支持 third_camera_type/position/forward 配置第三视角相机。
- `envs/_base_task.py`: 评测视频拼接三相机画面(`_eval_video_frame`)。
- `envs/utils/parse_hdf5.py` 依赖 `data/decode_image_bit.py`。
- `scripts/collect_data.py`: 失败日志附带 plan/check/stage 细节。
- `_camera_config.yml`: 新增 D435_Wide / Wide75 / Wide90 型号。
- `_eval_step_limit.yml` 的步数限制已合并进各场景逻辑, 评测时参考:
  place_parcels_conveyor 1200 步。

## 机械臂
aloha-agilex 双臂(aloha 6 自由度臂 + 夹爪, agilex 升降底盘), URDF/网格位于
`assets/embodiments/aloha-agilex/`, 夹具参数见 `env_cfg/task_config/_embodiment_config.yml`
引用的 `config.yml`。

## 推理评测(接自己的策略)
评测编排脚本: `scripts/eval_policy_multitask.py` / `eval_policy_server.py` / `eval_policy.sh` /
`eval_policy_xpolicylab.py`。仿真侧接口与官方 RoboTwin 一致(envs setup_demo/play_once)。
策略运行框架已随本仓库提供: `XPolicyLab/`(精简版, 只保留框架代码与 `policy/demo_policy` 模板,
不含其他策略实现与权重)。新增策略时按 `XPolicyLab/policy/demo_policy/` 的目录格式放置
(`deploy.yml` / `eval.sh` / `setup_eval_policy_server.sh` / `setup_eval_env_client.sh` /
`deploy.py` / `model.py`), 即 `induction/XPolicyLab/policy/<policy_name>/eval.sh`。

### 评测契约与提交包规范
- 协议/目录树/对接方式/复评流程: `docs/EVAL_CONTRACT.md`
- 模板: `templates/inference.yaml`、`templates/submission_README.md`、`templates/eval_scheduler.yaml`
- 评测前先安装框架依赖: `pip install -e induction/XPolicyLab`

### 提交方对接约定(固定部分由本仓库 git 提供)
提交方只按固定目录树提交 `团队名称_初赛提交材料/`(见 `docs/EVAL_CONTRACT.md` §2, 每场景一套,
`parcel_induction/` 为供包), 仿真环境(`envs/`、`env_cfg/`、`description/`、`assets/`)、seeds、
评测脚本(`scripts/eval_policy*.py`)与 `XPolicyLab/` 框架均由本仓库提供, 提交方不得修改也不要重复提交。

1. 对接方式(二选一, 在提交包 `README.md` 写明):
   - **policy 插件**: 提交方把 `infer.py` 按 `XPolicyLab/policy/demo_policy` 模板封装为
     `XPolicyLab/policy/<policy_name>/`(提供 `deploy.yml`/`eval.sh`/`setup_eval_policy_server.sh`/
     `deploy.py`/`model.py`), 说明 `policy_name` 与 `policy_conda_env`;
     主办方合并进 `induction/XPolicyLab/policy/<policy_name>/` 后执行
     `bash scripts/eval_policy.sh ...`(或 `eval_policy_multitask.py --policy-name ...`)。
   - **远端策略服务**: 提交方自行拉起 server, 实现 `docs/EVAL_CONTRACT.md` §1 的协议与生命周期
     (`reset`/`prepare_policy_case`/`get_action`/`notify_trial_end`), 写明 `host`/`port`/`transport`;
     主办方用 `--policy-server-ip/--policy-server-port` 直接评测。
2. 提交包 `README.md` 必须写清: 任务编号↔场景映射(task_name/task_config/seeds)、
   `policy_name`、conda 环境、权重路径与 sha256、`action_type`、`frequency`、推理启动命令、
   `configs/inference.yaml` 路径、本地运行/评测命令、数据来源(所用 induction commit、seeds、是否补采)、
   自评结果表(格式同 `templates/submission_README.md`), 并写明
   **"最终成绩以主办方复评结果为准"**。
3. `configs/inference.yaml` 按 `templates/inference.yaml` 填全(含 action_type/frequency/预处理/
   device/dtype/seed/deterministic 等), 不得留空; `requirements.txt` 用精确版本; `INSTALL.md` 写明
   Python/CUDA/驱动/SAPIEN/PyTorch 版本与运行步骤。
4. 提交方提交前用本仓库做单 seed 冒烟: 合并其 policy 后跑 `scripts/eval_policy.sh`(或按
   `docs/EVAL_CONTRACT.md` §5 的复评流程)。主办方复评用 `eval_policy_multitask.py`/`eval_policy.sh`
   按内部选定的评测种子(由 `--seed`/`--test-num` 生成, 不对外公布)全量执行; 评测 `task_config`
   必须显式指定(`parcels_nat50_cam` 等), `env_cfg_type` 填 XPolicyLab profile 名 `aloha_agilex`
   (下划线)。`seeds/*.txt` 仅为数据采集 seed 快照, 不是评测种子清单。
   提交方自评与复评不要求逐 episode 逐位一致, 成功率差应落在基线带宽内, 有争议按
   `docs/EVAL_CONTRACT.md` §5 仲裁。