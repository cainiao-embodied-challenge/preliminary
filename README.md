# 菜鸟集团全球具身实景挑战赛 · 初赛

**Cainiao Global Embodied Intelligence Challenge — Preliminary Round**

基于开源 **π0.5**，围绕 **供包 Parcel Induction、拣选 Sorting、码托 Palletizing** 三个场景完成 **12项任务**。每个场景分别提供介绍、对应数据和仿真环境代码，选手可在开放仿真环境中补采数据。

**每场景4项任务，提交一个场景模型；共提交3个模型。正式评测集由菜鸟侧统一设定、运行并打分。**

> 当前为资源准备阶段。场景介绍已整理，实际仿真代码、采集数据与基线适配待上传。

## 资源状态

请先选择场景，再查看该场景的介绍、数据与仿真环境。

| 场景 | 介绍 | 数据 | 仿真环境代码 |
| --- | --- | --- | --- |
| 供包 Parcel Induction | [场景介绍](parcel_induction/README.md) | [data/](parcel_induction/data/README.md) | [simulation/](parcel_induction/simulation/README.md) |
| 拣选 Sorting | [场景介绍](sorting/README.md) | [data/](sorting/data/README.md) | [simulation/](sorting/simulation/README.md) |
| 码托 Palletizing | [场景介绍](palletizing/README.md) | [data/](palletizing/data/README.md) | [simulation/](palletizing/simulation/README.md) |

## 仓库结构

```text
.
├── parcel_induction/         # 供包 Parcel Induction
│   ├── README.md             # 场景介绍与任务
│   ├── data/                 # 供包数据、清单与读取说明
│   └── simulation/           # 供包仿真环境代码
├── sorting/                  # 拣选 Sorting
│   ├── README.md
│   ├── data/
│   └── simulation/
├── palletizing/              # 码托 Palletizing
│   ├── README.md
│   ├── data/
│   └── simulation/
├── docs/                     # 公共安装、数据、提交与评测说明
├── baselines/pi05/           # π0.5 基线适配
└── CONTRIBUTING.md           # 资源维护与上传约定
```

## 参赛流程

1. 选择场景，阅读该场景的介绍与4项任务。
2. 进入场景内的 `simulation/` 获取仿真环境，进入 `data/` 获取对应数据。
3. 按需在该场景环境中补采数据，基于 π0.5 完成训练、微调与本地验证。
4. 按 [提交说明](docs/SUBMISSION.md) 提交三个场景的模型和复现材料。
5. 由菜鸟侧统一组织正式评测，按 [评测规则](docs/EVALUATION.md) 评分。

## 公共指南

[任务总览](docs/TASKS.md) · [环境安装](docs/GETTING_STARTED.md) · [仿真资源](docs/SIMULATION.md) · [数据发布](docs/DATA.md) · [数据格式](docs/DATA_FORMAT.md) · [π0.5 基线](baselines/pi05/README.md)

## 数据与许可证

三个场景的数据与仿真分别管理，发布时注明兼容环境版本、任务覆盖、下载地址、校验值及许可。小样本可放入各场景 `data/samples/`；完整数据集按场景分包发布，并维护该场景的数据清单。

代码与数据许可将在相应资源发布时分别明确。第三方代码、模型及资产遵循各自许可；π0.5 参见 [Physical Intelligence / OpenPI](https://github.com/Physical-Intelligence/openpi)。

## 问题反馈

请通过 Issues 提供场景、任务编号、资源版本与复现步骤。提交入口、日程及正式接口另行发布。

---

**English overview.** Choose a scenario first: **Parcel Induction**, **Sorting**, or **Palletizing**. Each scenario directory contains its introduction (`README.md`), dataset resources (`data/`), and simulation code (`simulation/`). Participants build on π0.5, cover four tasks per scenario, and submit three models in total. Additional data collection is supported in the released environments. Cainiao defines the official evaluation set, runs the models, and produces the scores.
