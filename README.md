# 菜鸟集团全球具身实景挑战赛

**Cainiao Global Embodied Intelligence Challenge**

面向真实物流作业的具身智能挑战：基于开源 **π0.5**，在 **供包、拣选、拆码托** 三个仿真场景中完成 **12 项任务**。

本仓库用于发布赛事说明、仿真环境、配套数据与基线使用指南。选手可在开放环境中补采数据，按场景提交三个模型；菜鸟侧统一设定正式评测集、运行评测并打分。

> 当前为仓库初始版本。仿真代码、数据、基线适配和正式接口尚待上传，当前版本不包含可运行的仿真或训练程序。

## 赛事概览

| 场景 | 任务 | 模型提交 | 作业目标 |
| --- | --- | --- | --- |
| 供包 | S1–S4 | 1 个供包模型 | 从斜槽来料到输送线接收，完成分离、接力与按需翻面 |
| 拣选 | P1–P4 | 1 个拣选模型 | 根据颜色、数量和目标区域完成拣选、投放与双臂交接 |
| 拆码托 | T1–T4 | 1 个拆码托模型 | 完成规则垛与混合垛的码托、拆托及稳定性控制 |

**每场景 4 项任务，由同一个场景模型覆盖；共提交 3 个模型，完成 12 项任务。**

## 参赛流程

1. 阅读 [任务说明](docs/TASKS.md)，了解三个场景的目标与成功条件。
2. 按 [环境指南](docs/GETTING_STARTED.md) 获取并安装已发布的仿真环境。
3. 获取 [公开数据](data/README.md)，也可在开放环境中补采任务数据。
4. 基于 [π0.5](baselines/pi05/README.md) 完成场景适配、训练与本地验证。
5. 按 [提交说明](docs/SUBMISSION.md) 准备三个模型及复现材料。
6. 由菜鸟侧在统一正式评测集上运行并 [评分](docs/EVALUATION.md)。

## 资源状态

| 资源 | 入口 | 状态 |
| --- | --- | --- |
| 12 项任务说明 | [任务清单](docs/TASKS.md) | 已整理 |
| 供包仿真环境 | [envs/supply](envs/supply/README.md) | 待上传 |
| 拣选仿真环境 | [envs/picking](envs/picking/README.md) | 待上传 |
| 拆码托仿真环境 | [envs/palletizing](envs/palletizing/README.md) | 待上传 |
| 采集数据与版本清单 | [data](data/README.md) | 待上传 |
| π0.5 场景基线 | [baselines/pi05](baselines/pi05/README.md) | 待适配 |
| 正式评测与提交接口 | [评测](docs/EVALUATION.md) / [提交](docs/SUBMISSION.md) | 细则待发布 |

## 仓库结构

```text
.
├── README.md
├── docs/                     # 任务、安装、提交和评分说明
├── envs/
│   ├── supply/               # 供包场景代码与配置
│   ├── picking/              # 拣选场景代码与配置
│   └── palletizing/          # 拆码托场景代码与配置
├── baselines/pi05/           # π0.5 适配与基线说明
├── data/
│   ├── manifests/            # 数据版本、下载地址与校验信息
│   └── samples/              # 后续添加可公开的小样本
└── CONTRIBUTING.md           # 维护与上传约定
```

## 数据与评测

开放仿真环境支持选手进行数据补采。训练数据来源、补采方法、任务覆盖与数据处理过程需在提交材料中说明。

正式评测由菜鸟侧统一组织，覆盖 S1–S4、P1–P4、T1–T4。任务成功率、作业节拍及 GPU 资源消耗等指标的计算口径，以正式评测细则为准。本地验证结果用于调试，最终成绩由菜鸟侧公布。

## 许可证与反馈

本项目的代码与数据许可证将在相应资源发布时分别明确。第三方代码、模型与资产沿用各自许可；π0.5 参见 [Physical Intelligence / OpenPI](https://github.com/Physical-Intelligence/openpi)。

环境安装、任务配置和数据使用问题可通过本仓库 Issues 反馈，请附场景、任务编号、资源版本和复现步骤。正式评测材料的提交入口与赛事日程另行发布。

---

**English overview.** This challenge covers 12 logistics tasks across three simulation scenarios: parcel induction, picking, and palletizing/depalletizing. Participants build on the open-source π0.5 model and submit one model per scenario, three models in total. Simulation environments will be released for local development and additional data collection. Cainiao defines the official evaluation set, executes the submitted policies, and produces the scores. Simulation code, datasets, baseline adaptations, and final interfaces are pending release.
