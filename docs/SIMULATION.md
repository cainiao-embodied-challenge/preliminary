# 仿真环境

三个场景的代码分别放在下列目录。每个场景覆盖四项任务，当前等待上传实际实现。

| 仿真目录 | 场景 | 任务 | 对应数据 |
| --- | --- | --- | --- |
| [parcel_induction](../parcel_induction/simulation/README.md) | 供包 Parcel Induction | S1–S4 | [data/](../parcel_induction/data/README.md) |
| [sorting](../sorting/simulation/README.md) | 拣选 Sorting | P1–P4 | [data/](../sorting/data/README.md) |
| [palletizing](../palletizing/simulation/README.md) | 码托 Palletizing | T1–T4 | [data/](../palletizing/data/README.md) |

共用的机器人、传感器和仿真工具可在代码上传后提取到 `simulation_common/`，无需预先复制三份。

发布时应固定上游 RoboTwin 2.0 的兼容版本，说明自定义扩展与资产许可。正式评测环境版本由菜鸟侧统一确定。
