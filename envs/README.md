# 仿真环境

三个场景的代码分别放在下列目录。每个场景覆盖四项任务，当前等待上传实际实现。

| 目录 | 场景 | 任务 |
| --- | --- | --- |
| [supply](supply/README.md) | 供包 | S1–S4 |
| [picking](picking/README.md) | 拣选 | P1–P4 |
| [palletizing](palletizing/README.md) | 拆码托 | T1–T4 |

共用的机器人、传感器和仿真工具可在代码上传后提取到 `envs/common/`，无需预先复制三份。

发布时应固定上游 RoboTwin 2.0 的兼容版本，说明自定义扩展与资产许可。正式评测环境版本由菜鸟侧统一确定。
