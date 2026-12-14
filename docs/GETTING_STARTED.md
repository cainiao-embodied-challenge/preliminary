# 环境安装与使用

仿真代码尚未上传。本页列出各场景发布时应提供的信息；当前没有可执行的安装、采集或训练命令。

## 环境发布后

1. 选择一个明确的仓库 release/tag，阅读对应场景 README。
2. 按版本说明准备操作系统、Python、GPU 驱动、CUDA 与仿真依赖。
3. 下载同版本场景资产，校验文件，再运行场景提供的最小示例。
4. 确认机器人、摄像头、物体与任务能够正常初始化。
5. 按场景提供的命令采集数据，并记录任务编号、环境版本与采集配置。
6. 基于 π0.5 进行训练适配，并运行本地闭环验证。

## 场景入口

| 场景 | 安装、启动与采集说明 |
| --- | --- |
| 供包 | [envs/supply/README.md](../envs/supply/README.md) |
| 拣选 | [envs/picking/README.md](../envs/picking/README.md) |
| 拆码托 | [envs/palletizing/README.md](../envs/palletizing/README.md) |

三个场景均需在代码发布时写明：依赖及版本、资产获取方式、任务配置、观测和动作格式、重置/终止条件、采集命令、数据格式与推理示例。安装依赖应由实际仿真代码确定。

## 数据与模型

公开数据版本记录在 [data/manifests](../data/manifests/)。模型基座与场景适配见 [baselines/pi05](../baselines/pi05/README.md)。训练用数据可来自已发布数据和开放仿真环境中的补采数据，提交时说明各来源的使用情况。
