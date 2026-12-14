# 维护与上传约定

## 上传仿真代码

将供包 Parcel Induction、拣选 Sorting 和码托 Palletizing 的代码分别放入 `parcel_induction/simulation/`、`sorting/simulation/`、`palletizing/simulation/`。保留原代码许可和必要资产说明，按各目录 README 补充安装、采集与推理命令，并更新首页资源状态。

上传已有项目时保留其依赖文件和版本约束，不要直接移动其 `.git/`、本地虚拟环境或缓存。若三个场景共享代码，可在实际实现上传后整理公共模块。

## 上传数据

三个场景的数据分别放在 `parcel_induction/data/`、`sorting/data/`、`palletizing/data/`，小样本可放入各场景目录下的 `samples/`。完整数据分包发布，各场景维护 `data/datasets.template.json` 下载清单；每个包说明任务覆盖、环境版本、episode 数量、格式、许可与 SHA-256。

各场景的 `data/raw/` 和 `data/processed/` 默认忽略，避免将本地完整数据直接写入 Git 历史。需要通过 Git LFS 发布时，先配置跟踪规则，再调整对应忽略项，确认配额及上传结果。

## 发布版本

每次资源更新记录环境代码、场景资产、数据和基线之间的兼容关系。确认 README 中的安装与运行命令可用后，再将对应资源状态改为已发布。正式评测参数及提交接口确定后同步更新 `docs/`。

## 问题反馈

请在 Issue 中说明场景、任务编号、资源版本、系统和 GPU 环境、执行命令、报错日志与最小复现步骤。
