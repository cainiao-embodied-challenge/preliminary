# 采集数据

三个场景各自在场景目录的 `data/` 中管理公开采集数据、小样本与下载清单。当前数据尚未上传，清单模板不代表已发布数据。

## 场景与数据入口

| 场景 | 数据目录 | 对应仿真 |
| --- | --- | --- |
| 供包 Parcel Induction | [parcel_induction](../parcel_induction/data/README.md) | [simulation/](../parcel_induction/simulation/README.md) |
| 拣选 Sorting | [sorting](../sorting/data/README.md) | [simulation/](../sorting/simulation/README.md) |
| 码托 Palletizing | [palletizing](../palletizing/data/README.md) | [simulation/](../palletizing/simulation/README.md) |

每个场景的数据与仿真一一对应，按任务编号、环境版本和数据版本进行管理。

## 存放方式

| 内容 | 位置 | 用途 |
| --- | --- | --- |
| 数据清单 | `<场景>/data/datasets.template.json` | 记录版本、任务覆盖、下载地址、大小与校验值 |
| 场景小样本 | `<场景>/data/samples/` | 各场景可公开的小样本与读取示例 |
| 通用格式说明 | [DATA_FORMAT.md](DATA_FORMAT.md) | 跨场景的数据字段与样例组织说明 |
| 本地完整数据 | `<场景>/data/raw/`、`<场景>/data/processed/` | 采集与训练数据，默认不纳入普通 Git 历史 |

完整数据集建议按场景和版本分包，使用对象存储、数据托管平台或 GitHub Releases 发布，仓库保留下载清单。需要将二进制文件纳入版本管理时，可先配置 Git LFS。

GitHub 网页上传单文件上限为 25 MiB，普通 Git 推送不支持超过 100 MiB 的文件，见 [GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。

## 发布数据

1. 分别放入 `parcel_induction/data/`、`sorting/data/`、`palletizing/data/` 对应目录，明确任务编号 S1–S4、P1–P4 或 T1–T4。
2. 记录环境版本、采集配置、episode 数量、数据字段及单位。
3. 在数据包中附字段说明、读取示例和适用的数据许可。
4. 上传数据包后，复制各场景 `data/datasets.template.json` 为对应版本清单，填写实际下载地址、文件大小和 SHA-256 校验值。
5. 在此页补充数据版本、任务覆盖与下载清单链接。

## 数据格式

具体格式随采集代码发布。每条轨迹建议能够关联场景、任务、环境版本、观测、动作与终止状态，说明图像编码、状态/动作单位、采样频率及时间对齐方式。

选手可以在开放仿真环境中补采数据。训练使用的官方数据与自行补采数据应分别记录，提交时说明各来源及处理流程。

## 数据版本

尚无已发布版本。发布后在本节列出版本、场景、任务、episode 数量、许可和清单链接。
