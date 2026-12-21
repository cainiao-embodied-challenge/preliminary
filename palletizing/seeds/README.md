# palletizing_v3 评测种子(新契约:每 T 5 固定 + 5 随机)

本目录由 `scripts/make_pallet_v3_eval_seeds.py` 生成,**只读 conversion.json + 任务 config,无仿真、无 GPU**(用 `RoboTwin_py310` 解释器运行)。它替代已归档的 102 条 manifest builder(`eval_script_backup_20261216/scripts/make_pallet_v3_eval_manifest.py`)。

> **新契约分数绝不与旧 102 条(权威 0/102)并列比较。** 选择规则、相机模式、训练数据均已变更。

> **交接包指纹偏差(本包专属)**:本包 attest 指纹 `978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a`。
> 与源仓权威指纹 `e91b2a3a305c8c73b6d0e8855e819a10f2988b6429669f9ab08a8668ddf0961c` 的**唯一差异** =
> `assets/embodiments/ur5-wsg/curobo.yml` 的 `urdf_path`/`collision_spheres` 由绝对路径改为相对路径(可移植性修正)。
> curobo **不被评测运行时加载**(仅被 `source_fingerprint` 整目录哈希),故场景 jitter/counts **逐字复现不变**,节奏/判分/相机契约不变。
> 种子再生成须在源仓(e91b2a3a)进行;本包 baked seeds 为权威。

## 文件

| 文件 | 内容 |
|---|---|
| `T{1..4}_seed.txt` | 该 variant 的**训练种子并集**(升序、去重),每行一个 seed。T1=51 / T2=52 / T3=59 / T4=46。 |
| `T{1..4}_specs.json` | `seed → 规范场景 spec`(并集内每个 seed 一条)。spec 可直接 `make_task(variant=…, **spec)` 驱动 `setup_demo`。 |
| `provenance.json` | 指纹、8 个源、每源每 T episode 计数、每 T 并集/clean 计数、固定索引与固定 seed、生成时间。 |

## 数据来源(训练并集)

训练数据 = `lerobot_data/palletizing_v1216_nodepth_overview`(3 路 head/wrist/overview、nodepth、7 维 ur5_suction、fps10)。该合并集本身不带 seed 列,种子从构成它的 8 个 `_ndov` 源的 `T*/conversion.json` 提取:

```
palletizing_v3_ndov                  (base)
palletizing_v3_dagger_d005_ndov
palletizing_v3_dagger_d010_ndov
palletizing_v3_dagger_d015_ndov
palletizing_v3_ext_d025_ndov
palletizing_v3_ext_d040_ndov
palletizing_v3_ext_s20_ndov
palletizing_v3_ext_s30_ndov
```

## 指纹闸

所有 episode 的 `attributes.source_sha256` 必须等于**当前神圣源**的 live 指纹:

```
978c5336aed70bbbcfa9ef4be1a2d0a96e14cace4c2e5f0052c6dcf8fbc7150a
```

live 指纹由 `envs.palletizing_v3.config.load_config(None)` + `dataset.source_fingerprint(config)['sha256']` 计算(哈希 `envs/palletizing_v3` + `env_cfg/palletizing_v3` + 引用 config + `assets/embodiments/ur5-wsg`,排除 `dataset.py`/`native_io.py`)。任一不符即 abort——说明神圣 env/config 已漂移,保留场景不再可逐位复现。

## 去重与规范 spec

同一 `(variant, seed)` 可能出现在多个源(如 base/dagger 的 clean 行与 ext_s20/s30 的 induced 行)。规范行优先级:

1. **base 源**(`palletizing_v3_ndov`)优先;
2. 其次 **clean 行**(`stress==1.0` 且 `suction_scale==1.0`);
3. 最后按上面源顺序。

`spec` 字段(仿旧 `_spec_from_report`):
- 驱动字段:`variant / seed / count / stress / suction_scale`,T1/T3 加 `sku`(counts 唯一非零键),T2/T4 加 `mix`(counts 字典)。
- 复现闸字段:`expected_counts / expected_jitter / expected_source_sha256 / raw_audit / source / fixed_eligible`。

本数据集中**每个训练种子都至少有一条 clean 行**(clean_count == union_count),故全部种子均可入固定选择。

## 固定 5 条:等距索引规则

固定场景 = 从**升序 clean-eligible 种子并集**等距抽 5 条:

```python
fixed_indices(n) = [round(i * (n - 1) / 4) for i in range(5)]   # n = clean 并集大小
fixed_seeds    = [eligible[i] for i in fixed_indices(n)]
```

当前结果(可复现):

| T | n | fixed_indices | fixed_seeds |
|---|---|---|---|
| T1 | 51 | [0, 12, 25, 38, 50] | 9, 393, 782, 6459, 9988 |
| T2 | 52 | [0, 12, 25, 38, 51] | 14, 7042, 8666, 9252, 9954 |
| T3 | 59 | [0, 14, 29, 43, 58] | 17, 4837, 29228, 59992, 99078 |
| T4 | 46 | [0, 11, 22, 34, 45] | 8, 366, 965, 8981, 9988 |

固定场景 `expert_check=False`,但客户端跑**复现闸**(live 指纹 == provenance,且 count/stress/suction == spec)。

## 随机 5 条:现场新生成(不在本目录枚举)

随机场景由评测入口 `scripts/eval_submission.py` 现场生成:
- 排除集 = **训练种子并集(本目录)+ 已发布 `data/palletizing_v3*/T*/seed.txt` + `mission/recollect_seeds/T*.txt`**;
- 布局 per-seed `random.Random(seed)` + `_make_spec(variant, seed, rng, induce=False)`(复用 `run_pallet_v3_batch`);
- **专家预检**:`setup_demo` 审计拒坏垛 → `seed_skipped`;`play_once()` 后闸 `check_success() and audit.passed and not failure` → 否则 `expert_failed`;跳过并补足到 5。

## 重新生成

```bash
/mnt/cncv_zhangbei_nas/lianying/miniconda3/envs/RoboTwin_py310/bin/python \
  scripts/make_pallet_v3_eval_seeds.py
```

神圣 env/config 不变时,输出逐位可复现(除 `provenance.json.generated_at`)。