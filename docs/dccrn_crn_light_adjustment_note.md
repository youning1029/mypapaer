# DCCRN 与 CRN-light 后续实验调整说明

本说明用于记录当前实验收口策略，避免后续重新混用不同版本的 DCCRN 和 CRN 结果。

## 1. 当前判断

历史完整 DCCRN 推理结果保存在 `outputs/dccrn`，共 824 条测试样本。与 `CRN-light 8/64` 在同一批 824 条样本上比较时，结果如下：

| 方法 | PESQ | STOI | SI-SDR | Q |
|---|---:|---:|---:|---:|
| CRN-light 8/64 | 2.4929 | 0.9358 | 18.7276 | 5.3008 |
| 历史 DCCRN | 2.4989 | 0.9359 | 18.6235 | 5.3020 |

该结果说明 DCCRN 并非性能不足。DCCRN 已在 PESQ、STOI 和 Q 上略高于 `CRN-light 8/64`，只在 SI-SDR 上低约 0.104 dB。因此，后续实验不应继续沿当前不稳定的 CRM-DCCRN 版本盲目调参，而应优先使用 `outputs/dccrn` 作为当前最可靠的 DCCRN 完整结果。

## 2. 下一步策略

第一步先训练 `CRN-light 8/32`，判断是否能满足：

`DCCRN > CRN-light 8/32 > 维纳滤波 / 谱减法 / Noisy`

如果 `8/32` 明显弱于传统方法，则再训练 `8/48`。如果 `8/32` 稳定强于传统方法且弱于 DCCRN，则该配置可作为论文最终 CRN-light 基线。

## 3. 固定评估方式

所有最终比较必须使用共同样本评估，命令中保留：

`--reference-method dccrn --require-all-methods`

这样可以保证五种方法在同一批样本上统计，避免 824 条与 400 条混合比较。

## 4. 推荐执行命令

训练、推理并评估 `CRN-light 8/32`：

```powershell
cd /d E:\mypaper
.\.venv\Scripts\python.exe scripts\run_crn_light_candidate.py --base-channels 8 --hidden-size 32
```

若只想检查命令，不实际训练：

```powershell
.\.venv\Scripts\python.exe scripts\run_crn_light_candidate.py --base-channels 8 --hidden-size 32 --dry-run
```

若已经训练和推理完成，只重新评估：

```powershell
.\.venv\Scripts\python.exe scripts\run_crn_light_candidate.py --base-channels 8 --hidden-size 32 --skip-train --skip-infer
```

输出目录为：

`outputs/evaluation_crn_light_8_32_vs_dccrn`

其中 `tab_4_1_metrics.csv` 是总体表，`tab_4_2_scene_metrics.csv` 是分场景表，`tab_4_3_dccrn_crn_improvement.csv` 是 DCCRN 相对 CRN-light 的提升幅度表。
