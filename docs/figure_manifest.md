# 图表命名与插图清单

## 固定图表标题

1. `表3-1 CRN与DCCRN的参数量、计算复杂度与适用场景比较`
2. `表4-1 五种方法在VoiceBank+DEMAND测试集上的评价指标对比`
3. `图4-1 低SNR样本的语谱图对比`
4. `图4-2 中高SNR样本的语谱图对比`
5. `图4-3 CRN与DCCRN增强结果的差异谱图`

## 固定文件名

| 正文编号 | 文件名 | 生成脚本 | 默认输出位置 |
| --- | --- | --- | --- |
| 表3-1 | `tab_3_1_model_complexity.csv` / `tab_3_1_model_complexity.md` | `evaluate.py` | `outputs/evaluation/` |
| 表4-1 | `tab_4_1_metrics.csv` / `tab_4_1_metrics.md` | `evaluate.py` | `outputs/evaluation/` |
| 图4-1 | `fig_4_1_low_snr_spectrogram.png` | `evaluate.py` | `outputs/evaluation/` |
| 图4-2 | `fig_4_2_mid_high_snr_spectrogram.png` | `evaluate.py` | `outputs/evaluation/` |
| 图4-3 | `fig_4_3_crn_dccrn_difference.png` | `evaluate.py` | `outputs/evaluation/` |

## 插图说明建议

### 表3-1

- 列名建议：模型、参数量、近似MACs/2s片段、适用场景
- 用于第3章最后一节

### 表4-1

- 行固定为：Noisy、谱减法、维纳滤波、CRN、DCCRN
- 列固定为：PESQ、STOI、SI-SDR

### 图4-1

- 选测试集里噪声最重的一条代表样本
- 四联图固定为：Clean、Noisy、CRN、DCCRN

### 图4-2

- 选中高 SNR 代表样本
- 四联图固定为：Clean、Noisy、CRN、DCCRN

### 图4-3

- 用同一条低 SNR 样本
- 对比 `DCCRN - CRN` 的语谱细节差异

## 后续维护规则

- 所有图表编号从一开始就固定，不在后期重排。
- 论文正文引用图表时，直接使用本清单中的固定标题。
- 若后续新增对比图，只能追加新编号，不能改动现有文件名。
