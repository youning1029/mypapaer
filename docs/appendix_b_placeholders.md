# 附录B 结果回填与占位说明

## 指标表占位

最终实验完成后，将以下结果统一回填到 `表4-1`：

| 方法 | PESQ | STOI | SI-SDR |
| --- | --- | --- | --- |
| Noisy | `{PESQ_NOISY}` | `{STOI_NOISY}` | `{SI_SDR_NOISY}` |
| 谱减法 | `{PESQ_SS}` | `{STOI_SS}` | `{SI_SDR_SS}` |
| 维纳滤波 | `{PESQ_WIENER}` | `{STOI_WIENER}` | `{SI_SDR_WIENER}` |
| CRN | `{PESQ_CRN}` | `{STOI_CRN}` | `{SI_SDR_CRN}` |
| DCCRN | `{PESQ_DCCRN}` | `{STOI_DCCRN}` | `{SI_SDR_DCCRN}` |

## 复杂度表占位

`表3-1` 最终回填以下字段：

- `{CRN_PARAMS}`
- `{CRN_MACS}`
- `{DCCRN_PARAMS}`
- `{DCCRN_MACS}`

## 图表占位

最终实验完成后，正文按以下文件直接插图：

- `outputs/evaluation/fig_4_1_low_snr_spectrogram.png`
- `outputs/evaluation/fig_4_2_mid_high_snr_spectrogram.png`
- `outputs/evaluation/fig_4_3_crn_dccrn_difference.png`

## 摘要与结论回填规则

- 摘要中的量化结果只引用 `表4-1` 的最终均值，不单独手算。
- 结论中的效果比较与复杂度比较，只引用 `表3-1` 和 `表4-1`。
- 如果某项指标因环境缺依赖暂未生成，不要编造，先标注 `N/A`，补装依赖后再统一回填。

## 建议保留的结果占位变量

- `{BEST_METHOD}`
- `{BEST_PESQ}`
- `{BEST_STOI}`
- `{BEST_SI_SDR}`
- `{CRN_ADVANTAGE_SUMMARY}`
- `{DCCRN_ADVANTAGE_SUMMARY}`
- `{COMPLEXITY_TRADEOFF_SUMMARY}`
