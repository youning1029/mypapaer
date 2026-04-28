# 附录B 实验结果与图表文件说明

附录B用于说明本文实验结果、数据集核对记录、复杂度统计和图像文件的对应关系，便于核对正文中的量化描述和复现实验流程。

数据集组成核对结果保存在 `outputs/dataset_check/dataset_composition_report.md`。核对结果显示，训练集包含 clean/noisy 成对样本 11572 对，测试集包含 clean/noisy 成对样本 824 对，两个划分的文件名均能够一一配对，成对样本帧长一致。本地数据集原始音频为 48 kHz，工程通过 `utils/audio.py` 中的 `load_audio()` 在读取阶段统一重采样为 16 kHz。

`表4-1` 的结果文件为 `outputs/evaluation/tab_4_1_metrics.csv` 和 `outputs/evaluation/tab_4_1_metrics.md`，其中 Noisy、谱减法、维纳滤波、CRN 和 DCCRN 的 PESQ、STOI、SI-SDR 均由 `evaluate.py` 批量计算得到。逐文件指标保存在 `outputs/evaluation/tab_4_1_metrics_per_file.csv`，可用于核对均值来源。

`表3-1` 的复杂度统计文件为 `outputs/evaluation/tab_3_1_model_complexity.csv` 和 `outputs/evaluation/tab_3_1_model_complexity.md`，其中 CRN 的参数量约为 3.48M、近似 MACs 为 3.32G，DCCRN 的参数量约为 6.96M、近似 MACs 为 13.29G。

图像文件统一引用以下输出：`outputs/evaluation/fig_4_1_low_snr_spectrogram.png`、`outputs/evaluation/fig_4_2_mid_high_snr_spectrogram.png` 和 `outputs/evaluation/fig_4_3_crn_dccrn_difference.png`。

答辩音频样例保存在 `outputs/demo_audio/`，每组样例均包含 clean、noisy、谱减法、维纳滤波、CRN 和 DCCRN 六类音频，可用于人工试听和答辩展示。

终稿核对时，建议按以下顺序执行：先核对表3-1 与表4-1 是否为最新导出结果，再核对图4-1 至图4-3 是否与正文说明一致，随后检查摘要、结论和第4章分析中的数值表述是否全部与表格保持一致，最后检查参考文献格式、目录页码和附录编号是否符合学校模板要求。
