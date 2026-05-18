# 附录B 实验结果与图表文件说明

附录B用于说明本文实验结果、数据集核对记录、分场景统计、训练收敛曲线和图像文件的对应关系，便于核对正文中的量化描述和复现实验流程。

数据集组成核对结果保存在 outputs/dataset_check/dataset_composition_report.md。核对结果显示，训练集和测试集中的 clean/noisy 文件能够按文件名一一配对，成对样本帧长一致。本地数据集原始音频在读取阶段由 utils/audio.py 中的 load_audio() 统一重采样为 16 kHz。

标准测试集总体评价结果保存在 outputs/evaluation/tab_4_1_metrics.csv 和 outputs/evaluation/tab_4_1_metrics.md，对应正文表4-1“五种方法在 VoiceBank+DEMAND 测试集上的评价指标对比”。表中包含 Noisy、谱减法、维纳滤波、CRN-light 和 DCCRN 的 PESQ、STOI、SI-SDR、Q 等指标。逐文件指标保存在 outputs/evaluation/tab_4_1_metrics_per_file.csv，可用于核对均值来源。

分场景扩展测试集由 scripts/build_scene_eval_set.py 生成，默认输出目录为 outputs/scene_eval_dataset。该目录下包含 clean_testset_wav、noisy_testset_wav 和 scene_metadata.csv。scene_metadata.csv 记录每个样本所属场景，包括低 SNR、非平稳噪声、混响噪声和长句。分场景评价结果保存在 outputs/evaluation/tab_4_2_scene_metrics.csv 和 outputs/evaluation/tab_4_2_scene_metrics.md，对应正文表4-2“不同场景下五种方法的评价指标对比”。

DCCRN 相对 CRN-light 的提升幅度保存在 outputs/evaluation/tab_4_3_dccrn_crn_improvement.csv 和 outputs/evaluation/tab_4_3_dccrn_crn_improvement.md，对应正文表4-3“DCCRN 相对 CRN 的指标提升幅度”。该表同时列出总体测试集和各分场景下的 ΔPESQ、ΔSTOI、ΔSI-SDR 和 ΔQ。

DCCRN 两阶段训练日志保存在 outputs/training_logs/ 或用户指定的训练日志目录中，核心字段包括 epoch、phase、train_total_loss、valid_total_loss、quality_pesq、quality_stoi、quality_si_sdr、quality_score 和 saved_checkpoint。scripts/plot_chapter4_reliability.py 根据训练日志生成图4-4“DCCRN 两阶段训练损失变化曲线”和图4-5“DCCRN 两阶段验证综合得分变化曲线”。

语谱图和差异谱图统一引用以下文件：outputs/evaluation/fig_4_1_low_snr_spectrogram.png、outputs/evaluation/fig_4_2_mid_high_snr_spectrogram.png 和 outputs/evaluation/fig_4_3_crn_dccrn_difference.png。若生成额外的 Q 柱状图或提升幅度图，可对应引用 outputs/evaluation/fig_4_6_overall_q_score.png 和 outputs/evaluation/fig_4_7_dccrn_crn_delta_q.png。

答辩音频样例保存在 outputs/demo_audio/，每组样例建议包含 clean、noisy、谱减法、维纳滤波、CRN-light 和 DCCRN 六类音频，可用于人工试听和答辩展示。

终稿核对时，建议按以下顺序执行：先确认表4-1、表4-2 和表4-3 均来自最新 CSV，再核对图4-1 至图4-5 是否与正文编号一致；随后检查摘要、第四章和结论中的数值是否与表格完全一致；最后检查参考文献数量、年份范围、目录页码、图表题名和附录顺序是否符合学校模板要求。
