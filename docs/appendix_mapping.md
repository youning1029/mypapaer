# 附录A 正文代码片段与附录模块映射表

| 正文片段名 | 附录所在模块 | 功能说明 |
| --- | --- | --- |
| `compute_stft()` | `utils/audio.py` | 完成波形到时频特征的转换，统一 STFT 参数 |
| `SpeechDataset.__getitem__()` | `dataset.py` | 完成纯净语音与带噪语音样本配对、裁剪和张量构造 |
| `validate_dataset_samples()` | `dataset.py` | 完成数据集预处理校验、随机抽样检查和波形图保存 |
| `CRNEnhancer.forward()` | `models/crn.py` | 完成 CRN 的前向传播与增强幅度谱输出 |
| `DCCRNEnhancer.forward()` | `models/dccrn.py` | 完成 DCCRN 的复数谱前向传播与增强输出 |
| `train_one_epoch()` | `train.py` | 完成单轮训练、反向传播和参数更新 |
| `enhance_waveform()` | `infer.py` | 统一调度谱减法、维纳滤波、CRN、DCCRN 四类增强流程 |
| `evaluate_metrics()` | `utils/metrics.py` | 计算 PESQ、STOI、SI-SDR 等客观指标 |
| `plot_spectrogram()` | `utils/visualize.py` | 绘制单幅语谱图 |
| `plot_four_panel_spectrogram()` | `utils/visualize.py` | 绘制四联语谱图，用于图4-1和图4-2 |
| `plot_difference_spectrogram()` | `utils/visualize.py` | 绘制 DCCRN 与 CRN 的差异谱图，用于图4-3 |
| `export_model_complexity()` | `evaluate.py` | 生成表3-1复杂度对比表 |
| `export_metric_table()` | `evaluate.py` | 生成表4-1指标对比表 |

## 附录A撰写提示

- 每个模块不要只写文件名，必须写到函数级职责。
- 正文出现过的代码片段，在附录A中必须能对应到具体函数。
- 如果后续实现时函数名调整，附录A里要显式写明“正文对应函数”。
