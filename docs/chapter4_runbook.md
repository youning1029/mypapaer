# 第4章实验一键生成说明

本说明用于把第4章从“占位结构”推进到“真实结果回填”。

## 1. 安装环境

推荐使用 Python 3.10 或 3.12 的独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt python-docx
```

如果使用 Conda：

```powershell
conda env create -f environment.yml
conda activate se-paper
```

## 2. 下载数据集

下载官方 VoiceBank+DEMAND 的 28 说话人训练集与测试集：

```powershell
python scripts/download_voicebank_demand.py
```

数据来源为 University of Edinburgh DataShare，DOI: https://doi.org/10.7488/ds/2117。脚本会下载并校验 MD5，然后解压到 `data/voicebank_demand/`。28 说话人训练集加测试集压缩包约 5.25 GB，解压后需要更多磁盘空间。

只检查下载链路或只跑传统方法指标时，可先下载测试集：

```powershell
python scripts/download_voicebank_demand.py --test-only
```

## 3. 训练、评估与回填 Word

完整运行：

```powershell
python scripts/run_chapter4_pipeline.py --epochs 30
```

显存不足时可先降低训练批大小，或在 `train.py` 命令中手动加入 `--batch-size`。快速检查代码链路时：

```powershell
python scripts/run_chapter4_pipeline.py --epochs 1 --max-files 5
```

最终会生成：

- `checkpoints/crn_best.pt`
- `checkpoints/dccrn_best.pt`
- `outputs/evaluation/tab_3_1_model_complexity.csv`
- `outputs/evaluation/tab_4_1_metrics.csv`
- `outputs/evaluation/tab_4_1_metrics_per_file.csv`
- `outputs/evaluation/fig_4_1_low_snr_spectrogram.png`
- `outputs/evaluation/fig_4_2_mid_high_snr_spectrogram.png`
- `outputs/evaluation/fig_4_3_crn_dccrn_difference.png`
- `C:/Users/you/Desktop/肖琬睿-初稿(1)-第四章结果回填.docx`

## 4. 论文核对

回填后检查正文中是否仍存在 `{PESQ_...}`、`N/A`、`待回填`。如果还有占位符，说明评估文件缺少某个方法的结果，通常是 CRN 或 DCCRN 权重没有提供或训练失败。
