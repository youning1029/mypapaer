# 基于深度学习的音频信号增强算法研究

本仓库用于支撑本科毕业论文《基于深度学习的音频信号增强算法研究》的写作、实验和附录整理。工程目标固定为公开数据集上的复现与对比分析，不包装原创模型创新点；论文题目保留“音频信号增强”，正文实验部分聚焦其代表性子任务“单通道语音增强”，主线只做 `Noisy / 谱减法 / 维纳滤波 / CRN / DCCRN` 五种方法比较。

## 目录结构

```text
.
├── config.py
├── dataset.py
├── train.py
├── infer.py
├── evaluate.py
├── environment.yml
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── crn.py
│   └── dccrn.py
├── utils/
│   ├── __init__.py
│   ├── audio.py
│   ├── metrics.py
│   └── visualize.py
├── scripts/
│   ├── check_dataset_composition.py
│   ├── export_demo_audio_samples.py
│   └── run_chapter4_pipeline.py
├── docs/
│   ├── thesis_control.md
│   ├── thesis_outline.md
│   ├── front_matter_draft.md
│   ├── chapter1_introduction_draft.md
│   ├── chapter2_related_theory.md
│   ├── chapter3_model_design_and_implementation.md
│   ├── references_guide.md
│   ├── figure_manifest.md
│   └── appendix_mapping.md
├── checkpoints/
├── data/
└── outputs/
```

## 论文与实验边界

- 论文题目固定为 `基于深度学习的音频信号增强算法研究`
- 正文实验对象统一收束为 `单通道语音增强`
- 数据集固定为 `VoiceBank+DEMAND`
- 采样率固定为 `16 kHz`
- STFT 参数固定为 `n_fft=512`、`win_length=512`、`hop_length=256`、`Hann` 窗
- 对比方法固定为 `Noisy / 谱减法 / 维纳滤波 / CRN / DCCRN`
- 训练损失固定为 `MSE`
- 评价指标固定为 `PESQ / STOI / SI-SDR`

## 环境准备

优先使用新的 `conda` 环境，不直接复用当前系统的 Python 3.12。

```powershell
conda env create -f environment.yml
conda activate se-paper
pip install -r requirements.txt
```

如果 `torch` 的 GPU 版本安装失败，按 PyTorch 官方说明替换为对应 CUDA 版本的安装命令即可。

## 数据集目录约定

本项目兼容 VoiceBank+DEMAND 的常见目录命名。推荐将数据集整理为以下任一形式：

```text
data/voicebank_demand/
├── clean_trainset_28spk_wav_16k/
├── noisy_trainset_28spk_wav_16k/
├── clean_testset_wav_16k/
└── noisy_testset_wav_16k/
```

或者：

```text
data/voicebank_demand/
├── clean_trainset_28spk_wav/
├── noisy_trainset_28spk_wav/
├── clean_testset_wav/
└── noisy_testset_wav/
```

也可以通过环境变量指定：

```powershell
$env:VOICEBANK_DEMAND_ROOT="E:\datasets\voicebank_demand"
```

## 运行顺序

### 1. 数据集预处理校验

```powershell
python dataset.py --check --dataset-root E:\datasets\voicebank_demand
python scripts\check_dataset_composition.py --dataset-root E:\datasets\voicebank_demand
```

该命令会：

- 随机抽取 5 对 `clean/noisy` 样本
- 检查路径、采样率、长度和振幅
- 打印样本信息
- 保存 5 组波形对比图到 `outputs/dataset_check/`
- 统计训练集和测试集的 clean/noisy 文件组数、配对关系、原始采样率和帧长一致性
- 生成 `outputs/dataset_check/dataset_composition_report.md`

### 2. 训练深度模型

训练 CRN：

```powershell
python train.py --model crn --dataset-root E:\datasets\voicebank_demand
```

训练 DCCRN：

```powershell
python train.py --model dccrn --dataset-root E:\datasets\voicebank_demand
```

### 3. 批量增强

```powershell
python infer.py --method spectral_subtraction --dataset-root E:\datasets\voicebank_demand --split test
python infer.py --method wiener --dataset-root E:\datasets\voicebank_demand --split test
python infer.py --method crn --dataset-root E:\datasets\voicebank_demand --split test --checkpoint checkpoints\crn_best.pt
python infer.py --method dccrn --dataset-root E:\datasets\voicebank_demand --split test --checkpoint checkpoints\dccrn_best.pt
```

### 4. 生成指标表和论文图表

```powershell
python evaluate.py `
  --dataset-root E:\datasets\voicebank_demand `
  --crn-checkpoint checkpoints\crn_best.pt `
  --dccrn-checkpoint checkpoints\dccrn_best.pt
```

生成内容包括：

- `outputs/evaluation/tab_3_1_model_complexity.csv`
- `outputs/evaluation/tab_3_1_model_complexity.md`
- `outputs/evaluation/tab_4_1_metrics.csv`
- `outputs/evaluation/tab_4_1_metrics.md`
- `outputs/evaluation/fig_4_1_low_snr_spectrogram.png`
- `outputs/evaluation/fig_4_2_mid_high_snr_spectrogram.png`
- `outputs/evaluation/fig_4_3_crn_dccrn_difference.png`

### 5. 导出答辩音频样例

```powershell
python scripts\export_demo_audio_samples.py `
  --dataset-root E:\datasets\voicebank_demand `
  --crn-checkpoint checkpoints\crn_best.pt `
  --dccrn-checkpoint checkpoints\dccrn_best.pt
```

生成内容包括：

- `outputs/demo_audio/demo_audio_manifest.csv`
- `outputs/demo_audio/demo_audio_manifest.md`
- 3 组 `clean / noisy / 谱减法 / 维纳滤波 / CRN / DCCRN` 音频样例

## 论文文档入口

- 写作总控：[docs/thesis_control.md](docs/thesis_control.md)
- 正文结构骨架：[docs/thesis_outline.md](docs/thesis_outline.md)
- 前置部分初稿：[docs/front_matter_draft.md](docs/front_matter_draft.md)
- 第1章绪论初稿：[docs/chapter1_introduction_draft.md](docs/chapter1_introduction_draft.md)
- 第2章相关理论初稿：[docs/chapter2_related_theory.md](docs/chapter2_related_theory.md)
- 第3章模型设计初稿：[docs/chapter3_model_design_and_implementation.md](docs/chapter3_model_design_and_implementation.md)
- 参考文献建议：[docs/references_guide.md](docs/references_guide.md)
- 图表命名清单：[docs/figure_manifest.md](docs/figure_manifest.md)
- 附录映射表：[docs/appendix_mapping.md](docs/appendix_mapping.md)
- 附录B占位说明：[docs/appendix_b_placeholders.md](docs/appendix_b_placeholders.md)
- 模板版 Word 生成脚本：[scripts/generate_thesis_docx.py](scripts/generate_thesis_docx.py)

如需按学校模板规则重新生成 Word：

```powershell
python scripts\generate_thesis_docx.py
```

## 当前状态说明

仓库当前已提供：

- 可运行的代码工程骨架
- 与论文章节对应的模块命名
- 数据校验、训练、推理、评估和可视化脚本
- 论文目录、图表、附录和参考文献建议文档
- VoiceBank+DEMAND 本地数据集、CRN/DCCRN 权重、最终指标表和论文图像
- 数据集组成核对记录和答辩音频样例

当前实验资产位置：

- 数据集核对：`outputs/dataset_check/dataset_composition_report.md`
- 指标与图像：`outputs/evaluation/`
- 音频样例：`outputs/demo_audio/`
- 模型权重：`checkpoints/crn_best.pt`、`checkpoints/dccrn_best.pt`

本地数据集原始音频为 48 kHz，工程通过 `utils/audio.py` 中的 `load_audio()` 在读取阶段统一重采样为 16 kHz，与论文实验设置保持一致。

## Worktree 排错

如果工具或脚本初始化工作树失败，先检查是不是错误地复用了当前已经检出的分支。

错误示例：

```powershell
git worktree add E:\somewhere main
```

当前仓库已经在 `E:\mypaper` 检出了 `main`，所以这条命令会失败：

```text
fatal: 'main' is already used by worktree at 'E:/mypaper'
```

正确做法是为新工作树创建一个新分支，例如：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\init_worktree.ps1 -Path E:\mypaper_wt
```

该脚本会自动创建唯一的 `codex/...` 分支，避免复用当前工作树已占用的分支。

如果 Codex 或其他工具已经创建出了 `detached HEAD` 的派生工作树，可以执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\attach_codex_worktrees.ps1
```

该脚本会批量把所有游离的 worktree 挂到本地 `codex/...` 分支上。

仓库还提供了 `.githooks/post-checkout` 自动挂接钩子。启用方式：

```powershell
git config core.hooksPath .githooks
```

启用后，后续新建的 detached worktree 会在 checkout 后自动绑定到对应的本地 `codex/...` 分支。
