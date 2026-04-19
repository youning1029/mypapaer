# 前置部分初稿

## 中文摘要

随着智能语音交互、远程会议、移动通信和语音识别等应用的快速发展，音频信号在复杂噪声环境中的质量退化问题日益突出。环境噪声会导致语音清晰度下降、语义信息丢失以及后端语音识别系统性能下降，因此研究高效、稳定的音频信号增强方法具有较强的理论意义与工程价值。传统语音增强方法如谱减法和维纳滤波具有实现简单、计算开销较低等优点，但在非平稳噪声环境下往往存在噪声估计不准确、音乐噪声残留以及语音细节恢复不足等问题。近年来，深度学习方法凭借较强的特征建模能力，在语音增强任务中表现出明显优势，尤其是卷积结构、循环结构以及复数域建模方法的引入，为增强语音质量和可懂度提供了新的技术路径。

本文围绕音频信号增强任务展开研究，并在实验层面聚焦单通道语音增强，以公开数据集 VoiceBank+DEMAND 为实验平台，构建统一的复现与对比分析流程。研究中选取传统方法中的谱减法和维纳滤波作为基线方法，选取深度学习方法中的卷积循环神经网络（Convolutional Recurrent Network, CRN）和深度复数卷积循环神经网络（Deep Complex Convolution Recurrent Network, DCCRN）作为主要研究对象。为保证不同方法之间的可比性，本文统一采用 16 kHz 采样率，并在时频分析阶段统一设置短时傅里叶变换参数为 `n_fft=512`、`win_length=512`、`hop_length=256` 和 Hann 窗；在模型训练阶段统一采用均方误差（MSE）作为损失函数。在实验评估部分，本文使用语音感知质量评价（PESQ）、短时客观可懂度评价（STOI）和尺度不变信号失真比（SI-SDR）作为客观评价指标，并结合语谱图对增强前后的频谱细节进行可视化分析。

本文的研究重点不在于提出新的网络结构，而在于建立适合本科毕业论文写作的规范实验流程，对传统方法和深度学习方法在统一条件下的性能进行系统比较，并从增强效果、模型复杂度和适用场景三个维度展开分析。预期研究结果表明，深度学习方法整体上优于传统谱增强方法；其中，CRN 在增强效果与模型复杂度之间具有较好的平衡，适用于资源受限和低时延场景；DCCRN 由于引入复数域建模，能够更充分地利用幅度与相位信息，在语音细节恢复和整体增强效果方面更具潜力，但其参数量和计算开销相对更高。本文的研究可为单通道语音增强算法的教学实践、工程实现和后续研究提供参考。

## 中文关键词

音频信号增强；深度学习；单通道语音增强；DCCRN

## English Abstract

With the rapid development of intelligent speech interaction, remote conferencing, mobile communication, and automatic speech recognition, the degradation of audio signals in noisy environments has become increasingly prominent. Environmental noise can reduce speech quality, impair intelligibility, and further degrade the performance of downstream speech recognition systems. Therefore, it is of both theoretical and practical significance to study effective and robust audio signal enhancement algorithms. Traditional speech enhancement methods, such as spectral subtraction and Wiener filtering, are simple to implement and computationally efficient. However, they often suffer from inaccurate noise estimation, residual musical noise, and insufficient recovery of speech details under non-stationary noise conditions. In recent years, deep learning methods have shown significant advantages in speech enhancement due to their stronger representation capability. In particular, convolutional structures, recurrent structures, and complex-domain modeling provide new technical routes for improving speech quality and intelligibility.

This thesis studies audio signal enhancement and focuses on monaural speech enhancement at the experimental level under a unified reproducible framework. The public VoiceBank+DEMAND dataset is adopted as the experimental benchmark. Spectral subtraction and Wiener filtering are selected as traditional baseline methods, while the Convolutional Recurrent Network (CRN) and the Deep Complex Convolution Recurrent Network (DCCRN) are selected as the main deep learning models for comparison. To ensure fairness, all methods are evaluated under the same experimental setting. The sampling rate is fixed at 16 kHz, and the short-time Fourier transform parameters are uniformly set to `n_fft=512`, `win_length=512`, `hop_length=256`, with a Hann window. The mean squared error (MSE) is used as the training loss for deep models. In the evaluation stage, the enhanced speech is assessed using Perceptual Evaluation of Speech Quality (PESQ), Short-Time Objective Intelligibility (STOI), and Scale-Invariant Signal-to-Distortion Ratio (SI-SDR). Spectrogram visualization is also employed to analyze the enhancement effect in the time-frequency domain.

The purpose of this thesis is not to propose a novel model, but to establish a standardized experimental procedure suitable for an undergraduate thesis and to conduct a systematic comparison between traditional and deep-learning-based approaches under unified conditions. The comparison is carried out from three aspects: enhancement performance, model complexity, and applicable scenarios. The expected results indicate that deep learning methods outperform traditional spectral enhancement methods overall. Among them, CRN provides a better balance between performance and complexity, making it suitable for low-latency and resource-constrained scenarios. DCCRN, by modeling both magnitude and phase information in the complex domain, has greater potential in restoring speech details and improving overall enhancement performance, although it requires higher computational cost and model complexity. The work of this thesis can provide a useful reference for teaching practice, engineering implementation, and follow-up research on monaural speech enhancement algorithms.

## Keywords

audio signal enhancement; deep learning; monaural speech enhancement; DCCRN
