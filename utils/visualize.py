import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_waveform_pair(clean_waveform, noisy_waveform, sample_rate=16000, output_path=None, title=None):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    clean_waveform = np.asarray(clean_waveform)
    noisy_waveform = np.asarray(noisy_waveform)
    clean_time = np.arange(len(clean_waveform)) / sample_rate
    noisy_time = np.arange(len(noisy_waveform)) / sample_rate

    axes[0].plot(clean_time, clean_waveform, linewidth=0.8)
    axes[0].set_ylabel("Clean")
    axes[1].plot(noisy_time, noisy_waveform, linewidth=0.8)
    axes[1].set_ylabel("Noisy")
    axes[1].set_xlabel("Time/s")

    if title:
        fig.suptitle(title)
    plt.tight_layout()

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


# -----------------------------
# 绘制 spectrogram 对比图
# 输入:
#   noisy_waveform: np.array [T]
#   enhanced_waveform: np.array [T]
#   clean_waveform: np.array [T]
#   sample_rate: 默认 16k
# -----------------------------
def plot_spectrogram(noisy_waveform, enhanced_waveform, clean_waveform, sample_rate=16000):
    """
    绘制三行 spectrogram:
    1. 原始 noisy
    2. 增强后 enhanced
    3. 干净 clean
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    waveforms = [noisy_waveform, enhanced_waveform, clean_waveform]
    titles = ['Noisy', 'Enhanced', 'Clean']

    for i, ax in enumerate(axes):
        # 计算 spectrogram
        spec = np.abs(np.fft.rfft(waveforms[i]))
        # 频率轴
        freqs = np.fft.rfftfreq(len(waveforms[i]), 1 / sample_rate)
        # 时间轴
        times = np.arange(len(spec)) / sample_rate
        # 绘制
        im = ax.imshow(20 * np.log10(spec + 1e-8), origin='lower', aspect='auto', cmap='viridis')
        ax.set_title(titles[i])
        ax.set_ylabel('Frequency Bin')
        ax.set_xlabel('Time Frame')
        fig.colorbar(im, ax=ax, format="%+2.0f dB")

    plt.tight_layout()
    plt.show()
