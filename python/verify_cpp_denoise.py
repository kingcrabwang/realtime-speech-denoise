import wave
import numpy as np
import matplotlib.pyplot as plt


def load_wav(filepath):
    """读取单声道 16-bit WAV 并归一化到 [-1.0, 1.0)"""
    with wave.open(filepath, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


if __name__ == "__main__":
    sig_in = load_wav("data/test_noisy.wav")
    sig_py = load_wav("data/test_denoised_v2.wav")
    sig_cpp = load_wav("data/cpp_denoised.wav")

    # 1. 对齐稳态段：跳过前 0.1s (1600 点) 热身期，且补偿 C++ 的 160 点 (10ms) 滑窗延迟
    py_seg = sig_py[1600:-160]
    cpp_seg = sig_cpp[1760:]
    n = min(len(py_seg), len(cpp_seg))
    py_seg = py_seg[:n]
    cpp_seg = cpp_seg[:n]

    corr = np.corrcoef(py_seg, cpp_seg)[0, 1]
    max_diff = np.max(np.abs(py_seg - cpp_seg))
    print(f"Python vs C++ 稳态波形相关系数: {corr:.6f}")
    print(f"Python vs C++ 稳态最大幅值差:   {max_diff:.6f}")

    # 2. 纯噪声段 (0.1s ~ 1.0s) 底噪压制深度 (dB)
    p_in = np.mean(sig_in[1600:16000] ** 2)
    p_py = np.mean(sig_py[1600:16000] ** 2)
    p_cpp = np.mean(sig_cpp[1760:16160] ** 2)
    print(f"Python 纯噪声段压制: {10.0 * np.log10(p_in / (p_py + 1e-12)):.2f} dB")
    print(f"C++    纯噪声段压制: {10.0 * np.log10(p_in / (p_cpp + 1e-12)):.2f} dB")

    # 3. 三联语谱图对比
    plt.figure(figsize=(10, 9))

    plt.subplot(3, 1, 1)
    plt.specgram(sig_in, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
    plt.title("1. Before Denoise (Noisy Input)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="dB")

    plt.subplot(3, 1, 2)
    plt.specgram(sig_py, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
    plt.title("2. Python Prototype (denoise_v2.py)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="dB")

    plt.subplot(3, 1, 3)
    plt.specgram(sig_cpp, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
    plt.title("3. C++ Streaming Engine (Zero-malloc)")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="dB")

    plt.tight_layout()
    plt.savefig("data/spec_py_vs_cpp.png", dpi=150)
    plt.close()
    print("对比图已保存到 data/spec_py_vs_cpp.png")
