import wave
import numpy as np

def save_wav(filepath, audio_float, sample_rate=16000):
    """辅助函数：把 [-1.0, 1.0) 的 float32 数组保存为 16-bit 单声道 WAV"""
    # 1. 限幅并缩放到 int16 范围 [-32767, 32767]
    clipped = np.clip(audio_float, -1.0, 1.0)
    pcm_int16 = (clipped * 32767.0).astype(np.int16)#int16有65536个状态，声波有正有负

    # 2. 用标准库 wave 写入文件头和音频数据
    with wave.open(filepath, 'wb') as wf:
        wf.setnchannels(1)           # 单声道
        wf.setsampwidth(2)           # 采样位深：2 字节 = 16 bit
        wf.setframerate(sample_rate) # 采样率：16000 Hz
        wf.writeframes(pcm_int16.tobytes())
if __name__ == "__main__":
    # === 主流程：生成 3 秒测试音频 ===
    fs = 16000
    duration = 3.0
    n_samples = int(fs * duration) # 48000 个采样点
    t = np.arange(n_samples) / fs  # 时间轴：0 到 3 秒

    # 构造“模拟人声”：前 1 秒静音(0)，第 1~3 秒发 440Hz + 880Hz 复合音
    clean = np.zeros(n_samples, dtype=np.float32)
    voice_mask = t >= 1.0
    clean[voice_mask] = 0.25 * np.sin(2 * np.pi * 440 * t[voice_mask]) + 0.10 * np.sin(2 * np.pi * 880 * t[voice_mask])

    # 叠加白噪声（固定随机种子）
    np.random.seed(42)
    noise = np.random.normal(0.0, 0.03, n_samples).astype(np.float32)
    noisy = clean + noise

    save_wav("data/test_clean.wav", clean, fs)
    save_wav("data/test_noisy.wav", noisy, fs)
    print("生成完成！总采样点数:", n_samples)