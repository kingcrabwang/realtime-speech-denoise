import numpy as np
import wave
from pesq import pesq
from pystoi import stoi

def load_wav(filepath):
    with wave.open(filepath,'rb') as wf:
        raw = wf.readframes(wf.getnframes())#读出字节流
        sig = np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768.0#把收到的一堆字节，按每 2 个字节拼回一个 int16_t，再转成浮点数
    return sig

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

def apply_hpf(sig, r=0.97):#高通滤波器
    out = np.zeros_like(sig)
    prev_x = 0.0
    prev_y = 0.0
    coef = (1.0 + r) * 0.5
    for n in range(len(sig)):
        x = sig[n]
        y = coef * (x - prev_x) + r * prev_y
        out[n] = y
        prev_x = x
        prev_y = y
    return out

def apply_agc(sig):#把有声段的均方根音量（RMS）稳步拉向 target_rms = 0.15
    agc_gain = 1.0
    out = np.zeros_like(sig)

    for start in range(0,len(sig)-160+1,160):
        frame = sig[start:start+160]
        rms = np.sqrt(np.mean(frame ** 2) + 1e-10)
        if rms > 0.02:
            desired_gain = 0.15 / rms
            desired_gain = np.clip(desired_gain, 0.25, 4.0)#限制最多放大 4 倍、最多压到 0.25 倍
        else:
            desired_gain = 1.0#防止静音或者纯底噪是音量突然放大
        agc_gain = 0.9 * agc_gain + 0.1 * desired_gain
        out[start:start+160] = np.clip(frame * agc_gain, -0.99, 0.99)
    return out

def calc_metrics(clean, est, fs=16000):
    """计算三项客观语音指标: (PESQ_wb, STOI, SI-SDR_dB)"""
    # 1. 截断到相同长度，并跳过首尾 160 点 STFT 边界区
    n = min(len(clean), len(est))
    c = clean[160 : n - 160].astype(np.float64)
    e = est[160 : n - 160].astype(np.float64)

    # 2. PESQ (16kHz 宽带模式 'wb')
    pesq_val = pesq(fs, c, e, "wb")

    # 3. STOI (可懂度)
    stoi_val = stoi(c, e, fs, extended=False)

    # 4. SI-SDR (尺度不变信噪比)
    eps = 1e-10
    alpha = np.dot(e, c) / (np.dot(c, c) + eps)
    s_target = alpha * c
    e_noise = e - s_target
    sisdr_val = 10.0 * np.log10(np.sum(s_target ** 2) / (np.sum(e_noise ** 2) + eps))

    return pesq_val, stoi_val, sisdr_val

