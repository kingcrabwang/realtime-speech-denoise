import numpy as np
import wave
from gen_test_wav import save_wav
import matplotlib.pyplot as plt

with wave.open("data/test_noisy.wav",'rb') as wf:
    raw = wf.readframes(wf.getnframes())#读出字节流
    sig = np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768.0#把收到的一堆字节，按每 2 个字节拼回一个 int16_t，再转成浮点数

with wave.open("data/test_clean.wav",'rb') as wf:
    raw_clean = wf.readframes(wf.getnframes())#读出字节流
    sig_clean = np.frombuffer(raw_clean,dtype=np.int16).astype(np.float32)/32768.0#把收到的一堆字节，按每 2 个字节拼回一个 int16_t，再转成浮点数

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

def calc_snr(signal, clean):
    s = signal[160:-160]
    c = clean[160:-160]
    p_clean = np.sum(c ** 2)
    p_noise = np.sum((s - c) ** 2)
    return 10.0 * np.log10(p_clean / (p_noise + 1e-10))

fs=16000
noise_psd = np.zeros(257, dtype=np.float32)
w = 0.5-0.5*np.cos(2*np.pi*np.arange(320)/320)#周期hann窗
win = np.sqrt(w)
out = np.zeros_like(sig)
sig_hpf = apply_hpf(sig)
clean_hpf = apply_hpf(sig_clean)
for i in range(5):#前5帧初始化noise_psd
    start = i*160
    frame = sig_hpf[start:start+320]
    spec = np.fft.rfft(frame * win,n=512)
    px = np.abs(spec) ** 2
    noise_psd += px
noise_psd = noise_psd/5

vad=0
alpha = 1.05
prev_gain = np.ones(257)
gain_min = 0.10#Noise Floor Shaping 牺牲极限底噪深度
for start in range(0,len(sig_hpf)-320+1,160):#逐帧降噪
    frame = sig_hpf[start:start+320]
    frame_win = frame*win
    spec = np.fft.rfft(frame_win,n=512)
    px = np.abs(spec)**2
    if start == 0:
        prev_px = px
    snr_ratio = np.mean(px) / (np.mean(noise_psd) + 1e-10)
    if snr_ratio < 2.0:
        vad=0
        noise_psd = 0.95 * noise_psd + 0.05 * px
    else:
        vad=1
    px_smooth = 0.5 * prev_px + 0.5 * px#对功率谱平滑
    gain_raw = np.maximum((px_smooth-alpha*noise_psd)/(px_smooth+10**-10),gain_min)#维纳滤波计算初始增益
    prev_px = px
    gain = 0.7 * prev_gain + 0.3 * gain_raw
    prev_gain = gain#逐帧平滑增益
    spec_denoise = spec*gain
    frame1 = np.fft.irfft(spec_denoise,n=512)
    out[start:start+320] += frame1[:320]*win
out_agc = apply_agc(out)

print("处理前 SNR (dB):", calc_snr(sig, sig_clean))
print("完整处理后 SNR (dB):", calc_snr(out_agc, clean_hpf))
print("仅降噪 SNR (dB):", calc_snr(out, clean_hpf))
save_wav("data/test_denoised_v2.wav",out_agc,fs)
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
plt.specgram(sig, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
plt.title("Before Denoise (Noisy)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB")

plt.subplot(2, 1, 2)
plt.specgram(out_agc, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
plt.title("After Wiener Denoise (MVP)_V2")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB")

plt.tight_layout()
plt.savefig("data/spec_compare_v2.png", dpi=150)
plt.close()