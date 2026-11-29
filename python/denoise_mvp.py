import numpy as np
import wave
from gen_test_wav import save_wav
import matplotlib.pyplot as plt


fs=16000
with wave.open("data/test_noisy.wav",'rb') as wf:
    raw = wf.readframes(wf.getnframes())#读出字节流
    sig = np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768.0#把收到的一堆字节，按每 2 个字节拼回一个 int16_t，再转成浮点数

with wave.open("data/test_clean.wav",'rb') as wf:
    raw_clean = wf.readframes(wf.getnframes())#读出字节流
    sig_clean = np.frombuffer(raw_clean,dtype=np.int16).astype(np.float32)/32768.0#把收到的一堆字节，按每 2 个字节拼回一个 int16_t，再转成浮点数

noise_psd = np.zeros(257, dtype=np.float32)
w = 0.5-0.5*np.cos(2*np.pi*np.arange(320)/320)#周期hann窗
win = np.sqrt(w)
out = np.zeros_like(sig)

for i in range(20):#前20帧
    start = i*160
    frame = sig[start:start+320]
    spec = np.fft.rfft(frame*win,n=512)
    px = np.abs(spec)**2
    noise_psd += px
noise_psd = noise_psd/20
for start in range(0,len(sig)-320+1,160):#逐帧直通
    frame = sig[start:start+320]
    frame_win = frame*win
    spec = np.fft.rfft(frame_win,n=512)
    px = np.abs(spec)**2
    gain = np.maximum((px-1.5*noise_psd)/(px+10**-10),0.08)
    spec_denoise = spec*gain
    frame1 = np.fft.irfft(spec_denoise,n=512)
    out[start:start+320] += frame1[:320]*win

def calc_snr(signal, clean):
    s = signal[160:-160]
    c = clean[160:-160]
    p_clean = np.sum(c ** 2)
    p_noise = np.sum((s - c) ** 2)
    return 10.0 * np.log10(p_clean / (p_noise + 1e-10))

print("处理前 SNR (dB):", calc_snr(sig, sig_clean))
print("处理后 SNR (dB):", calc_snr(out, sig_clean))
save_wav("data/test_denoised.wav",out,fs)
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
plt.specgram(sig, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
plt.title("Before Denoise (Noisy)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB")

plt.subplot(2, 1, 2)
plt.specgram(out, NFFT=512, Fs=16000, noverlap=352, vmin=-100, vmax=-20, cmap="magma")
plt.title("After Wiener Denoise (MVP)")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.colorbar(label="dB")

plt.tight_layout()
plt.savefig("data/spec_compare.png", dpi=150)
plt.close()