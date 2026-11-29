import wave
import numpy as np
import matplotlib.pyplot as plt

with wave.open("data/test_noisy.wav","rb") as wf:
    raw = wf.readframes(wf.getnframes())#读出字节流
    sig = np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768.0#把收到的一堆字节，按每 2 个字节拼回一个 int16_t，再转成浮点数

w=0.5-0.5*np.cos(2*np.pi*np.arange(320)/320)#周期hann窗
win=np.sqrt(w)
out=np.zeros_like(sig)

for start in range(0,len(sig)-320+1,160):#逐帧直通
    frame=sig[start:start+320]
    frame_win=frame*win
    spec=np.fft.rfft(frame_win,n=512)
    frame1=np.fft.irfft(spec,n=512)
    out[start:start+320]+=frame1[:320]*win
err=np.max(np.abs(sig[160:-160]-out[160:-160]))#验证重构
print("误差：",err)
plt.figure(figsize=(10,4))#只截取语音刚出现的那 20ms（16000 到 16320，共 320 个点）
s, e = 16000, 16320
plt.plot(sig[s:e],label="Input(Original)",linewidth=2)
plt.plot(out[s:e],"--",label="Output (STFT+IFFT)",linewidth=2)

plt.title(f"STFT Perfect Reconstruction Check (Max Err = {err:.2e})")
plt.xlabel("Sample Index (offset from 16000)")
plt.ylabel("Amplitude")
plt.legend()       # 显示右上角线条名字
plt.grid(True)     # 显示背景网格
# 4. 保存成图片到 data 目录（比弹窗更稳，直接在 Windows 里双击打开就能看！）
plt.tight_layout()
plt.savefig("data/stft_check.png", dpi=150)
plt.close()
print("对比图已保存到 data/stft_check.png")