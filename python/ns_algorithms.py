import numpy as np

def denoise_v1_wiener(sig):
    noise_psd = np.zeros(257, dtype=np.float32)
    w = 0.5-0.5*np.cos(2*np.pi*np.arange(320)/320)#周期hann窗
    win = np.sqrt(w)
    out = np.zeros_like(sig)
    for i in range(5):#前5帧初始化noise_psd
        start = i*160
        frame = sig[start:start+320]
        spec = np.fft.rfft(frame * win,n=512)
        px = np.abs(spec) ** 2
        noise_psd += px
    noise_psd = noise_psd/5

    alpha = 1.05
    prev_gain = np.ones(257)
    gain_min = 0.10#Noise Floor Shaping 牺牲极限底噪深度
    for start in range(0,len(sig)-320+1,160):#逐帧降噪
        frame = sig[start:start+320]
        frame_win = frame*win
        spec = np.fft.rfft(frame_win,n=512)
        px = np.abs(spec)**2
        if start == 0:
            prev_px = px
        snr_ratio = np.mean(px) / (np.mean(noise_psd) + 1e-10)
        if snr_ratio < 2.0:
            noise_psd = 0.95 * noise_psd + 0.05 * px
        px_smooth = 0.5 * prev_px + 0.5 * px#对功率谱平滑
        gain_raw = np.maximum((px_smooth-alpha*noise_psd)/(px_smooth+10**-10),gain_min)#维纳滤波计算初始增益
        prev_px = px
        gain = 0.7 * prev_gain + 0.3 * gain_raw
        prev_gain = gain#逐帧平滑增益
        spec_denoise = spec*gain
        frame1 = np.fft.irfft(spec_denoise,n=512)
        out[start:start+320] += frame1[:320]*win
    return out


def denoise_v2_mcra_dd(sig):
    noise_psd = np.zeros(257, dtype=np.float32)
    w = 0.5-0.5*np.cos(2*np.pi*np.arange(320)/320)#周期hann窗
    win = np.sqrt(w)
    out = np.zeros_like(sig)

    for start in range(0,len(sig)-320+1,160):#逐帧降噪
        frame = sig[start:start+320]
        frame_win = frame*win
        spec = np.fft.rfft(frame_win,n=512)
        px = np.abs(spec)**2
        if start == 0:
            s_pow = px.copy()
            s_min = px.copy()
            noise_psd = px.copy()
            px_prev = px.copy()
            gain_prev = np.ones(257, dtype=np.float32) * 0.15

        s_pow = 0.8 * s_pow + 0.2 * px
        s_min = np.where(s_pow < s_min, 0.7 * s_min + 0.3 * s_pow, s_min * 1.003)
        ratio = s_pow / (s_min + 1e-10)
        noise_psd = np.where(ratio < 2.5, 0.90 * noise_psd + 0.10 * px, noise_psd)

        gamma = px / (noise_psd + 1e-10)
        s_pre = gain_prev ** 2 *  px_prev
        xi =  0.85 * s_pre /  (noise_psd + 1e-10) + 0.15 * np.maximum(gamma - 1.0, 0.0)
        gain = np.maximum(xi / (1.0 + xi), 0.10)
        px_prev = px
        gain_prev = gain
        spec_denoise = spec*gain
        frame1 = np.fft.irfft(spec_denoise,n=512)
        out[start:start+320] += frame1[:320]*win
    return out