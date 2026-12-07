import numpy as np
import audio_utils

def build_bark_filterbank(n_bands=20, n_fft=512, fs=16000):
    bark_max = 26.81 * (fs / 2) / (1960 + fs / 2) - 0.53
    n_bins = n_fft // 2 + 1
    freq_n = fs / n_fft
    bark = np.linspace(0.0, bark_max, n_bands)
    freq = 1960 * ((bark + 0.53)/(26.81-(bark + 0.53)))
    c =  freq / freq_n
    c[0] = 0.0
    c[n_bands - 1] = float(n_bins - 1)
    fb = np.zeros((n_bands, n_bins), dtype=np.float32) # (20, 257)
    for k in range(n_bins):
        for b in range(n_bands - 1):
            if c[b] <= k <= c[b + 1]:
                t = (k - c[b]) / (c[b + 1] - c[b]) # 离左边多远的比例 (0~1)
                fb[b, k] = 1.0 - t                   # 离左边近就多给左边
                fb[b + 1, k] = t                     # 离右边近就多给右边
                break
    return fb,freq

if __name__ == "__main__":
    fb,freq = build_bark_filterbank(n_bands=20, n_fft=512, fs=16000)
    print("bark对应频率:",freq)
    px = np.random.rand(257)
    if(abs(np.sum(fb @ px) - np.sum(px)) < 1e-5):
        print("能量守恒")
    if(np.max(np.abs(fb.T @ np.ones(20) - 1.0)) < 1e-6):
        print("全1直通")
    clean = audio_utils.load_wav("data/real_speech/clean_fileid_147.wav")
    noisy = audio_utils.load_wav("data/real_speech/noisy_snr5_babble_fileid_147.wav")
    clean = audio_utils.apply_hpf(clean)
    noisy = audio_utils.apply_hpf(noisy)
    noise = noisy - clean
    w = 0.5-0.5*np.cos(2*np.pi*np.arange(320)/320)#周期hann窗
    win = np.sqrt(w)
    out = np.zeros_like(clean)
    for start in range(0, len(clean) - 320 + 1, 160):
        # 1. 各自切帧、加窗、rfft，得到复数频谱
        spec_clean = np.fft.rfft(clean[start:start+320] * win, n=512)
        spec_noise = np.fft.rfft(noise[start:start+320] * win, n=512)
        spec_noisy = np.fft.rfft(noisy[start:start+320] * win, n=512)

        # 2. 只平方一次，算功率谱
        P_clean = np.abs(spec_clean) ** 2
        P_noise = np.abs(spec_noise) ** 2

        # 3. 257 -> 20 打包，算理想增益，再 20 -> 257 展开
        E_clean = fb @ P_clean
        E_noise = fb @ P_noise
        g_band = np.sqrt(E_clean / (E_clean + E_noise + 1e-12))
        g_bin = fb.T @ g_band

        # 4. 直接乘 noisy 的复数频谱，IFFT + 合成窗 + OLA
        spec_hat = spec_noisy * g_bin
        frame_out = np.fft.irfft(spec_hat, n=512)
        out[start:start+320] += frame_out[:320] * win

    # 5. 循环结束后别忘了打分！
    print("Raw  (PESQ, STOI, SI-SDR):", audio_utils.calc_metrics(clean, noisy))
    print("Oracle 20-band IRM      :", audio_utils.calc_metrics(clean, out))
    
    
        
