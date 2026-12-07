import audio_utils
import ns_algorithms
"""
备选方案，如果音频太多，读取整个文件夹
from pathlib import Path

wav_dir = Path("data")  # 放音频的文件夹路径
for path in sorted(wav_dir.glob("*.wav")):
    sig = load_wav(str(path))  # str(path) 转成普通路径字符串
    # 在这里处理 sig ...

"""
clean_paths = [
    "/mnt/hgfs/sharefile/denoise/data/real_speech/clean_fileid_19.wav",
    "/mnt/hgfs/sharefile/denoise/data/real_speech/clean_fileid_64.wav",
    "/mnt/hgfs/sharefile/denoise/data/real_speech/clean_fileid_147.wav",
    ]
noisy_paths = [
    "/mnt/hgfs/sharefile/denoise/data/real_speech/noisy_snr5_fileid_19.wav",
    "/mnt/hgfs/sharefile/denoise/data/real_speech/noisy_snr5_wind_fileid_64.wav",
    "/mnt/hgfs/sharefile/denoise/data/real_speech/noisy_snr5_babble_fileid_147.wav",
    ]

for idx, (clean_path, noisy_path) in enumerate(zip(clean_paths, noisy_paths)):
    clean = audio_utils.load_wav(clean_path)
    noisy = audio_utils.load_wav(noisy_path)

    noisy_hpf = audio_utils.apply_hpf(noisy)
    sig = ns_algorithms.denoise_v1_wiener(noisy_hpf)
    sig_v2 = ns_algorithms.denoise_v2_mcra_dd(noisy_hpf)
    sig_v3 = ns_algorithms.denoise_v3_rnnoise(noisy_hpf)
    #out_sig = audio_utils.apply_agc(sig)
    audio_utils.save_wav(f"data/out_speech/out_v1_{idx}.wav",sig)
    audio_utils.save_wav(f"data/out_speech/out_v2_{idx}.wav",sig_v2)
    audio_utils.save_wav(f"data/out_speech/out_v3_{idx}.wav",sig_v3)

    p_in, st_in, sd_in = audio_utils.calc_metrics(clean, noisy)
    p_out, st_out, sd_out = audio_utils.calc_metrics(clean, sig)
    p_out_v2, st_out_v2, sd_out_v2 = audio_utils.calc_metrics(clean, sig_v2)
    p_out_v3, st_out_v3, sd_out_v3 = audio_utils.calc_metrics(clean, sig_v3)
    print(f"[{idx}] 原始 -> PESQ: {p_in:.3f}, STOI: {st_in:.3f}, SI-SDR: {sd_in:.2f} dB")
    print(f"[{idx}] v0.1.1 -> PESQ: {p_out:.3f}, STOI: {st_out:.3f}, SI-SDR: {sd_out:.2f} dB")
    print(f"[{idx}] v0.1.2 -> PESQ: {p_out_v2:.3f}, STOI: {st_out_v2:.3f}, SI-SDR: {sd_out_v2:.2f} dB")
    print(f"[{idx}] v0.1.3 -> PESQ: {p_out_v3:.3f}, STOI: {st_out_v3:.3f}, SI-SDR: {sd_out_v3:.2f} dB\n")



