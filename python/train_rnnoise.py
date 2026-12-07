import glob
import os
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import lfilter

import audio_utils
import bark_utils
from rnnoise_net import TinyRNNoise


def random_clean_slice(waves, clip_len=48000):
    """从语音池里随机切一段 3 秒 (48000 采样点) 的非静音片段"""
    for _ in range(10):
        w = waves[np.random.randint(len(waves))]
        if len(w) <= clip_len:
            seg = np.pad(w, (0, clip_len - len(w)))
        else:
            start = np.random.randint(0, len(w) - clip_len + 1)
            seg = w[start:start + clip_len]
        # 尽量避开整段几乎没说话的静音切片
        if np.sqrt(np.mean(seg ** 2)) > 0.005:
            return seg.copy()
    return seg.copy()


def synthesize_noise(waves, clip_len=48000):
    """随机合成 3 类噪声之一: 0=白噪, 1=低频风噪, 2=多人嘈杂(Babble)"""
    mode = np.random.choice([0, 1, 2], p=[0.30, 0.35, 0.35])
    if mode == 0:
        noise = np.random.randn(clip_len).astype(np.float32)
        noise = audio_utils.apply_hpf(noise)
    elif mode == 1:
        white = np.random.randn(clip_len).astype(np.float32)
        alpha = np.random.uniform(0.80, 0.96)
        # 一阶低通 IIR: y[n] = (1-alpha)*x[n] + alpha*y[n-1]
        noise = lfilter([1.0 - alpha], [1.0, -alpha], white).astype(np.float32)
        noise = audio_utils.apply_hpf(noise)
    else:
        # 叠 2~3 个不同说话人当背景噪声
        n_spks = np.random.randint(2, 4)
        noise = sum(random_clean_slice(waves, clip_len) for _ in range(n_spks))
    return noise


def make_batch(waves, fb, batch_size=16, clip_len=48000):
    """现场混音并提取 (X特征, Y标准答案IRM) 一整个批次"""
    x_list, y_list = [], []
    for _ in range(batch_size):
        clean = random_clean_slice(waves, clip_len)
        noise = synthesize_noise(waves, clip_len)

        # 1. 按随机 SNR (-2 dB ~ +15 dB) 缩放噪声音量
        c_rms = np.sqrt(np.mean(clean ** 2) + 1e-8)
        n_rms = np.sqrt(np.mean(noise ** 2) + 1e-8)
        snr_db = np.random.uniform(-2.0, 15.0)
        noise = noise * (c_rms / (n_rms * (10.0 ** (snr_db / 20.0))))

        # 2. 随机整体音量缩放 (让模型适应声音大大小小的说话人)，并防削波截断
        vol = 10.0 ** np.random.uniform(-0.5, 0.3)
        clean = clean * vol
        noise = noise * vol
        noisy = clean + noise
        peak = np.max(np.abs(noisy))
        if peak > 0.95:
            scale = 0.95 / peak
            clean, noise, noisy = clean * scale, noise * scale, noisy * scale

        # 3. 用 bark_utils 提取 40 维输入特征 + 20 维标准答案 IRM
        _, E_clean = bark_utils.compute_band_energy(clean, fb)
        _, E_noise = bark_utils.compute_band_energy(noise, fb)
        _, E_noisy = bark_utils.compute_band_energy(noisy, fb)

        feats = bark_utils.extract_band_features(E_noisy)  # (T, 40)
        irm = np.sqrt(E_clean / (E_clean + E_noise + 1e-12)).astype(np.float32)  # (T, 20)

        x_list.append(feats)
        y_list.append(irm)

    return torch.from_numpy(np.stack(x_list)), torch.from_numpy(np.stack(y_list))


def main():
    # 【device 位置 1】自动选择 GPU 或 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用训练设备:", device)

    # 1. 加载 30 条干净语音（提前过 HPF 并常驻内存，训练更快）
    wav_paths = sorted(glob.glob(os.path.expanduser("~/datasets_tmp/train_clean/*.wav")))
    assert len(wav_paths) >= 10, f"找不到训练语音，当前只找到 {len(wav_paths)} 条"
    all_waves = [audio_utils.apply_hpf(audio_utils.load_wav(p)) for p in wav_paths]

    # 严格划分：前 27 条做训练集，最后 3 条做验证集
    train_waves = all_waves[:-3]
    val_waves = all_waves[-3:]
    print(f"加载完成: 训练集 {len(train_waves)} 条, 验证集 {len(val_waves)} 条")

    fb, _ = bark_utils.build_bark_filterbank(n_bands=20, n_fft=512, fs=16000)

    # 用固定种子提前生成一份不变的“模拟考卷”（24 段混合语音），方便公平对比每轮进步
    np.random.seed(42)
    val_x, val_y = make_batch(val_waves, fb, batch_size=24)
    val_x, val_y = val_x.to(device), val_y.to(device)

    # 【device 位置 2】建好模型并搬到 device 上
    torch.manual_seed(42)
    model = TinyRNNoise().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    os.makedirs("checkpoints", exist_ok=True)
    save_path = "checkpoints/tiny_rnnoise.pt"
    best_val_loss = float("inf")

    epochs = 40
    steps_per_epoch = 15
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # --- 训练阶段 ---
        model.train()
        train_loss_sum = 0.0
        for _ in range(steps_per_epoch):
            x, target = make_batch(train_waves, fb, batch_size=16)
            # 【device 位置 3】每批数据搬到同一台 device 上
            x, target = x.to(device), target.to(device)

            # 经典 5 步训练口诀
            optimizer.zero_grad()          # 1. 清空旧梯度
            pred, _ = model(x)             # 2. 前向传播预测增益
            loss = criterion(pred, target) # 3. 计算均方误差扣分
            loss.backward()                # 4. 反向传播算梯度
            optimizer.step()               # 5. 优化器更新参数

            train_loss_sum += loss.item()

        train_loss = train_loss_sum / steps_per_epoch

        # --- 验证阶段（模拟考） ---
        model.eval()
        with torch.no_grad():
            val_pred, _ = model(val_x)
            val_loss = criterion(val_pred, val_y).item()

        mark = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            mark = "  <-- 刷新最佳存档!"

        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}{mark}")

    print(f"\n训练完成! 总耗时: {time.time() - t0:.1f}s | 最佳模型已保存至: {save_path}")


if __name__ == "__main__":
    main()