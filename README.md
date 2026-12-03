# 基于 C/C++ 的实时单通道语音降噪与增益前端引擎

一个从零手写的单通道实时语音前处理引擎，包含 **Python 算法原型与对比验证**，以及 **Zero-malloc C/C++ 流式落地实现**（16kHz / 16-bit PCM，10ms 帧移）。

## 1. 系统流水线架构

Input PCM (16kHz, 160 samples / 10ms)
  └─► HPF (一阶高通去直流/低频)
        └─► STFT (320 点周期 √Hann 窗 + 512 点 KissFFT)
              └─► VAD + 平滑维纳降噪 (257 bins)
                    └─► IFFT + OLA 重叠相加 (50% 重叠)
                          └─► AGC (RMS 自动增益 + 防削波) ─► Output PCM

## 2. 目录结构

- `docs/`：设计文档与开发复盘笔记
- `python/`：算法原型（STFT 重构校验、MVP/v2 降噪、C++ 对齐验证）
- `cpp/`：C/C++ 实时流式引擎源码（集成 `dr_wav` 与 `KissFFT`）

## 3. 快速编译与运行（Ubuntu / Linux）

### Debug 构建（开启 AddressSanitizer 内存越界与泄漏检测）
cmake -S cpp -B ~/denoise_build
cmake --build ~/denoise_build
~/denoise_build/denoise_cli

### Release 构建（关闭 ASan，测真实极限性能）
cmake -S cpp -B ~/denoise_release -DENABLE_ASAN=OFF
cmake --build ~/denoise_release
~/denoise_release/bench_cli

### Python 算法验证与双端对齐
python3 python/gen_test_wav.py
python3 python/denoise_v2.py
python3 python/verify_cpp_denoise.py

## 4. 实测指标与性能结果（v0.1 MVP）

| 评估项目 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| STFT/IFFT 完美重构 | 最大误差 `< 1e-16` (Py) / `0` (C++ int16) | 320 窗长 / 160 帧移 / 512 FFT |
| Python vs C++ 对齐 | 稳态波形相关系数 **`0.999999`** | 纯噪声段压制：Py `12.72 dB` / C++ `12.87 dB` |
| 单帧算法缓冲延迟 | `10 ms` (160 samples) | 流式逐帧处理 |
| 单帧平均处理耗时 | **`0.00525 ms`** (5.25 μs) | `-O2` Release，1000 帧预热 + 10 万帧平均 |
| 实时率 (RTF) | **`0.000525`** | 估算单核 CPU 占用率 **`< 0.06%`** |
| 内存安全性 | `engine_process_frame` **Zero-malloc** | 经 ASan 验证零越界、零内存泄漏 |