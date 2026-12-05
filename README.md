# 基于 C/C++ 的实时单通道语音降噪与增益前端引擎

一个从零手写的单通道实时语音前处理引擎，包含 **Python 算法原型与 DNS-Challenge 对比评测**，以及 **模块化可插拔、Zero-malloc 的 C/C++ 流式落地实现**（16kHz / 16-bit PCM，10ms 帧移）。

## 1. 系统流水线架构

```text
Input PCM (16kHz, 160 samples / 10ms)
  └─► HPF (一阶高通去直流/低频，fc ≈ 76Hz)
        └─► STFT (320 点周期 √Hann 窗 + 512 点 KissFFT)
              └─► 可插拔降噪槽位 (ns_module)
                    ├─ [wiener] 能量 VAD + 时频平滑维纳滤波
                    └─ [mcra]   MCRA 最小值追踪 + Decision-Directed 先验维纳
                    └─► IFFT + OLA 重叠相加 (50% 重叠)
                          └─► AGC (RMS 自动增益 + 软门限防抽搐 + 防削波) ─► Output PCM
```

## 2. 目录结构

- `docs/`：设计文档（`design_doc.md`）与实战避坑笔记（`dev_notes.md`）
- `python/`：
  - `audio_utils.py` / `ns_algorithms.py` / `eval_dns.py`：模块化公共工具、`Wiener` 与 `MCRA+DD` 对比实现、PESQ/STOI/SI-SDR 评测脚本
  - `gen_test_wav.py` / `stft_check.py` / `denoise_mvp.py` / `denoise_v2.py` / `verify_cpp_denoise.py`：原型迭代与双端对齐校验脚本
- `cpp/`：
  - `include/` & `src/`：`audio_engine`（流式滑窗框架 + HPF + AGC）、`ns_module`（可插拔降噪算法模块）、`main.cpp`（命令行工具）、`bench.cpp`（微基准压测）
  - `CMakeLists.txt`：构建静态库 `audio_engine` 及 `denoise_cli`、`bench_cli`（集成 `dr_wav` 与 `KissFFT`）

## 3. 快速编译与运行（Ubuntu / Linux）

### Debug 构建（开启 AddressSanitizer 内存越界与泄漏检测）
```bash
cmake -S cpp -B ~/denoise_build
cmake --build ~/denoise_build

# 默认路径运行，或指定输入/输出音频与降噪模式 (wiener / mcra)
~/denoise_build/denoise_cli
~/denoise_build/denoise_cli data/real_speech/noisy_snr5_wind_fileid_64.wav data/out_speech/cpp_v2_wind.wav mcra
```

### Release 构建（关闭 ASan，测真实极限性能）
```bash
cmake -S cpp -B ~/denoise_release -DENABLE_ASAN=OFF
cmake --build ~/denoise_release
~/denoise_release/bench_cli
```

### Python 算法验证与 DNS-Challenge 评测
```bash
python3 python/gen_test_wav.py
python3 python/denoise_v2.py
python3 python/verify_cpp_denoise.py
python3 python/eval_dns.py
```

## 4. 实测指标与性能结果

### 4.1 工程对齐与 Release 压测性能（1000 帧预热 + 10 万帧防优化黑洞统计）

| 评估项目 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| STFT/IFFT 完美重构 | 最大误差 `< 1e-16` (Py) / `0` (C++ int16) | 320 窗长 / 160 帧移 / 512 FFT |
| Python vs C++ 对齐（v0.1） | 稳态波形相关系数 **`0.999999`** | 纯噪声段压制：Py `12.72 dB` / C++ `12.87 dB` |
| 单帧算法缓冲延迟 | `10 ms` (160 samples) | 流式逐帧处理 |
| 单帧耗时（`wiener` / `mcra`） | **`0.00525 ms`** / **`0.00573 ms`** | `-O2` Release（关闭 ASan） |
| 实时率 RTF（`wiener` / `mcra`） | **`0.000525`** / **`0.000573`** | 估算单核 CPU 占用率 **`< 0.06%`** |
| 内存安全性 | `engine_process_frame` **Zero-malloc** | 经 ASan 验证零越界、零内存泄漏 |

### 4.2 微软 DNS-Challenge 5dB 测试样本对比（`PESQ_wb` / `STOI` / `SI-SDR`）

#### Python 算法横向对比（`HPF -> NS`，纯降噪对比）
| 测试样本（SNR = 5 dB） | 原始带噪 | v0.1 (`wiener`) | v0.2 (`mcra+dd`) |
| :--- | :--- | :--- | :--- |
| `fileid_19`（常规环境噪） | `1.600` / `0.930` / `4.96 dB` | **`1.699`** / `0.912` / **`5.03 dB`** | `1.540` / **`0.929`** / `4.60 dB` |
| `fileid_64`（风噪 `wind`） | `3.210` / `0.993` / `5.02 dB` | **`3.521`** / `0.973` / `14.44 dB` | `3.389` / **`0.992`** / **`15.68 dB`** |
| `fileid_147`（嘈杂人声 `babble`） | `1.261` / `0.887` / `5.04 dB` | `1.347` / `0.870` / `3.91 dB` | **`1.358`** / **`0.889`** / **`4.54 dB`** |

#### C++ 完整流式引擎落地实测（`HPF -> STFT -> NS -> IFFT/OLA -> AGC`，`fileid_64` 风噪）
- **带噪输入**：`PESQ = 3.210`，`STOI = 0.993`，`SI-SDR = 5.02 dB`
- **C++ `wiener` 模式**：`PESQ = 3.419`（**+0.209**），`STOI = 0.956`，`SI-SDR = 12.32 dB`（**+7.30 dB**）
- **C++ `mcra` 模式**：`PESQ = 3.330`（**+0.120**），`STOI = 0.980`，`SI-SDR = 13.39 dB`（**+8.37 dB**）
