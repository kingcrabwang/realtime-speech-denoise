# 基于 C/C++ 的实时单通道语音降噪与增益前端引擎

一个从零手写的单通道实时语音前处理引擎，包含 **Python 算法原型、PyTorch 轻量神经网络训练与 DNS-Challenge 对比评测**，以及 **模块化可插拔、Zero-malloc 的 C/C++ 流式落地实现**（16kHz / 16-bit PCM，10ms 帧移）。

## 1. 系统流水线架构

```text
Input PCM (16kHz, 160 samples / 10ms)
  └─► HPF (一阶高通去直流/低频，fc ≈ 76Hz)
        └─► STFT (320 点周期 √Hann 窗 + 512 点 KissFFT)
              └─► 可插拔降噪槽位 (ns_module)
                    ├─ [wiener]  能量 VAD + 时频平滑维纳滤波
                    ├─ [mcra]    MCRA 最小值追踪 + Decision-Directed 先验维纳
                    └─ [rnnoise] 20 维 Bark 频带 + 64 维 GRU 轻量神经网络 (静态权重)
                    └─► IFFT + OLA 重叠相加 (50% 重叠)
                          └─► AGC (RMS 自动增益 + 软门限防抽搐 + 防削波) ─► Output PCM
```

## 2. 目录结构

- `docs/`：设计文档（`design_doc.md`）与实战避坑笔记（`dev_notes.md`）
- `python/`：
  - `audio_utils.py` / `ns_algorithms.py` / `eval_dns.py`：公共音频工具、`Wiener` / `MCRA+DD` / `Tiny-RNNoise` 对比实现、PESQ/STOI/SI-SDR 评测脚本
  - `bark_utils.py`：20 频带 Bark 滤波器组、Oracle IRM 上限测试与特征提取（40 维 Log+Delta）
  - `rnnoise_net.py` / `train_rnnoise.py` / `export_weights.py`：PyTorch `TinyRNNoise` 网络定义、动态混噪训练与 C 头文件权重导出（含 `1.79e-07` 精度对账）
  - `verify_cpp_denoise.py` & `legacy/`：双端波形对齐校验脚本与 v0.1~v0.2 早期原型归档
- `cpp/`：
  - `include/` & `src/`：`audio_engine`（流式滑窗框架 + HPF + AGC）、`ns_module`（可插拔降噪模块）、`rnnoise_weights.h`（自动生成的静态 float 权重）、`main.cpp`（命令行工具）、`bench.cpp`（微基准压测）
  - `CMakeLists.txt`：构建静态库 `audio_engine` 及 `denoise_cli`、`bench_cli`（集成 `dr_wav` 与 `KissFFT`）

## 3. 快速编译与运行（Ubuntu / Linux）

### Debug 构建（开启 AddressSanitizer 内存越界与泄漏检测）
```bash
cmake -S cpp -B ~/denoise_build
cmake --build ~/denoise_build

# 指定输入/输出音频与降噪模式 (wiener / mcra / rnnoise)
~/denoise_build/denoise_cli data/real_speech/noisy_snr5_wind_fileid_64.wav data/out_speech/cpp_v2_wind.wav mcra
~/denoise_build/denoise_cli data/real_speech/noisy_snr5_fileid_19.wav data/out_speech/cpp_v3_19.wav rnnoise
```

### Release 构建（关闭 ASan，测真实极限性能）
```bash
cmake -S cpp -B ~/denoise_release -DENABLE_ASAN=OFF
cmake --build ~/denoise_release
~/denoise_release/bench_cli
```

### Python 评测与权重导出
```bash
python python/bark_utils.py      # 验证 Bark 能量守恒、全 1 直通与 Oracle 20 频带上界
python python/rnnoise_net.py     # 验证 TinyRNNoise 参数量与批量/流式一致性
python python/eval_dns.py        # 3 算法在 DNS-Challenge 5dB 样本上的同台打分
python python/export_weights.py  # 校验手动 GRU 公式误差并导出 cpp/include/rnnoise_weights.h
```

## 4. 实测指标与性能结果

### 4.1 工程对齐与 Release 压测性能（1000 帧预热 + 10 万帧防优化黑洞统计）

| 评估项目 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| STFT/IFFT 完美重构 | 最大误差 `< 1e-16` (Py) / `0` (C++ int16) | 320 窗长 / 160 帧移 / 512 FFT |
| Python vs C++ 对齐（v0.1 / v0.3） | `0.999999` (v0.1) / **`0.9851`** (v0.3) | v0.3 差异来自流式第 0 帧半窗补零与在线帧级 AGC |
| 单帧算法缓冲延迟 | `10 ms` (160 samples) | 流式逐帧处理 |
| 单帧耗时（`wiener` / `mcra` / `rnnoise`） | **`0.005232 ms`** / **`0.005847 ms`** / **`0.021795 ms`** | `-O2` Release（关闭 ASan） |
| 实时率 RTF（`wiener` / `mcra` / `rnnoise`） | **`0.000523`** / **`0.000585`** / **`0.002179`** | 单核 CPU 占用 **`0.052%`** / **`0.059%`** / **`0.218%`** |
| 内存安全性 | `engine_process_frame` **Zero-malloc** | 经 ASan 验证零越界、零内存泄漏 |

### 4.2 微软 DNS-Challenge 5dB 测试样本对比（`PESQ_wb` / `STOI` / `SI-SDR`）

#### Python 算法横向对比（`HPF -> NS`，纯降噪对比）
| 测试样本（SNR = 5 dB） | 原始带噪 | v0.1 (`wiener`) | v0.2 (`mcra+dd`) | v0.3 (`tiny-rnnoise`) |
| :--- | :--- | :--- | :--- | :--- |
| `fileid_19`（常规环境噪） | `1.600` / `0.930` / `4.96 dB` | `1.699` / `0.912` / `5.03 dB` | `1.540` / `0.929` / `4.60 dB` | **`1.900`** / **`0.941`** / **`6.86 dB`** |
| `fileid_64`（风噪 `wind`） | `3.210` / `0.993` / `5.02 dB` | **`3.521`** / `0.973` / `14.44 dB` | `3.389` / **`0.992`** / **`15.68 dB`** | `3.485` / `0.984` / `15.44 dB` |
| `fileid_147`（嘈杂人声 `babble`） | `1.261` / `0.887` / `5.04 dB` | `1.347` / `0.870` / `3.91 dB` | `1.358` / **`0.889`** / `4.54 dB` | **`1.389`** / `0.876` / **`5.93 dB`** |

#### C++ 完整流式引擎落地实测（`HPF -> STFT -> NS -> IFFT/OLA -> AGC`）
- **`fileid_64` 风噪（Raw: `PESQ 3.210, STOI 0.993, SI-SDR 5.02 dB`）**：
  - C++ `wiener`：`PESQ = 3.419`（**+0.209**），`STOI = 0.956`，`SI-SDR = 12.32 dB`（**+7.30 dB**）
  - C++ `mcra`：`PESQ = 3.330`（**+0.120**），`STOI = 0.980`，`SI-SDR = 13.39 dB`（**+8.37 dB**）
- **`fileid_19` 常规噪声（Raw: `PESQ 1.600, STOI 0.930, SI-SDR 4.96 dB`）**：
  - C++ `rnnoise`：`PESQ = 1.754`（**+0.154**），`STOI = 0.917`，`SI-SDR = 5.40 dB`（左移 160 点对齐流式延迟后实测）
