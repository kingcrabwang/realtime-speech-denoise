# 单通道实时语音降噪与增益前端引擎 - 设计文档 (v0.1 MVP)

## 1. 项目目标 (Scope)
- 本期交付（P0）：输入一段带噪音频，处理后输出一段抑制噪声处理后的音频
- 本期不做（Non-goals）：暂不做麦克风实时采集、暂不做深度学习模型

## 2. 核心音频规格 (Audio Spec)
- 采样率 (Sample Rate): 16000 Hz（语音场景主流标准）
- 声道数: 1 (Mono)
- 外部接口格式: 16-bit Signed PCM (.wav)
- 引擎内部计算格式: float32，归一化范围 [-1.0, 1.0)
- 帧移 (Hop Size): 10 ms = 等于160个采样点
- 帧长 (Frame / Window Size): 20 ms = 等于320个采样点
- FFT 点数 (N_FFT): 512（补零到 2 的整数次幂，方便后续 C 语言实现）
- 窗函数: Hann Window（50% 重叠时满足 COLA 完美重构条件）

## 3. 流水线架构 (Pipeline)
Input PCM -> [HPF] -> [分帧加窗 STFT] -> [VAD + 降噪 NS] -> [IFFT 重叠相加] -> [AGC] -> Output PCM

## 4. 里程碑验收标准 (Definition of Done)
- [已完成] M1 (Python): STFT + IFFT 无降噪直通，输入输出重建误差 < 1e-6
- [已完成] M1 (Python): 加入基础降噪和 AGC 后，语谱图背景底噪明显变浅，人声清晰可辨
- [已完成] M2 (C/C++): 逐帧流式处理，Process() 内零 malloc/new，无内存泄漏
- [已完成] M2 (C/C++): 处理同一条 WAV，与 Python 输出的对齐误差在可接受范围内