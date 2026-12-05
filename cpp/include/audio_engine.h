#ifndef AUDIO_ENGINE_H
#define AUDIO_ENGINE_H

#include "ns_module.h"

// 引擎状态结构体：所有内存全部静态固定在结构体内部，实现 Zero-malloc
typedef struct{
    uint64_t  frame_count;// 帧计数器占位

    float win[ENGINE_FRAME_SIZE]; //hann窗

    float in_buf[ENGINE_FRAME_SIZE];//输入滑窗缓存
    float ola_buf[ENGINE_FRAME_SIZE];//输出重叠缓存

    float fft_in[ENGINE_FFT_SIZE];//补零
    float time_out[ENGINE_FFT_SIZE];

    float hpf_prev_x;
    float hpf_prev_y;//高通滤波器状态

    NsState ns;

    float agc_gain;//agc状态

    kiss_fftr_cfg fft_cfg; 
    kiss_fftr_cfg ifft_cfg;
    kiss_fft_cpx freq_out[ENGINE_NUM_BINS];
}AudioEngine;

// 初始化引擎
int engine_init(AudioEngine* eng,NsMethod method);

//释放引擎内存
void engine_deinit(AudioEngine* eng);

//高通滤波器
float engine_apply_hpf(AudioEngine* eng, float in_pcm, float r);


//AGC
void engine_apply_agc(AudioEngine* eng);

// 流式处理单帧：每次输入 160 个 int16 采样点，输出 160 个处理后的 int16 采样点
void engine_process_frame(AudioEngine* eng, const int16_t* in_pcm, int16_t* out_pcm);



#endif //AUDIO_ENGINE_H