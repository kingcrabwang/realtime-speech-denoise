#ifndef AUDIO_ENGINE_H
#define AUDIO_ENGINE_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#include "kiss_fft.h"
#include "kiss_fftr.h"

#define ENGINE_SAMPLE_RATE 16000
#define ENGINE_HOP_SIZE    160  //10ms帧移
#define ENGINE_FRAME_SIZE  320  //20ms帧长
#define ENGINE_FFT_SIZE    512
#define ENGINE_NUM_BINS    257  // 512/2+1
#define ENGINE_HPF_R       0.97f //

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// 引擎状态结构体：所有内存全部静态固定在结构体内部，实现 Zero-malloc
typedef struct{
    int frame_count;// 帧计数器占位

    float win[ENGINE_FRAME_SIZE]; //hann窗

    float in_buf[ENGINE_FRAME_SIZE];//输入滑窗缓存
    float ola_buf[ENGINE_FRAME_SIZE];//输出重叠缓存

    float fft_in[ENGINE_FFT_SIZE];//补零
    float time_out[ENGINE_FFT_SIZE];

    float hpf_prev_x;
    float hpf_prev_y;//高通滤波器状态

    float noise_psd[ENGINE_NUM_BINS];
    float prev_px[ENGINE_NUM_BINS];
    float prev_gain[ENGINE_NUM_BINS];//降噪状态

    float agc_gain;//agc状态

    
    kiss_fftr_cfg fft_cfg; 
    kiss_fftr_cfg ifft_cfg;
    kiss_fft_cpx freq_out[ENGINE_NUM_BINS];
}AudioEngine;

// 初始化引擎
void engine_init(AudioEngine* eng);

//释放引擎内存
void engine_deinit(AudioEngine* eng);

//高通滤波器
float engine_apply_hpf(AudioEngine* eng, float in_pcm, float r);

//光滑 + 滤波
void engine_apply_wiener_filter(AudioEngine* eng);

//AGC
void engine_apply_agc(AudioEngine* eng);

// 流式处理单帧：每次输入 160 个 int16 采样点，输出 160 个处理后的 int16 采样点
void engine_process_frame(AudioEngine* eng, const int16_t* in_pcm, int16_t* out_pcm);



#endif //AUDIO_ENGINE_H