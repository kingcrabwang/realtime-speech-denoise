#ifndef NS_MODULE_H
#define NS_MODULE_H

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

typedef enum{
    NS_METHOD_WIENER  = 0, // v0.1: 能量 VAD + 平滑维纳
    NS_METHOD_MCRA_DD = 1, // v0.2: MCRA 最小值追踪 + DD 先验维纳
    NS_METHOD_RNNOISE = 2
}NsMethod; //模式开关枚举

typedef struct{
    NsMethod method;

    float noise_psd[ENGINE_NUM_BINS];
    float prev_px[ENGINE_NUM_BINS];
    float prev_gain[ENGINE_NUM_BINS];//降噪状态

    float s_pow[ENGINE_NUM_BINS];
    float s_min[ENGINE_NUM_BINS];

    float rnnoise_prev_log[20];
    float rnnoise_h[64];
}NsState;


void ns_init(NsState* ns, NsMethod method);
void ns_process(NsState* ns, kiss_fft_cpx* freq_out, uint64_t frame_count);

#endif