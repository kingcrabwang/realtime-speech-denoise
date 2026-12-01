#ifndef AUDIO_ENGINE_H
#define AUDIO_ENGINE_H

#include <stdint.h>

#define ENGINE_SAMPLE_RATE 16000
#define ENGINE_HOP_SIZE    160  //10ms帧移
#define ENGINE_FRAME_SIZE  320  //20ms帧长
#define ENGINE_FFT_SIZE    512
#define ENGINE_NUM_BINS    257  // 512/2+1

// 引擎状态结构体：所有内存全部静态固定在结构体内部，实现 Zero-malloc
typedef struct{
    int frame_count;// 帧计数器占位
}AudioEngine;

// 初始化引擎
void engine_init(AudioEngine* eng);

// 流式处理单帧：每次输入 160 个 int16 采样点，输出 160 个处理后的 int16 采样点
void engine_process_frame(AudioEngine* eng, const int16_t* in_pcm, int16_t* out_pcm);



#endif //AUDIO_ENGINE_H