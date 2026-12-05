#include <chrono>
#include <stdio.h>
#include <math.h>
#include "audio_engine.h"

int main(){
    int16_t in_pcm[ENGINE_HOP_SIZE];
    int16_t out_pcm[ENGINE_HOP_SIZE];
    volatile int64_t sink = 0;

    for (int i = 0; i < ENGINE_HOP_SIZE; i++) {
        in_pcm[i] = (int16_t)(5000.0f * sinf(2.0f * 3.1415926f * 440.0f * i / 16000.0f));
    }
    AudioEngine eng;
    if (engine_init(&eng, NS_METHOD_MCRA_DD) != 0) return -1;
    for (int i = 0; i < 1000; i++) {
        engine_process_frame(&eng, in_pcm, out_pcm);
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100000; i++){
        engine_process_frame(&eng, in_pcm, out_pcm);
        sink += out_pcm[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    float total_ms =
    std::chrono::duration<double, std::milli>(t1 - t0).count();
    float avg_ms = total_ms / 100000.0;
    float rtf = avg_ms / 10.0;
    float cpu_pct = rtf * 100.0;
    printf("单帧平均处理耗时:%f\n",avg_ms);
    printf("实时率 RTF:%f\n",rtf);
    printf("单核 CPU 占用率估算:%f%%\n",cpu_pct);
    printf("校验黑洞值 sink = %lld\n", (long long)sink);
    engine_deinit(&eng);
    return 0;
}