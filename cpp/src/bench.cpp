#include <chrono>
#include <stdio.h>
#include <math.h>
#include "audio_engine.h"

static int run_bench(NsMethod method, const char* name, const int16_t* in_pcm) {
    int16_t out_pcm[ENGINE_HOP_SIZE];
    volatile int64_t sink = 0;

    AudioEngine eng;
    if (engine_init(&eng, method) != 0) return -1;   // <-- 改动1：原来写死 MCRA，现在用参数 method

    for (int i = 0; i < 1000; i++) {
        engine_process_frame(&eng, in_pcm, out_pcm);
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100000; i++) {
        engine_process_frame(&eng, in_pcm, out_pcm);
        sink += out_pcm[0];
    }
    auto t1 = std::chrono::steady_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avg_ms = total_ms / 100000.0;
    double rtf = avg_ms / 10.0;
    double cpu_pct = rtf * 100.0;

    // <-- 改动2：打印时把名字 name 带上，方便对比三组数据
    printf("[%s] 单帧耗时: %.6f ms | RTF: %.6f | CPU: %.4f%% | sink = %lld\n",
           name, avg_ms, rtf, cpu_pct, (long long)sink);

    engine_deinit(&eng);
    return 0;
}

int main() {
    int16_t in_pcm[ENGINE_HOP_SIZE];
    for (int i = 0; i < ENGINE_HOP_SIZE; i++) {
        in_pcm[i] = (int16_t)(5000.0f * sinf(2.0f * 3.1415926f * 440.0f * i / 16000.0f));
    }

    run_bench(NS_METHOD_WIENER,  "wiener ", in_pcm);
    run_bench(NS_METHOD_MCRA_DD, "mcra   ", in_pcm);
    run_bench(NS_METHOD_RNNOISE, "rnnoise", in_pcm);
    return 0;
}