#include <stdio.h>
#include <stdlib.h>
#include <vector>

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#include "audio_engine.h"

int main(int argc, char* argv[]){
    const char* in_path  = (argc >= 2) ? argv[1] : "data/test_noisy.wav";
    const char* out_path = (argc >= 3) ? argv[2] : "data/cpp_denoised.wav";
    NsMethod method = NS_METHOD_MCRA_DD;
    if (argc >= 4 && strcmp(argv[3], "wiener") == 0) {
        method = NS_METHOD_WIENER;
    }
    else if (argc >= 4 && strcmp(argv[3], "rnnoise") == 0) {
        method = NS_METHOD_RNNOISE;
    }
    // 1. 读取输入 WAV
    unsigned int channels = 0;
    unsigned int sampleRate = 0;
    drwav_uint64 totalFrames = 0;

    drwav_int16* data = drwav_open_file_and_read_pcm_frames_s16(in_path, &channels, &sampleRate, &totalFrames, nullptr);

    if (data == nullptr){
        printf("Failed to open WAV file!\n");
        return -1;
    }

    // 2. 检查音频格式是否符合引擎要求
    if (channels != 1 || sampleRate != ENGINE_SAMPLE_RATE){
        printf("Unsupported format: channels=%u, sampleRate=%u\n", channels, sampleRate);
        drwav_free(data, nullptr);
        return -1;
    }

    // 3. 准备输出缓冲区（自动初始化为 0，函数结束自动释放）
    std::vector<int16_t> out_buf(totalFrames, 0);

    // 4. 初始化引擎并逐帧处理（每次推进 160 个采样点）
    AudioEngine eng;
    if (engine_init(&eng, method) != 0) {
        printf("Failed to init audio engine!\n");
        drwav_free(data, nullptr);
        return -1;
    }
    
    for (drwav_uint64  i =0; i + ENGINE_HOP_SIZE <= totalFrames; i += ENGINE_HOP_SIZE){
        engine_process_frame(&eng, &data[i], &out_buf[i]);
    }
    printf("Processed %llu frames.\n", (unsigned long long)eng.frame_count);

    // 5. 写出处理后的 WAV 文件
    drwav wav_out;
    drwav_data_format format;
    format.container = drwav_container_riff;
    format.format = DR_WAVE_FORMAT_PCM;
    format.channels = 1;
    format.sampleRate = ENGINE_SAMPLE_RATE;
    format.bitsPerSample = 16;

    if(!(drwav_init_file_write(&wav_out, out_path, &format, nullptr))){
        printf("Failed to write WAV file!\n");
        drwav_free(data, nullptr);
        engine_deinit(&eng);
        return -1;
    }

    drwav_write_pcm_frames(&wav_out, totalFrames, out_buf.data());
    drwav_uninit(&wav_out);
    engine_deinit(&eng);

    // 6. 释放 dr_wav 读取时申请的内存
    drwav_free(data, nullptr);
    printf("Done! Saved to %s\n", out_path);
    return 0;
}
