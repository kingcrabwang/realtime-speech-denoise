#include "audio_engine.h"

void engine_init(AudioEngine* eng){
    memset(eng, 0, sizeof(AudioEngine));//清零，确保不会存在残留随机数字
    eng->frame_count = 0;
    eng->fft_cfg = kiss_fftr_alloc(ENGINE_FFT_SIZE, 0, nullptr, nullptr);
    eng->ifft_cfg = kiss_fftr_alloc(ENGINE_FFT_SIZE, 1, nullptr, nullptr);
    for (int i = 0; i < ENGINE_FRAME_SIZE; i++){
        float w = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * i / ENGINE_FRAME_SIZE);
        eng->win[i] = sqrtf(w);
    }
}

void engine_deinit(AudioEngine* eng){
    kiss_fftr_free(eng->fft_cfg);
    kiss_fftr_free(eng->ifft_cfg);
    eng->fft_cfg = nullptr;
    eng->ifft_cfg = nullptr;
}

void engine_process_frame(AudioEngine* eng, const int16_t* in_pcm, int16_t* out_pcm){   
    memset(eng->fft_in, 0, sizeof(eng->fft_in));//确保fft_in不会被随机数字污染，补的都是零  
    memmove(eng->in_buf,eng->in_buf + ENGINE_HOP_SIZE,ENGINE_HOP_SIZE * sizeof(float));//后半段挪到前半段
    for (int i = 0; i < ENGINE_HOP_SIZE; i++){
        eng->in_buf[ENGINE_HOP_SIZE + i] = (float)in_pcm[i] / 32768.0f;
    }//新来的片段存在后半段
    for (int i = 0; i < ENGINE_FRAME_SIZE; i++) {
        eng->fft_in[i] = eng->in_buf[i] * eng->win[i];
    }//加窗补零

    kiss_fftr(eng->fft_cfg,eng->fft_in,eng->freq_out);
    kiss_fftri(eng->ifft_cfg, eng->freq_out, eng->time_out);

    for (int i = 0; i < ENGINE_FRAME_SIZE; i++){
        eng->ola_buf[i] += eng->time_out[i] * (1.0f / ENGINE_FFT_SIZE) * eng->win[i];
    }//KissFFT 逆变换不会自动除以N：做完正变换再逆变换，幅度会放大 512倍，所以从 kiss_fftri 出来后，必须手动乘以 1.0f / 512.0f。

    for (int i = 0; i < ENGINE_HOP_SIZE; i++){
        float val = eng->ola_buf[i];
        if (val > 1.0f) val = 1.0f;
        if (val < -1.0f) val = -1.0f;
        out_pcm[i] = (int16_t)roundf(val * 32767.0f);
    }
    memmove(eng->ola_buf, eng->ola_buf + ENGINE_HOP_SIZE,ENGINE_HOP_SIZE * sizeof(float));
    memset(eng->ola_buf + ENGINE_HOP_SIZE, 0, ENGINE_HOP_SIZE * sizeof(float));
    
    eng->frame_count++;
}