#include "audio_engine.h"

void engine_init(AudioEngine* eng){
    memset(eng, 0, sizeof(AudioEngine));//全体清零，确保不会存在残留随机数字
    eng->agc_gain = 1.0f;
    for (int i = 0; i < ENGINE_NUM_BINS; i++){
        eng->prev_gain[i] = 0.1f;
    }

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

float engine_apply_hpf(AudioEngine* eng, float hpf_in, float r){
    float hpf_out;
    float coef = (1.0f + r) * 0.5f;
    float x = hpf_in;
    float y = coef * (x - eng->hpf_prev_x) + r * eng->hpf_prev_y;
    hpf_out = y;
    eng->hpf_prev_x = x;
    eng->hpf_prev_y = y;
    return hpf_out;
}

void engine_apply_wiener_filter(AudioEngine* eng){
    double px_sum = 0.0;
    float px[ENGINE_NUM_BINS];
    float noise_sum = 0.0f;
    float snr_ratio;
    const float alpha = 1.05f;
    const float gain_min = 0.10f;
    float px_smooth;
    float gain_raw;
    float gain;

    for(int k = 0; k < ENGINE_NUM_BINS; k++){
        px[k] = eng->freq_out[k].i * eng->freq_out[k].i + eng->freq_out[k].r * eng->freq_out[k].r;
        px_sum += px[k];
        noise_sum += eng->noise_psd[k];
    }
    

    if(eng->frame_count <= 5){
        for (int k = 0; k < ENGINE_NUM_BINS; k++){
            eng->freq_out[k].r *= 0.10f;
            eng->freq_out[k].i *= 0.10f;
            if (eng->frame_count >= 1){
                eng->noise_psd[k] += px[k];
                eng->prev_px[k] = px[k];
                if (eng->frame_count == 5){
                    eng->noise_psd[k] /= 5.0f;           
                }
            }  
        }
        return;//前5帧不参与降噪
    }
    snr_ratio = (float)(px_sum / ENGINE_NUM_BINS) / (noise_sum / ENGINE_NUM_BINS+ 1e-10f);

    for (int k = 0; k < ENGINE_NUM_BINS; k++){

        if(snr_ratio < 2.0f){
            eng->noise_psd[k] = 0.95f * eng->noise_psd[k] + 0.05f * px[k];
        }
        px_smooth = 0.5f * eng->prev_px[k] + 0.5 * px[k];//对功率谱平滑
        gain_raw = (px_smooth - alpha * eng->noise_psd[k]) / (px_smooth + 1e-10f);
        if (gain_raw < gain_min) gain_raw = gain_min;
        eng->prev_px[k] = px[k];
        gain = 0.7f * eng->prev_gain[k] + 0.3f * gain_raw;
        eng->prev_gain[k] = gain;
        eng->freq_out[k].i *= gain;
        eng->freq_out[k].r *= gain;
    } 
}

void engine_apply_agc(AudioEngine* eng){
    float sum_sq = 0.0f;
    float rms;
    float desired_gain;
    for (int i = 0; i < ENGINE_HOP_SIZE; i++){
        sum_sq += eng->ola_buf[i] * eng->ola_buf[i];
    }
    rms = sqrtf(sum_sq / ENGINE_HOP_SIZE + 1e-10f);
    if (rms > 0.02f){
        desired_gain = 0.15f / rms;
        if (desired_gain < 0.25f) desired_gain = 0.25f;
        if (desired_gain > 4.0f) desired_gain = 4.0f;
    }
    else 
        desired_gain = 1.0f;
    eng->agc_gain = 0.9f * eng->agc_gain + 0.1f * desired_gain;

}

void engine_process_frame(AudioEngine* eng, const int16_t* in_pcm, int16_t* out_pcm){
    memset(eng->fft_in, 0, sizeof(eng->fft_in));//确保fft_in不会被随机数字污染，补的都是零  
    memmove(eng->in_buf,eng->in_buf + ENGINE_HOP_SIZE,ENGINE_HOP_SIZE * sizeof(float));//后半段挪到前半段    
    for (int i = 0; i < ENGINE_HOP_SIZE; i++){
        eng->in_buf[ENGINE_HOP_SIZE + i] = engine_apply_hpf(eng, (float)in_pcm[i] / 32768.0f, ENGINE_HPF_R) ;
    }//新来的片段存在后半段
    for (int i = 0; i < ENGINE_FRAME_SIZE; i++) {
        eng->fft_in[i] = eng->in_buf[i] * eng->win[i];
    }//加窗补零

    kiss_fftr(eng->fft_cfg,eng->fft_in,eng->freq_out);

    engine_apply_wiener_filter(eng);

    kiss_fftri(eng->ifft_cfg, eng->freq_out, eng->time_out);

    for (int i = 0; i < ENGINE_FRAME_SIZE; i++){
        eng->ola_buf[i] += eng->time_out[i] * (1.0f / ENGINE_FFT_SIZE) * eng->win[i];
    }//KissFFT 逆变换不会自动除以N：做完正变换再逆变换，幅度会放大 512倍，所以从 kiss_fftri 出来后，必须手动乘以 1.0f / 512.0f。
    engine_apply_agc(eng);

    for (int i = 0; i < ENGINE_HOP_SIZE; i++){
        float val = eng->ola_buf[i] * eng->agc_gain;
        if (val > 1.0f) val = 1.0f;
        if (val < -1.0f) val = -1.0f;
        out_pcm[i] = (int16_t)roundf(val * 32767.0f);
    }
    memmove(eng->ola_buf, eng->ola_buf + ENGINE_HOP_SIZE,ENGINE_HOP_SIZE * sizeof(float));
    memset(eng->ola_buf + ENGINE_HOP_SIZE, 0, ENGINE_HOP_SIZE * sizeof(float));
    
    eng->frame_count++;
}