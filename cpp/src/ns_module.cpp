#include "ns_module.h"
#include "rnnoise_weights.h"
#include <math.h>

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void ns_process_wiener(NsState* ns, kiss_fft_cpx* freq_out, uint64_t frame_count){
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
        px[k] = freq_out[k].i * freq_out[k].i + freq_out[k].r * freq_out[k].r;
        px_sum += px[k];
        noise_sum += ns->noise_psd[k];
    }
    
    if(frame_count <= 5){
        for (int k = 0; k < ENGINE_NUM_BINS; k++){
            freq_out[k].r *= 0.10f;
            freq_out[k].i *= 0.10f;
            if (frame_count >= 1){
                ns->noise_psd[k] += px[k];
                ns->prev_px[k] = px[k];
                if (frame_count == 5){
                    ns->noise_psd[k] /= 5.0f;           
                }
            }  
        }
        return;//前5帧不参与降噪
    }
    snr_ratio = (float)(px_sum / ENGINE_NUM_BINS) / (noise_sum / ENGINE_NUM_BINS+ 1e-10f);

    for (int k = 0; k < ENGINE_NUM_BINS; k++){

        if(snr_ratio < 2.0f){
            ns->noise_psd[k] = 0.95f * ns->noise_psd[k] + 0.05f * px[k];
        }
        px_smooth = 0.5f * ns->prev_px[k] + 0.5f * px[k];//对功率谱平滑
        gain_raw = (px_smooth - alpha * ns->noise_psd[k]) / (px_smooth + 1e-10f);
        if (gain_raw < gain_min) gain_raw = gain_min;
        ns->prev_px[k] = px[k];
        gain = 0.7f * ns->prev_gain[k] + 0.3f * gain_raw;
        ns->prev_gain[k] = gain;
        freq_out[k].i *= gain;
        freq_out[k].r *= gain;
    } 

}


static void ns_process_mcra_dd(NsState* ns, kiss_fft_cpx* freq_out, uint64_t frame_count){
    float px[ENGINE_NUM_BINS];
    float gamma = 0.0f;
    float xi = 0.0f;
    float s_pre = 0.0f;
    float ratio;
    const float gain_min = 0.10f;
    float gain;
    if (frame_count == 0) {
        for (int k = 0; k < ENGINE_NUM_BINS; k++) {
            freq_out[k].r *= 0.10f;
            freq_out[k].i *= 0.10f;
        }
        return;
    }

    for (int k = 0; k < ENGINE_NUM_BINS; k++){
        px[k] = freq_out[k].i * freq_out[k].i + freq_out[k].r * freq_out[k].r;
        if (frame_count == 1){
            ns->s_pow[k] = px[k];
            ns->s_min[k] = px[k];
            ns->noise_psd[k] = px[k];
            ns->prev_px[k] = px[k];
            ns->prev_gain[k] = 0.10f;
        }
        else{
            ns->s_pow[k] = 0.8f * ns->s_pow[k] + 0.2f * px[k];
            if (ns->s_pow[k] < ns->s_min[k]){
                ns->s_min[k] = 0.7f * ns->s_min[k] + 0.3f * ns->s_pow[k];
            }
            else {
                ns->s_min[k] *= 1.003f;
            }
            ratio = ns->s_pow[k] / (ns->s_min[k] + 1e-10f);

            if(ratio < 2.0f){
                ns->noise_psd[k] = 0.90f * ns->noise_psd[k] + 0.10f * px[k];
            }
        }

        
        gamma = px[k] / (ns->noise_psd[k] + 1e-10f);
        s_pre = ns->prev_gain[k] * ns->prev_gain[k] *  ns->prev_px[k];
        if((gamma - 1.0f) > 0.0f){
            xi =  0.85f * s_pre /  (ns->noise_psd[k] + 1e-10f) + 0.15f * (gamma - 1.0f);
        }
        else{
            xi = 0.85f * s_pre /  (ns->noise_psd[k] + 1e-10);
        }
        gain = xi / (1.0f + xi);
        if (gain < gain_min) 
            gain = gain_min;
        ns->prev_px[k] = px[k];
        ns->prev_gain[k] = gain;
        freq_out[k].i *= gain;
        freq_out[k].r *= gain;
    } 

}

static void ns_process_rnnoise(NsState* ns, kiss_fft_cpx* freq_out, uint64_t frame_count){
    float px[ENGINE_NUM_BINS];
    float E[RNNOISE_NUM_BANDS];
    float feats[RNNOISE_INPUT_DIM];
    float x[RNNOISE_HIDDEN_DIM];
    float gi[3* RNNOISE_HIDDEN_DIM];
    float gh[3* RNNOISE_HIDDEN_DIM];
    float g_band[RNNOISE_NUM_BANDS];
    float log_norm;
    float delta;

    // 1. 计算 257 个频点功率谱
    for (int k = 0; k < ENGINE_NUM_BINS; k++){
        px[k] = freq_out[k].i * freq_out[k].i + freq_out[k].r * freq_out[k].r; 
    }

    // 2. Bark 打包 (257 -> 20) + 提取 40 维特征 (20 对数能量 + 20 一阶差分)
    //    口诀：算 20 个输出 E[b]，所以 b 在外、k 在内；第 0 帧不能提前 return，delta 置 0 并存下 prev_log
    for (int b = 0; b < RNNOISE_NUM_BANDS; b++){
        E[b] = 0.0f;
        for(int k = 0; k < ENGINE_NUM_BINS; k++){
            E[b] += RNNOISE_BARK_FB[b][k] * px[k];
        }
        log_norm = (log10f(E[b] + 1e-8f) + 3.0f) / 3.0f;
        if (frame_count == 0) {
            delta = 0.0f;
        } else {
            delta = log_norm - ns->rnnoise_prev_log[b];
        }
        ns->rnnoise_prev_log[b] = log_norm;
        feats[b] = log_norm;
        feats[b + RNNOISE_NUM_BANDS] = delta;
    }

    // 3. 输入全连接层 fc_in (40 -> 64) + tanhf 激活
    for (int i = 0; i < RNNOISE_HIDDEN_DIM; i++){
        float sum = RNNOISE_FC_IN_B[i];
        for (int j = 0; j < RNNOISE_INPUT_DIM; j++){
            sum += RNNOISE_FC_IN_W[i][j] * feats[j];
        }
        x[i] = tanhf(sum);
    }

    // 4. GRU 门控计算 (先用旧记忆 h 算完 192 维 gi/gh，再在外部循环原地更新 h)
    //    PyTorch nn.GRU 门顺序固定为 [r, z, n]，且 n = tanh(gi_n + r * gh_n), h = (1 - z) * n + z * h
    for (int i = 0; i < 3* RNNOISE_HIDDEN_DIM; i++){
        float sum_i = RNNOISE_GRU_B_IH[i];
        float sum_h = RNNOISE_GRU_B_HH[i];
        for (int j = 0; j < RNNOISE_HIDDEN_DIM; j++) {
            sum_i += RNNOISE_GRU_W_IH[i][j] * x[j];
            sum_h += RNNOISE_GRU_W_HH[i][j] * ns->rnnoise_h[j];
        }
        gi[i] = sum_i;
        gh[i] = sum_h;
    }
    const int H = RNNOISE_HIDDEN_DIM;
    for (int i = 0; i < H; i++) {
        float r = sigmoid_f(gi[i]         + gh[i]);
        float z = sigmoid_f(gi[H + i]     + gh[H + i]);
        float n = tanhf    (gi[2 * H + i] + r * gh[2 * H + i]);
        ns->rnnoise_h[i] = (1.0f - z) * n + z * ns->rnnoise_h[i];
    }

    // 5a. 输出层 fc_out (64 -> 20) + Sigmoid，加 0.05 最小增益兜底
    for (int b = 0; b < RNNOISE_NUM_BANDS; b++){
        float sum = RNNOISE_FC_OUT_B[b];
        for (int j = 0; j < RNNOISE_HIDDEN_DIM; j++){
            sum += RNNOISE_FC_OUT_W[b][j] * ns->rnnoise_h[j];
        }
        g_band[b] =  sigmoid_f(sum);
        if (g_band[b] < 0.05f) g_band[b] = 0.05f;
    }

    // 5b. 插值铺回 257 频点并施加增益 (算 257 个 g_bin，所以 k 在外、b 在内，即 fb.T @ g_band)
    for (int k = 0; k < ENGINE_NUM_BINS; k++) {
        float g_bin = 0.0f;
        for (int b = 0; b < RNNOISE_NUM_BANDS; b++)
            g_bin += RNNOISE_BARK_FB[b][k] * g_band[b];
        freq_out[k].r *= g_bin;
        freq_out[k].i *= g_bin;
    }
}

void ns_init(NsState* ns, NsMethod method) {
    memset(ns, 0, sizeof(NsState));
    ns->method = method;
    for (int k = 0; k < ENGINE_NUM_BINS; k++) {
        ns->prev_gain[k] = 0.10f;
    }
}

void ns_process(NsState* ns, kiss_fft_cpx* freq_out, uint64_t frame_count) {
    if (ns->method == NS_METHOD_MCRA_DD) {
        ns_process_mcra_dd(ns, freq_out, frame_count);
    } 
    else if (ns->method == NS_METHOD_WIENER)
    {
        ns_process_wiener(ns, freq_out, frame_count);
    }
    else
    {
        ns_process_rnnoise(ns, freq_out, frame_count);
    }

}