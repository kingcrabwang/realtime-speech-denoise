#include "ns_module.h"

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
    } else {
        ns_process_wiener(ns, freq_out, frame_count);
    }
}