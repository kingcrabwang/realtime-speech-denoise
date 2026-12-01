#include "audio_engine.h"

void engine_init(AudioEngine* eng){
    eng->frame_count = 0;
}

void engine_process_frame(AudioEngine* eng, const int16_t* in_pcm, int16_t* out_pcm){
    for(int i = 0; i<ENGINE_HOP_SIZE; i++){
        out_pcm[i] = in_pcm[i];
    }
    eng->frame_count++;
}