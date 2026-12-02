cmake_minimum_required(VERSION 3.10)
project(RealtimeDenoise LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 开启高严格度警告 + ASan 内存检测（只要数组越界或内存泄漏，运行立刻报错抓出来！）
add_compile_options(-Wall -Wextra -O2 -fsanitize=address,undefined -g)
add_link_options(-fsanitize=address,undefined)

add_executable(denoise_cli
    src/main.cpp
    src/audio_engine.cpp
    third_party/kissfft/kiss_fft.c
    third_party/kissfft/kiss_fftr.c
)

target_include_directories(denoise_cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/kissfft
)