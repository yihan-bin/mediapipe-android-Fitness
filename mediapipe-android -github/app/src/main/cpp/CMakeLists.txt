cmake_minimum_required(VERSION 3.22.1)
project(fitness_native)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 通用激进优化
set(COMMON_FLAGS
        -O3
        -ffast-math
        -funroll-loops
        -finline-functions
        -fomit-frame-pointer
        -fexceptions
        -frtti
        -DANDROID
        -DNDEBUG
        -fvisibility=hidden
        -fvisibility-inlines-hidden
        -fno-stack-protector
        -fmerge-all-constants
        -fno-semantic-interposition
)

add_library(
        fitness_native
        SHARED
        fitness_engine.cpp
        fitness_native.cpp
        action_detector.cpp
        dtw_calculator.cpp
        pose_analyzer.cpp
)

find_library(log-lib log)
find_library(android-lib android)

target_include_directories(
        fitness_native
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# arm64-v8a：高通 Cortex-A76+/天玑 Cortex-A78+ 通用最佳基线
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(fitness_native PRIVATE
            ${COMMON_FLAGS}
            -march=armv8-a+simd+crypto+crc
            -mtune=cortex-a76
            -flto=thin
            -fno-plt
    )

    target_link_options(fitness_native PRIVATE
            -flto=thin
            -Wl,--gc-sections
            -Wl,--strip-all
            -Wl,--exclude-libs,ALL
            -Wl,-z,max-page-size=16384
    )

    target_compile_definitions(fitness_native PRIVATE
            ENABLE_HEXAGON_DSP=1
            ENABLE_NNAPI=1
            ENABLE_OPENCL=1
            HAVE_NEON=1
    )

elseif(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(fitness_native PRIVATE
            ${COMMON_FLAGS}
            -march=armv7-a
            -mfpu=neon-vfpv4
            -mfloat-abi=softfp
            -fno-plt
    )

    target_compile_definitions(fitness_native PRIVATE HAVE_NEON=1)

elseif(ANDROID_ABI STREQUAL "x86_64")
    target_compile_options(fitness_native PRIVATE
            ${COMMON_FLAGS}
            -mavx2
            -mfma
    )

elseif(ANDROID_ABI STREQUAL "x86")
    target_compile_options(fitness_native PRIVATE
            ${COMMON_FLAGS}
            -msse4.2
    )

else()
    target_compile_options(fitness_native PRIVATE ${COMMON_FLAGS})
endif()

target_link_libraries(
        fitness_native
        ${log-lib}
        ${android-lib}
)