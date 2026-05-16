#pragma once
#include "fitness_engine.h"
#include <array>
#include <deque>
#include <cstring>

namespace fitness {

    constexpr float OCCLUSION_THRESHOLD = 0.5f;
    constexpr int HISTORY_LEN = 10;

// 简单一阶卡尔曼滤波器（每个坐标轴独立）
    struct KalmanFilter1D {
        float x = 0.f, p = 1.f;
        float q = 0.01f; // 过程噪声
        float r = 0.1f;  // 测量噪声

        float update(float measurement) {
            // 预测
            p += q;
            // 更新
            float k = p / (p + r);
            x += k * (measurement - x);
            p = (1.f - k) * p;
            return x;
        }

        float predict() { return x; }
    };

    class JointFilter {
        // 历史帧缓存（用于插值）
        std::deque<PoseFrame> history;
        // 每个关键点每个坐标的卡尔曼滤波器
        KalmanFilter1D kfX[LANDMARK_COUNT];
        KalmanFilter1D kfY[LANDMARK_COUNT];
        KalmanFilter1D kfZ[LANDMARK_COUNT];

    public:
        void update(PoseFrame& frame) {
            for (int i = 0; i < LANDMARK_COUNT; i++) {
                if (frame.landmarks[i].visibility >= OCCLUSION_THRESHOLD) {
                    // 可见关键点：卡尔曼滤波平滑
                    frame.landmarks[i].x = kfX[i].update(frame.landmarks[i].x);
                    frame.landmarks[i].y = kfY[i].update(frame.landmarks[i].y);
                    frame.landmarks[i].z = kfZ[i].update(frame.landmarks[i].z);
                } else {
                    // 遮挡关键点：使用卡尔曼预测值
                    frame.landmarks[i].x = kfX[i].predict();
                    frame.landmarks[i].y = kfY[i].predict();
                    frame.landmarks[i].z = kfZ[i].predict();
                }
            }
            history.push_back(frame);
            if ((int)history.size() > HISTORY_LEN) history.pop_front();
        }

        // 对外部传入的坐标数组做遮挡插值（供JNI调用）
        void interpolateOccluded(float* lmData, const float* visData, float threshold) {
            if (history.empty()) return;
            const PoseFrame& prev = history.back();
            for (int i = 0; i < LANDMARK_COUNT; i++) {
                if (visData[i] < threshold) {
                    // 用上一帧已滤波值填充
                    lmData[i*3 + 0] = prev.landmarks[i].x;
                    lmData[i*3 + 1] = prev.landmarks[i].y;
                    lmData[i*3 + 2] = prev.landmarks[i].z;
                }
            }
        }
    };

} // namespace fitness