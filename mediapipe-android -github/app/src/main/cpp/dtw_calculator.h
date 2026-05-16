#pragma once
#include "fitness_engine.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

namespace fitness {

    constexpr int FRAME_FLOATS = LANDMARK_COUNT * 4;
    constexpr int DTW_WINDOW = 20; // Sakoe-Chiba约束窗口

    class DtwCalculator {
    public:
        // 人体比例归一化：以髋部中心为原点，以肩-髋距离为尺度单位
        void normalize(float* frames, int len, const float* calibParams) {
            // calibParams: [hipX, hipY, hipZ, scale]
            float hipX = calibParams[0], hipY = calibParams[1];
            float hipZ = calibParams[2], scale = calibParams[3];
            if (scale < 1e-6f) return;

            for (int f = 0; f < len; f++) {
                float* frame = frames + f * FRAME_FLOATS;
                for (int i = 0; i < LANDMARK_COUNT; i++) {
                    frame[i*4 + 0] = (frame[i*4 + 0] - hipX) / scale;
                    frame[i*4 + 1] = (frame[i*4 + 1] - hipY) / scale;
                    frame[i*4 + 2] = (frame[i*4 + 2] - hipZ) / scale;
                    // visibility保持不变
                }
            }
        }

        DtwCompareResult compute(const float* framesA, int lenA,
                                 const float* framesB, int lenB) {
            DtwCompareResult result;

            // DTW矩阵（Sakoe-Chiba约束）
            int w = std::max(DTW_WINDOW, std::abs(lenA - lenB));
            std::vector<std::vector<float>> dtw(lenA, std::vector<float>(lenB, 1e9f));
            dtw[0][0] = frameDist(framesA, 0, framesB, 0);

            for (int i = 0; i < lenA; i++) {
                int jStart = std::max(0, i - w);
                int jEnd = std::min(lenB - 1, i + w);
                for (int j = jStart; j <= jEnd; j++) {
                    float cost = frameDist(framesA, i, framesB, j);
                    float prev = 1e9f;
                    if (i > 0 && j > 0)          prev = std::min(prev, dtw[i-1][j-1]);
                    if (i > 0 && j >= jStart)     prev = std::min(prev, dtw[i-1][j]);
                    if (i >= 0 && j > 0)          prev = std::min(prev, dtw[i][j-1]);
                    dtw[i][j] = cost + (prev < 1e8f ? prev : 0.f);
                }
            }

            result.totalDistance = dtw[lenA-1][lenB-1];

            // 回溯最优路径
            result.warpPath.clear();
            int i = lenA - 1, j = lenB - 1;
            while (i > 0 || j > 0) {
                result.warpPath.emplace_back(i, j);
                if (i == 0) { j--; }
                else if (j == 0) { i--; }
                else {
                    float diag = dtw[i-1][j-1];
                    float up   = dtw[i-1][j];
                    float left = dtw[i][j-1];
                    if (diag <= up && diag <= left) { i--; j--; }
                    else if (up <= left) { i--; }
                    else { j--; }
                }
            }
            result.warpPath.emplace_back(0, 0);
            std::reverse(result.warpPath.begin(), result.warpPath.end());

            // 计算每帧偏差
            result.frameDeviations.resize(lenA, 0.f);
            for (auto& [ia, ib] : result.warpPath) {
                result.frameDeviations[ia] = std::max(result.frameDeviations[ia],
                                                      frameDist(framesA, ia, framesB, ib));
            }

            return result;
        }

    private:
        // 帧间距离：核心关节加权欧氏距离（仅用可见性高的关键点）
        static float frameDist(const float* framesA, int ia,
                               const float* framesB, int ib) {
            const float* a = framesA + ia * FRAME_FLOATS;
            const float* b = framesB + ib * FRAME_FLOATS;
            float dist = 0.f;
            float weight = 0.f;
            for (int i = 0; i < LANDMARK_COUNT; i++) {
                float vis = std::min(a[i*4+3], b[i*4+3]);
                if (vis < 0.3f) continue;
                float dx = a[i*4] - b[i*4];
                float dy = a[i*4+1] - b[i*4+1];
                float dz = a[i*4+2] - b[i*4+2];
                dist += vis * sqrtf(dx*dx + dy*dy + dz*dz);
                weight += vis;
            }
            return weight > 1e-6f ? dist / weight : 0.f;
        }
    };

} // namespace fitness