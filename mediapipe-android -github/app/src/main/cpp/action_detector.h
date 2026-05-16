#pragma once
#include "fitness_engine.h"
#include <deque>
#include <string>
#include <cmath>

namespace fitness {

    constexpr int CYCLE_HISTORY = 30;

    class ActionDetector {
        std::string actionType;
        std::deque<float> keyMetricHistory; // 关键指标历史（如膝关节角度）
        ActionCycleState state{};
        float lastPeakValue = -1e9f;
        float lastValleyValue = 1e9f;
        bool inAscent = false;

    public:
        explicit ActionDetector(const char* action) : actionType(action) {
            state = {0, 0, 0.f};
        }

        void update(const PoseFrame& frame) {
            float metric = extractKeyMetric(frame);
            keyMetricHistory.push_back(metric);
            if ((int)keyMetricHistory.size() > CYCLE_HISTORY)
                keyMetricHistory.pop_front();

            detectCycle(metric);
        }

        ActionCycleState getState() const { return state; }

    private:
        float extractKeyMetric(const PoseFrame& frame) {
            const auto* lm = frame.landmarks;
            if (actionType == "squat" || actionType == "lunge") {
                // 使用左膝角度作为主要指标
                float bax = lm[23].x - lm[25].x, bay = lm[23].y - lm[25].y, baz = lm[23].z - lm[25].z;
                float bcx = lm[27].x - lm[25].x, bcy = lm[27].y - lm[25].y, bcz = lm[27].z - lm[25].z;
                float dot = bax*bcx + bay*bcy + baz*bcz;
                float la = sqrtf(bax*bax+bay*bay+baz*baz);
                float lc = sqrtf(bcx*bcx+bcy*bcy+bcz*bcz);
                if (la < 1e-6f || lc < 1e-6f) return 180.f;
                float cosA = fmaxf(-1.f, fminf(1.f, dot/(la*lc)));
                return acosf(cosA) * 180.f / 3.14159265f;
            } else if (actionType == "pushup") {
                // 肘关节角度
                float bax = lm[11].x - lm[13].x, bay = lm[11].y - lm[13].y, baz = lm[11].z - lm[13].z;
                float bcx = lm[15].x - lm[13].x, bcy = lm[15].y - lm[13].y, bcz = lm[15].z - lm[13].z;
                float dot = bax*bcx + bay*bcy + baz*bcz;
                float la = sqrtf(bax*bax+bay*bay+baz*baz);
                float lc = sqrtf(bcx*bcx+bcy*bcy+bcz*bcz);
                if (la < 1e-6f || lc < 1e-6f) return 180.f;
                float cosA = fmaxf(-1.f, fminf(1.f, dot/(la*lc)));
                return acosf(cosA) * 180.f / 3.14159265f;
            }
            // 默认：髋高度
            return (lm[23].y + lm[24].y) / 2.f;
        }

        void detectCycle(float metric) {
            if (keyMetricHistory.size() < 5) return;

            // 简单峰谷检测识别动作周期
            // 向心：指标下降（膝角减小=下蹲）
            // 离心：指标上升（膝角增大=起立）
            float smoothed = 0.f;
            int n = (int)keyMetricHistory.size();
            for (float v : keyMetricHistory) smoothed += v;
            smoothed /= n;

            if (!inAscent && metric < smoothed - 10.f) {
                // 进入下降相（向心）
                inAscent = false;
                state.phase = 1; // 向心
                float range = lastPeakValue - lastValleyValue;
                if (range > 1e-6f)
                    state.phaseProgress = fminf(1.f, (lastPeakValue - metric) / range);
            } else if (!inAscent && metric > smoothed + 10.f) {
                // 谷底，进入上升相（离心）
                inAscent = true;
                lastValleyValue = metric;
                state.phase = 2; // 离心
                state.phaseProgress = 0.f;
            } else if (inAscent) {
                // 峰顶
                if (metric < smoothed && lastPeakValue < 0.f) {
                    lastPeakValue = metric;
                    state.cycleCount++;
                    state.phase = 3; // 顶峰/复位
                    state.phaseProgress = 1.f;
                    inAscent = false;
                } else {
                    float range = lastPeakValue - lastValleyValue;
                    if (range > 1e-6f)
                        state.phaseProgress = fminf(1.f, (metric - lastValleyValue) / range);
                }
            }
        }
    };

} // namespace fitness