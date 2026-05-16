#pragma once
#include "fitness_engine.h"
#include <string>
#include <array>
#include <deque>
#include <cmath>

namespace fitness {

// 计算三点之间的夹角（弧度）
    inline float angleBetween(const Landmark3D& a, const Landmark3D& b, const Landmark3D& c) {
        float bax = a.x - b.x, bay = a.y - b.y, baz = a.z - b.z;
        float bcx = c.x - b.x, bcy = c.y - b.y, bcz = c.z - b.z;
        float dot = bax*bcx + bay*bcy + baz*bcz;
        float lenBA = sqrtf(bax*bax + bay*bay + baz*baz);
        float lenBC = sqrtf(bcx*bcx + bcy*bcy + bcz*bcz);
        if (lenBA < 1e-6f || lenBC < 1e-6f) return 0.f;
        float cosA = dot / (lenBA * lenBC);
        cosA = fmaxf(-1.f, fminf(1.f, cosA));
        return acosf(cosA) * 180.f / 3.14159265f;
    }

// 防抖缓冲（N帧连续触发才输出错误）
    class DebounceBuffer {
        std::deque<bool> buf;
        int window;
    public:
        explicit DebounceBuffer(int w = 3) : window(w) {}
        bool update(bool triggered) {
            buf.push_back(triggered);
            if ((int)buf.size() > window) buf.pop_front();
            if ((int)buf.size() < window) return false;
            for (bool v : buf) if (!v) return false;
            return true;
        }
    };

    class PoseAnalyzer {
        std::string actionType;
        static constexpr int DEBOUNCE_FRAMES = 3;
        DebounceBuffer debounce[14]; // 每关节独立防抖

    public:
        explicit PoseAnalyzer(const char* action) : actionType(action) {}

        void analyze(const PoseFrame& frame, DeviationReport& report) {
            const auto* lm = frame.landmarks;
            report.overallScore = 1.0f;
            report.errorJointMask = 0;
            report.errorMessage[0] = '\0';

            // 计算核心关节角度：肘/膝/髋/肩
            // 左肘: 肩11-肘13-腕15
            report.jointAngles[0] = angleBetween(lm[11], lm[13], lm[15]);
            // 右肘: 肩12-肘14-腕16
            report.jointAngles[1] = angleBetween(lm[12], lm[14], lm[16]);
            // 左膝: 髋23-膝25-踝27
            report.jointAngles[2] = angleBetween(lm[23], lm[25], lm[27]);
            // 右膝: 髋24-膝26-踝28
            report.jointAngles[3] = angleBetween(lm[24], lm[26], lm[28]);
            // 左髋: 肩11-髋23-膝25
            report.jointAngles[4] = angleBetween(lm[11], lm[23], lm[25]);
            // 右髋: 肩12-髋24-膝26
            report.jointAngles[5] = angleBetween(lm[12], lm[24], lm[26]);
            // 左肩: 肘13-肩11-髋23
            report.jointAngles[6] = angleBetween(lm[13], lm[11], lm[23]);
            // 右肩: 肘14-肩12-髋24
            report.jointAngles[7] = angleBetween(lm[14], lm[12], lm[24]);
            // 脊柱倾斜: 肩中点-髋中点-膝中点（近似）
            Landmark3D shoulderMid = {(lm[11].x+lm[12].x)/2, (lm[11].y+lm[12].y)/2,
                                      (lm[11].z+lm[12].z)/2, 1.f};
            Landmark3D hipMid = {(lm[23].x+lm[24].x)/2, (lm[23].y+lm[24].y)/2,
                                 (lm[23].z+lm[24].z)/2, 1.f};
            Landmark3D kneeMid = {(lm[25].x+lm[26].x)/2, (lm[25].y+lm[26].y)/2,
                                  (lm[25].z+lm[26].z)/2, 1.f};
            report.jointAngles[8] = angleBetween(shoulderMid, hipMid, kneeMid);
            // 其余关节初始化为0
            for (int i = 9; i < 14; i++) report.jointAngles[i] = 0.f;

            // 动作类型特定约束检查
            evaluateConstraints(actionType, frame, report);

            // 综合评分
            float totalDev = 0.f;
            for (int i = 0; i < 14; i++) totalDev += report.deviationScores[i];
            report.overallScore = fmaxf(0.f, 1.f - totalDev / 14.f);
        }

    private:
        void evaluateConstraints(const std::string& action, const PoseFrame& frame,
                                 DeviationReport& report) {
            // 深蹲约束
            if (action == "squat") {
                // 膝盖不超过脚尖
                float kneeDevL = fmaxf(0.f, frame.landmarks[25].x - frame.landmarks[27].x) * 2.f;
                float kneeDevR = fmaxf(0.f, frame.landmarks[24].x - frame.landmarks[28].x) * 2.f;
                // 膝关节角度应在60-170度范围内
                float kneeAngleDevL = angleDeviation(report.jointAngles[2], 60.f, 170.f);
                float kneeAngleDevR = angleDeviation(report.jointAngles[3], 60.f, 170.f);
                // 背部挺直：脊柱角度接近180
                float spineDeviation = angleDeviation(report.jointAngles[8], 160.f, 180.f);

                report.deviationScores[2] = fminf(1.f, kneeDevL + kneeAngleDevL);
                report.deviationScores[3] = fminf(1.f, kneeDevR + kneeAngleDevR);
                report.deviationScores[8] = spineDeviation;

                bool kneeErr = debounce[2].update(report.deviationScores[2] > 0.3f) ||
                               debounce[3].update(report.deviationScores[3] > 0.3f);
                bool spineErr = debounce[8].update(spineDeviation > 0.3f);

                if (kneeErr) { report.errorJointMask |= (1<<2)|(1<<3); }
                if (spineErr) { report.errorJointMask |= (1<<8); }

                buildErrorMessage(report, kneeErr, spineErr);
            }
                // 俯卧撑约束
            else if (action == "pushup") {
                float elbowDevL = angleDeviation(report.jointAngles[0], 80.f, 160.f);
                float elbowDevR = angleDeviation(report.jointAngles[1], 80.f, 160.f);
                float spineDeviation = angleDeviation(report.jointAngles[8], 165.f, 180.f);

                report.deviationScores[0] = elbowDevL;
                report.deviationScores[1] = elbowDevR;
                report.deviationScores[8] = spineDeviation;

                bool elbowErr = debounce[0].update(elbowDevL > 0.3f) ||
                                debounce[1].update(elbowDevR > 0.3f);
                bool spineErr = debounce[8].update(spineDeviation > 0.3f);

                if (elbowErr) report.errorJointMask |= (1<<0)|(1<<1);
                if (spineErr) report.errorJointMask |= (1<<8);

                buildErrorMessage(report, elbowErr, spineErr);
            }
                // 通用模式：仅计算偏差不做特定约束提示
            else {
                for (int i = 0; i < 9; i++) {
                    report.deviationScores[i] = 0.f;
                }
            }
        }

        // 角度偏差归一化：在[minA,maxA]内为0，超出则线性增长
        static float angleDeviation(float angle, float minA, float maxA) {
            if (angle >= minA && angle <= maxA) return 0.f;
            float dev = (angle < minA) ? (minA - angle) : (angle - maxA);
            return fminf(1.f, dev / 30.f);
        }

        static void buildErrorMessage(DeviationReport& report, bool jointErr, bool spineErr) {
            if (jointErr && spineErr) {
                strncpy(report.errorMessage, "注意关节角度和背部姿势", 255);
            } else if (jointErr) {
                strncpy(report.errorMessage, "注意关节角度", 255);
            } else if (spineErr) {
                strncpy(report.errorMessage, "请挺直背部", 255);
            }
        }
    };

} // namespace fitness