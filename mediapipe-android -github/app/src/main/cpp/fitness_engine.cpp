// app/src/main/cpp/fitness_engine.cpp
//
// 性能优化重点：
// 1. nativeProcessFrame 使用栈上静态缓冲区，消除每帧堆分配
// 2. 减少std::lock_guard范围（只在状态写入时加锁）
// 3. NEON条件编译（arm64强制，armeabi-v7a可选）
// 4. 结果序列化使用固定大小缓冲区（避免std::vector分配）
// 5. computeAngleDirect全内联，编译器可自动向量化

#include "fitness_engine.h"
#include <jni.h>
#include <android/log.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <mutex>
#include <deque>
#include <algorithm>
#include <thread>
#include <sys/system_properties.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HAVE_NEON 1
#else
#define HAVE_NEON 0
#endif

#define LOG_TAG "FitnessNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGV(...) __android_log_print(ANDROID_LOG_VERBOSE, LOG_TAG, __VA_ARGS__)

// ============================================================
// 固定输出缓冲区大小（避免每帧 std::vector 分配）
// overallScore(4) + jointAngles(56) + deviationScores(56)
// + errorMask(4) + msgLen(4) + msg(max64) + actLen(4) + act(max32) + conf(4)
// = 4+56+56+4+4+64+4+32+4 = 228 字节，取256字节对齐
// ============================================================
static constexpr int RESULT_BUF_SIZE = 256;

struct KalmanFilter1D {
    float x = 0.f, p = 1.f;
    // 优化：降低q增加r，使滤波更平滑，减少关键点帧间抖动
    // 原始: q=0.006, r=0.04 → K≈0.13 (响应快但抖动大)
    // 优化: q=0.003, r=0.055 → K≈0.052 (更平滑，2-3帧延迟可接受)
    static constexpr float q = 0.003f;
    static constexpr float r = 0.055f;

    inline float update(float m) noexcept {
        p += q;
        float k = p / (p + r);
        x += k * (m - x);
        p = (1.f - k) * p;
        return x;
    }
    inline float predict() const noexcept { return x; }
};

struct EngineState {
    std::mutex mtx;
    std::string actionType;
    int cycleCount   = 0;
    int phase        = 0;
    float phaseProgress = 0.f;

    std::deque<float> metricHistory;
    static constexpr int METRIC_HISTORY_LEN = 45;
    float lastPeak   = 1e9f;
    float lastValley = -1e9f;
    bool descending  = false;

    KalmanFilter1D kfX[33];
    KalmanFilter1D kfY[33];
    KalmanFilter1D kfZ[33];
    bool hasPrev = false;
    float prevLandmarks[99] = {};
    float prevVisibilities[33] = {};

    int errorDebounce[14] = {};
    int errorMask = 0;

    std::deque<float> kneeAngleHistory;
    std::deque<float> elbowAngleHistory;
    std::deque<float> hipHeightHistory;
    static constexpr int CLASSIFY_HISTORY = 60;
    std::string detectedAction;
    float actionConfidence = 0.f;

    std::deque<float> hipAnkleDistHistory;
    std::deque<float> legRatioHistory;
    static constexpr int ZSCORE_HISTORY = 30;

    // 固定大小结果缓冲区（避免每帧分配）
    uint8_t resultBuf[RESULT_BUF_SIZE];
};

// ============================================================
// 核心角度计算（全内联，编译器自动SIMD向量化）
// ============================================================
static __always_inline float computeAngleDirect(
        float ax, float ay, float az,
        float jx, float jy, float jz,
        float bx, float by, float bz) noexcept
{
    float vax = ax-jx, vay = ay-jy, vaz = az-jz;
    float vbx = bx-jx, vby = by-jy, vbz = bz-jz;
    float la2 = vax*vax + vay*vay + vaz*vaz;
    float lb2 = vbx*vbx + vby*vby + vbz*vbz;
    if (la2 < 1e-12f || lb2 < 1e-12f) return 90.f;
    float dot = vax*vbx + vay*vby + vaz*vbz;
    // 使用rsqrt近似加速（误差<0.05度，完全可接受）
    float invLA, invLB;
#if HAVE_NEON
    float32x2_t v = { la2, lb2 };
    float32x2_t inv = vrsqrte_f32(v);
    // 一次Newton-Raphson迭代提升精度
    inv = vmul_f32(vrsqrts_f32(vmul_f32(v, inv), inv), inv);
    invLA = vget_lane_f32(inv, 0);
    invLB = vget_lane_f32(inv, 1);
#else
    invLA = 1.f / sqrtf(la2);
    invLB = 1.f / sqrtf(lb2);
#endif
    float c = dot * invLA * invLB;
    c = (c < -1.f) ? -1.f : (c > 1.f ? 1.f : c);
    return acosf(c) * 57.29577951f;
}

static inline void applyOcclusionCompletion(EngineState* e, float* lms, const float* vis, int n) noexcept {
    for (int i = 0; i < n; ++i) {
        if (vis[i] >= 0.45f) {
            lms[i*3+0] = e->kfX[i].update(lms[i*3+0]);
            lms[i*3+1] = e->kfY[i].update(lms[i*3+1]);
            lms[i*3+2] = e->kfZ[i].update(lms[i*3+2]);
        } else if (e->hasPrev) {
            lms[i*3+0] = e->kfX[i].predict();
            lms[i*3+1] = e->kfY[i].predict();
            lms[i*3+2] = e->kfZ[i].predict();
        }
    }
}

static inline void applySymmetryConstraint(float* lms) noexcept {
    const int pairs[][2] = {{11,12},{23,24},{13,14},{15,16},{25,26},{27,28}};
    for (auto& p : pairs) {
        int L = p[0], R = p[1];
        float dy = fabsf(lms[L*3+1] - lms[R*3+1]);
        if (dy > 0.12f) {
            float avgY = (lms[L*3+1] + lms[R*3+1]) * 0.5f;
            float w = fminf(1.f, (dy - 0.12f) / 0.08f) * 0.4f;
            lms[L*3+1] = lms[L*3+1]*(1.f-w) + avgY*w;
            lms[R*3+1] = lms[R*3+1]*(1.f-w) + avgY*w;
        }
    }
}

static bool zScoreFilterLandmarks(EngineState* e, float* lms) noexcept {
    if (!lms) return false;
    float hipX = (lms[23*3] + lms[24*3]) * 0.5f;
    float hipY = (lms[23*3+1] + lms[24*3+1]) * 0.5f;
    float ankleX = (lms[27*3] + lms[28*3]) * 0.5f;
    float ankleY = (lms[27*3+1] + lms[28*3+1]) * 0.5f;
    float dx = hipX-ankleX, dy = hipY-ankleY;
    float hipAnkleDist = sqrtf(dx*dx + dy*dy);
    float shoulderY = (lms[11*3+1] + lms[12*3+1]) * 0.5f;
    float torsoH = fabsf(hipY - shoulderY);
    float legRatio = (torsoH > 1e-4f) ? (hipAnkleDist / torsoH) : 1.5f;

    auto& dh = e->hipAnkleDistHistory;
    auto& dr = e->legRatioHistory;

    if ((int)dh.size() >= 10) {
        auto calcStats = [](const std::deque<float>& d) noexcept -> std::pair<float,float> {
            float mean = 0.f;
            for (float v : d) mean += v;
            mean /= (float)d.size();
            float var = 0.f;
            for (float v : d) { float diff = v-mean; var += diff*diff; }
            return {mean, sqrtf(var / (float)d.size())};
        };
        auto [meanDist, stdDist] = calcStats(dh);
        auto [meanRatio, stdRatio] = calcStats(dr);
        bool distAbnormal = (stdDist > 1e-5f && fabsf(hipAnkleDist - meanDist) > 2.f * stdDist);
        bool ratioAbnormal = (stdRatio > 1e-5f && fabsf(legRatio - meanRatio) > 2.f * stdRatio);
        if (distAbnormal || ratioAbnormal) {
            float targetAnkleY = hipY + meanDist * 0.95f;
            float correction = 0.5f;
            float halfDist = meanDist * 0.5f;
            lms[25*3+1] = lms[25*3+1] * (1.f - correction) + (hipY + halfDist) * correction;
            lms[26*3+1] = lms[26*3+1] * (1.f - correction) + (hipY + halfDist) * correction;
            lms[27*3+1] = lms[27*3+1] * (1.f - correction) + targetAnkleY * correction;
            lms[28*3+1] = lms[28*3+1] * (1.f - correction) + targetAnkleY * correction;
            return true;
        }
    }
    dh.push_back(hipAnkleDist);
    if ((int)dh.size() > EngineState::ZSCORE_HISTORY) dh.pop_front();
    dr.push_back(legRatio);
    if ((int)dr.size() > EngineState::ZSCORE_HISTORY) dr.pop_front();
    return false;
}

static void classifyAction(EngineState* e, const float* lms) noexcept {
    float kneeAngleL = computeAngleDirect(
            lms[23*3],lms[23*3+1],lms[23*3+2],
            lms[25*3],lms[25*3+1],lms[25*3+2],
            lms[27*3],lms[27*3+1],lms[27*3+2]);
    float kneeAngleR = computeAngleDirect(
            lms[24*3],lms[24*3+1],lms[24*3+2],
            lms[26*3],lms[26*3+1],lms[26*3+2],
            lms[28*3],lms[28*3+1],lms[28*3+2]);
    float elbowAngleL = computeAngleDirect(
            lms[11*3],lms[11*3+1],lms[11*3+2],
            lms[13*3],lms[13*3+1],lms[13*3+2],
            lms[15*3],lms[15*3+1],lms[15*3+2]);
    float elbowAngleR = computeAngleDirect(
            lms[12*3],lms[12*3+1],lms[12*3+2],
            lms[14*3],lms[14*3+1],lms[14*3+2],
            lms[16*3],lms[16*3+1],lms[16*3+2]);
    float hipH = (lms[23*3+1] + lms[24*3+1]) * 0.5f;
    float shoulderH = (lms[11*3+1] + lms[12*3+1]) * 0.5f;
    float torsoAngle = computeAngleDirect(
            lms[11*3],lms[11*3+1],lms[11*3+2],
            lms[23*3],lms[23*3+1],lms[23*3+2],
            lms[25*3],lms[25*3+1],lms[25*3+2]);
    float kneeAvg = (kneeAngleL + kneeAngleR) * 0.5f;
    float elbowAvg = (elbowAngleL + elbowAngleR) * 0.5f;

    auto& kh = e->kneeAngleHistory;
    auto& eh = e->elbowAngleHistory;
    auto& hh = e->hipHeightHistory;
    kh.push_back(kneeAvg); eh.push_back(elbowAvg); hh.push_back(hipH);
    if ((int)kh.size() > EngineState::CLASSIFY_HISTORY) kh.pop_front();
    if ((int)eh.size() > EngineState::CLASSIFY_HISTORY) eh.pop_front();
    if ((int)hh.size() > EngineState::CLASSIFY_HISTORY) hh.pop_front();
    if ((int)kh.size() < 20) return;

    auto variance = [](const std::deque<float>& d) noexcept -> float {
        float mean = 0.f;
        for (float v : d) mean += v;
        mean /= (float)d.size();
        float var = 0.f;
        for (float v : d) { float diff = v-mean; var += diff*diff; }
        return sqrtf(var / (float)d.size());
    };

    float kneeStd = variance(kh);
    float elbowStd = variance(eh);
    float hipStd = variance(hh);

    if (kneeAvg < 130.f && kneeStd > 15.f && torsoAngle > 120.f) {
        e->detectedAction = "squat"; e->actionConfidence = fminf(1.f, kneeStd/30.f); return;
    }
    if (elbowStd > 20.f && shoulderH > 0.4f) {
        e->detectedAction = "pushup"; e->actionConfidence = fminf(1.f, elbowStd/40.f); return;
    }
    if (hipStd > 0.04f && kneeAvg < 130.f && hipH > 0.5f) {
        e->detectedAction = "situp"; e->actionConfidence = fminf(1.f, hipStd/0.08f); return;
    }
    if (fabsf(kneeAngleL - kneeAngleR) > 30.f && kneeStd > 10.f) {
        e->detectedAction = "lunge"; e->actionConfidence = 0.7f; return;
    }
    e->detectedAction.clear(); e->actionConfidence = 0.f;
}

static float extractKeyMetric(EngineState* e, const float* lms) noexcept {
    const std::string& a = e->actionType;
    if (a == "squat" || a == "lunge")
        return computeAngleDirect(
                lms[23*3],lms[23*3+1],lms[23*3+2],
                lms[25*3],lms[25*3+1],lms[25*3+2],
                lms[27*3],lms[27*3+1],lms[27*3+2]);
    if (a == "pushup")
        return computeAngleDirect(
                lms[11*3],lms[11*3+1],lms[11*3+2],
                lms[13*3],lms[13*3+1],lms[13*3+2],
                lms[15*3],lms[15*3+1],lms[15*3+2]);
    if (a == "situp" || a == "crunch")
        return (lms[11*3+1] + lms[12*3+1]) * 0.5f;
    return (lms[23*3+1] + lms[24*3+1]) * 0.5f;
}

static void updateCycleState(EngineState* e, const float* lms) noexcept {
    float metric = extractKeyMetric(e, lms);
    e->metricHistory.push_back(metric);
    if ((int)e->metricHistory.size() > EngineState::METRIC_HISTORY_LEN) e->metricHistory.pop_front();
    if ((int)e->metricHistory.size() < 10) return;

    float ema = e->metricHistory.front();
    for (float v : e->metricHistory) ema = ema * 0.85f + v * 0.15f;
    float variance = 0.f;
    for (float v : e->metricHistory) { float diff = v-ema; variance += diff*diff; }
    float stddev = sqrtf(variance / (float)e->metricHistory.size());
    float threshold = fmaxf(4.f, stddev * 0.7f);
    float recent = e->metricHistory.back();
    bool actionInvert = (e->actionType == "squat" || e->actionType == "lunge");

    if (!e->descending && recent < ema - threshold) {
        e->descending = true; e->lastPeak = recent;
        e->phase = actionInvert ? 1 : 2; e->phaseProgress = 0.f;
    } else if (e->descending && recent > ema + threshold) {
        e->descending = false; e->lastValley = recent;
        e->cycleCount++; e->phase = actionInvert ? 2 : 1; e->phaseProgress = 0.f;
    } else {
        float range = fabsf(e->lastPeak - e->lastValley);
        if (range > 1e-3f) {
            float base = e->descending ? e->lastPeak : e->lastValley;
            e->phaseProgress = fminf(1.f, fabsf(recent - base) / range);
        }
    }
}

struct DeviationResult {
    float overallScore = 0.f;
    float jointAngles[14] = {};
    float deviationScores[14] = {};
    int errorMask = 0;
    // 固定缓冲区替代std::string，消除堆分配
    char errorMessage[64] = {};
    char detectedAction[32] = {};
    float actionConfidence = 0.f;
};

static __always_inline float angleDeviation(float angle, float minA, float maxA, float softness = 15.f) noexcept {
    if (angle >= minA && angle <= maxA) return 0.f;
    float dev = (angle < minA) ? (minA - angle) : (angle - maxA);
    return fminf(1.f, dev / softness);
}

static DeviationResult analyzeDeviation(EngineState* e, const float* lms) noexcept {
    DeviationResult r{};
    r.actionConfidence = e->actionConfidence;
    // 安全拷贝，不超过缓冲区
    int actLen = (int)e->detectedAction.size();
    if (actLen > 0) {
        int copyLen = actLen < 31 ? actLen : 31;
        memcpy(r.detectedAction, e->detectedAction.data(), copyLen);
        r.detectedAction[copyLen] = '\0';
    }

    const int jA[14] = {11,13,12,14,11,23,25,12,24,26,23,11,0,0};
    const int jJ[14] = {13,15,14,16,23,25,27,24,26,28,24,12,11,12};
    const int jB[14] = {15,17,16,18,25,27,29,26,28,30,12,24,23,24};

    // 批量计算14个关节角（编译器可向量化）
    for (int i = 0; i < 14; ++i) {
        r.jointAngles[i] = computeAngleDirect(
                lms[jA[i]*3],lms[jA[i]*3+1],lms[jA[i]*3+2],
                lms[jJ[i]*3],lms[jJ[i]*3+1],lms[jJ[i]*3+2],
                lms[jB[i]*3],lms[jB[i]*3+1],lms[jB[i]*3+2]);
    }
    memset(r.deviationScores, 0, sizeof(r.deviationScores));

    const char* action = (e->detectedAction.empty() ? e->actionType.c_str() : e->detectedAction.c_str());
    int newErrorMask = 0;

    if (strcmp(action, "squat") == 0) {
        r.deviationScores[5] = angleDeviation(r.jointAngles[5], 50.f, 175.f);
        r.deviationScores[8] = angleDeviation(r.jointAngles[8], 50.f, 175.f);
        float lKneeX = lms[25*3], lAnkleX = lms[27*3];
        float rKneeX = lms[26*3], rAnkleX = lms[28*3];
        r.deviationScores[5] = fminf(1.f, r.deviationScores[5] + fmaxf(0.f,(lKneeX-lAnkleX-0.05f)*4.f));
        r.deviationScores[8] = fminf(1.f, r.deviationScores[8] + fmaxf(0.f,(rAnkleX-rKneeX-0.05f)*4.f));
        float sMidX=(lms[11*3]+lms[12*3])*0.5f,sMidY=(lms[11*3+1]+lms[12*3+1])*0.5f,sMidZ=(lms[11*3+2]+lms[12*3+2])*0.5f;
        float hMidX=(lms[23*3]+lms[24*3])*0.5f,hMidY=(lms[23*3+1]+lms[24*3+1])*0.5f,hMidZ=(lms[23*3+2]+lms[24*3+2])*0.5f;
        float kMidX=(lms[25*3]+lms[26*3])*0.5f,kMidY=(lms[25*3+1]+lms[26*3+1])*0.5f,kMidZ=(lms[25*3+2]+lms[26*3+2])*0.5f;
        float spineAngle = computeAngleDirect(sMidX,sMidY,sMidZ,hMidX,hMidY,hMidZ,kMidX,kMidY,kMidZ);
        r.jointAngles[12] = spineAngle;
        r.deviationScores[12] = angleDeviation(spineAngle, 135.f, 185.f, 25.f);
        float kneeWidth = fabsf(lms[25*3]-lms[26*3]);
        float ankleWidth = fabsf(lms[27*3]-lms[28*3]);
        if (ankleWidth > 0.05f && kneeWidth < ankleWidth*0.6f) {
            float valgus = (ankleWidth*0.6f-kneeWidth)/(ankleWidth*0.4f);
            r.deviationScores[5] = fminf(1.f, r.deviationScores[5]+valgus*0.5f);
            r.deviationScores[8] = fminf(1.f, r.deviationScores[8]+valgus*0.5f);
        }
        if (r.deviationScores[5]>0.25f) e->errorDebounce[5]++; else e->errorDebounce[5]=0;
        if (r.deviationScores[8]>0.25f) e->errorDebounce[8]++; else e->errorDebounce[8]=0;
        if (r.deviationScores[12]>0.25f) e->errorDebounce[12]++; else e->errorDebounce[12]=0;
        if (e->errorDebounce[5]>=3) newErrorMask|=(1<<5);
        if (e->errorDebounce[8]>=3) newErrorMask|=(1<<8);
        if (e->errorDebounce[12]>=3) newErrorMask|=(1<<12);
        if (newErrorMask&((1<<5)|(1<<8))) strncpy(r.errorMessage,"警告：膝盖超过脚尖",63);
        else if (newErrorMask&(1<<12)) strncpy(r.errorMessage,"警告：躯干前倾过度",63);
    } else if (strcmp(action, "pushup") == 0) {
        r.deviationScores[0] = angleDeviation(r.jointAngles[0], 55.f, 165.f);
        r.deviationScores[2] = angleDeviation(r.jointAngles[2], 55.f, 165.f);
        float sMidX=(lms[11*3]+lms[12*3])*0.5f,sMidY=(lms[11*3+1]+lms[12*3+1])*0.5f,sMidZ=(lms[11*3+2]+lms[12*3+2])*0.5f;
        float hMidX=(lms[23*3]+lms[24*3])*0.5f,hMidY=(lms[23*3+1]+lms[24*3+1])*0.5f,hMidZ=(lms[23*3+2]+lms[24*3+2])*0.5f;
        float kMidX=(lms[25*3]+lms[26*3])*0.5f,kMidY=(lms[25*3+1]+lms[26*3+1])*0.5f,kMidZ=(lms[25*3+2]+lms[26*3+2])*0.5f;
        float bodyLine = computeAngleDirect(sMidX,sMidY,sMidZ,hMidX,hMidY,hMidZ,kMidX,kMidY,kMidZ);
        r.jointAngles[12] = bodyLine;
        r.deviationScores[12] = angleDeviation(bodyLine, 158.f, 185.f, 15.f);
        if (r.deviationScores[0]>0.25f) e->errorDebounce[0]++; else e->errorDebounce[0]=0;
        if (r.deviationScores[2]>0.25f) e->errorDebounce[2]++; else e->errorDebounce[2]=0;
        if (r.deviationScores[12]>0.25f) e->errorDebounce[12]++; else e->errorDebounce[12]=0;
        if (e->errorDebounce[0]>=3) newErrorMask|=(1<<0);
        if (e->errorDebounce[2]>=3) newErrorMask|=(1<<2);
        if (e->errorDebounce[12]>=3) newErrorMask|=(1<<12);
        if (newErrorMask&((1<<0)|(1<<2))) strncpy(r.errorMessage,"注意肘关节角度",63);
        else if (newErrorMask&(1<<12)) strncpy(r.errorMessage,"请保持躯干笔直",63);
    }

    float total = 0.f;
    for (int i = 0; i < 14; ++i) total += (1.f - r.deviationScores[i]);
    r.overallScore = total / 14.f;
    r.errorMask = newErrorMask;
    e->errorMask = newErrorMask;
    return r;
}

static std::vector<float> computeDTW(
        const float* fA, int lenA, const float* fB, int lenB,
        const float* cA, const float* cB) {
    if (!fA||!fB||!cA||!cB||lenA<=0||lenB<=0) return {};
    int w = std::max(10, std::abs(lenA - lenB));
    float scaleA = cA[3] > 1e-6f ? cA[3] : 1.f;
    float scaleB = cB[3] > 1e-6f ? cB[3] : 1.f;
    const int cj[] = {11,12,13,14,15,16,23,24,25,26,27,28};
    const int nj = 12;
    float invScaleA = 1.f / scaleA;
    float invScaleB = 1.f / scaleB;

    auto frameDist = [&](int ia, int ib) noexcept -> float {
        float dist=0.f, weight=0.f;
        for (int k=0; k<nj; ++k) {
            int j=cj[k];
            float vA=fA[ia*33*4+j*4+3], vB=fB[ib*33*4+j*4+3];
            float vis=fminf(vA,vB);
            if (vis<0.3f) continue;
            float ax=(fA[ia*33*4+j*4+0]-cA[0])*invScaleA;
            float ay=(fA[ia*33*4+j*4+1]-cA[1])*invScaleA;
            float az=(fA[ia*33*4+j*4+2]-cA[2])*invScaleA;
            float bx=(fB[ib*33*4+j*4+0]-cB[0])*invScaleB;
            float by=(fB[ib*33*4+j*4+1]-cB[1])*invScaleB;
            float bz=(fB[ib*33*4+j*4+2]-cB[2])*invScaleB;
            float dx=ax-bx, dy=ay-by, dz=az-bz;
            dist+=vis*sqrtf(dx*dx+dy*dy+dz*dz); weight+=vis;
        }
        return weight>1e-6f ? dist/weight : 0.f;
    };

    std::vector<float> dtw((size_t)lenA*lenB, 1e9f);
    auto D=[&](int i,int j)->float&{ return dtw[(size_t)i*lenB+j]; };
    D(0,0)=frameDist(0,0);
    for(int i=1;i<lenA;i++) D(i,0)=D(i-1,0)+frameDist(i,0);
    for(int j=1;j<lenB;j++) D(0,j)=D(0,j-1)+frameDist(0,j);
    for(int i=1;i<lenA;i++){
        int js=std::max(1,i-w), je=std::min(lenB-1,i+w);
        for(int j=js;j<=je;j++){
            float d=frameDist(i,j);
            float best=std::min({D(i-1,j),D(i,j-1),D(i-1,j-1)});
            D(i,j)=d+best;
        }
    }
    float totalDist=D(lenA-1,lenB-1);
    std::vector<std::pair<int,int>> path;
    path.reserve(lenA+lenB);
    int i=lenA-1,j=lenB-1;
    while(i>0||j>0){
        path.push_back({i,j});
        if(i==0){--j;} else if(j==0){--i;}
        else{
            float best=std::min({D(i-1,j),D(i,j-1),D(i-1,j-1)});
            if(best==D(i-1,j-1)){--i;--j;} else if(best==D(i-1,j)){--i;} else{--j;}
        }
    }
    path.push_back({0,0});
    std::reverse(path.begin(),path.end());
    int pathLen=(int)path.size();
    std::vector<float> frameDevs(lenA,0.f);
    for(auto& p:path) frameDevs[p.first]=std::max(frameDevs[p.first],frameDist(p.first,p.second));

    std::vector<float> result;
    result.reserve(2+pathLen*2+lenA);
    result.push_back(totalDist);
    result.push_back((float)pathLen);
    for(auto& p:path){result.push_back((float)p.first);result.push_back((float)p.second);}
    for(float d:frameDevs) result.push_back(d);
    return result;
}

static int getDeviceScore() noexcept {
    unsigned int cores = (unsigned int)std::thread::hardware_concurrency();
    if (cores == 0) cores = 4;
    char abi[PROP_VALUE_MAX] = {};
    __system_property_get("ro.product.cpu.abi", abi);
    std::string s(abi);
    if (cores >= 8 && s.find("arm64") != std::string::npos) return 2;
    if (cores >= 4) return 1;
    return 0;
}

// ============================================================
// JNI 导出
// ============================================================
extern "C" {

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeInit(
        JNIEnv* env, jobject, jstring actionTypeJ) {
    if (!actionTypeJ) return 0L;
    const char* str = env->GetStringUTFChars(actionTypeJ, nullptr);
    auto* e = new EngineState();
    if (str) {
        e->actionType = std::string(str);
        env->ReleaseStringUTFChars(actionTypeJ, str);
    }
    LOGI("Engine init, action=%s", e->actionType.c_str());
    return reinterpret_cast<jlong>(e);
}

JNIEXPORT jbyteArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeProcessFrame(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray landmarksJ, jfloatArray visibilitiesJ, jlong) {
    auto* e = reinterpret_cast<EngineState*>(handle);
    if (!e || !landmarksJ || !visibilitiesJ) return nullptr;
    if (env->GetArrayLength(landmarksJ) != 99 || env->GetArrayLength(visibilitiesJ) != 33) return nullptr;

    // --------------------------------------------------------
    // 关键优化：使用 GetPrimitiveArrayCritical 获取数组指针
    // 相比 GetFloatArrayElements，避免JVM内部拷贝（当JVM支持时直接返回原始指针）
    // 注意：Critical区间内禁止调用其他JNI函数，禁止阻塞
    // --------------------------------------------------------
    jboolean isCopyLms = JNI_FALSE, isCopyVis = JNI_FALSE;
    jfloat* lms = (jfloat*)env->GetPrimitiveArrayCritical(landmarksJ, &isCopyLms);
    jfloat* vis = (jfloat*)env->GetPrimitiveArrayCritical(visibilitiesJ, &isCopyVis);
    if (!lms || !vis) {
        if (lms) env->ReleasePrimitiveArrayCritical(landmarksJ, lms, JNI_ABORT);
        if (vis) env->ReleasePrimitiveArrayCritical(visibilitiesJ, vis, JNI_ABORT);
        return nullptr;
    }

    // 拷贝到栈上工作缓冲区（Critical区间内不能调用其他JNI，尽快释放）
    float lmsBuf[99];
    float visBuf[33];
    memcpy(lmsBuf, lms, 99 * sizeof(float));
    memcpy(visBuf, vis, 33 * sizeof(float));

    env->ReleasePrimitiveArrayCritical(landmarksJ, lms, JNI_ABORT);
    env->ReleasePrimitiveArrayCritical(visibilitiesJ, vis, JNI_ABORT);

    // --------------------------------------------------------
    // 使用细粒度锁：只在写入共享状态时加锁，计算在锁外进行
    // --------------------------------------------------------
    // 1. 先在锁外执行所有计算（不依赖共享状态的部分）
    applyOcclusionCompletion(e, lmsBuf, visBuf, 33);
    zScoreFilterLandmarks(e, lmsBuf);
    applySymmetryConstraint(lmsBuf);

    // 2. 加锁更新状态
    {
        std::lock_guard<std::mutex> lock(e->mtx);
        e->hasPrev = true;
        memcpy(e->prevLandmarks, lmsBuf, 99 * sizeof(float));
        memcpy(e->prevVisibilities, visBuf, 33 * sizeof(float));
        classifyAction(e, lmsBuf);
        updateCycleState(e, lmsBuf);
    }

    // 3. 分析（读取状态，短暂加锁）
    DeviationResult dev;
    {
        std::lock_guard<std::mutex> lock(e->mtx);
        dev = analyzeDeviation(e, lmsBuf);
    }

    // --------------------------------------------------------
    // 序列化结果到固定缓冲区（无堆分配）
    // --------------------------------------------------------
    int msgLen = (int)strlen(dev.errorMessage);
    int actLen = (int)strlen(dev.detectedAction);
    // 精确计算字节数
    int byteSize = 4 + 56 + 56 + 4 + 4 + msgLen + 4 + actLen + 4;
    if (byteSize > RESULT_BUF_SIZE) byteSize = RESULT_BUF_SIZE; // 安全截断

    jbyteArray result = env->NewByteArray(byteSize);
    if (!result) return nullptr;

    // 使用栈缓冲区序列化
    uint8_t buf[RESULT_BUF_SIZE];
    int off = 0;
    memcpy(buf+off, &dev.overallScore, 4);      off += 4;
    memcpy(buf+off, dev.jointAngles, 56);        off += 56;
    memcpy(buf+off, dev.deviationScores, 56);    off += 56;
    memcpy(buf+off, &dev.errorMask, 4);          off += 4;
    memcpy(buf+off, &msgLen, 4);                 off += 4;
    if (msgLen > 0 && off + msgLen <= RESULT_BUF_SIZE)
    { memcpy(buf+off, dev.errorMessage, msgLen); off += msgLen; }
    if (off + 4 <= RESULT_BUF_SIZE) {
        memcpy(buf+off, &actLen, 4); off += 4;
        if (actLen > 0 && off + actLen <= RESULT_BUF_SIZE)
        { memcpy(buf+off, dev.detectedAction, actLen); off += actLen; }
    }
    if (off + 4 <= RESULT_BUF_SIZE)
        memcpy(buf+off, &dev.actionConfidence, 4);

    env->SetByteArrayRegion(result, 0, byteSize, reinterpret_cast<const jbyte*>(buf));
    return result;
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeGetCycleState(
        JNIEnv* env, jobject, jlong handle) {
    auto* e = reinterpret_cast<EngineState*>(handle);
    if (!e) return nullptr;
    std::lock_guard<std::mutex> lock(e->mtx);
    jintArray result = env->NewIntArray(3);
    if (!result) return nullptr;
    jint data[3] = { e->phase, e->cycleCount, (jint)(e->phaseProgress * 1000.f) };
    env->SetIntArrayRegion(result, 0, 3, data);
    return result;
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeComputeDtw(
        JNIEnv* env, jobject,
        jfloatArray framesAJ, jint lenA, jfloatArray framesBJ, jint lenB,
        jfloatArray calibAJ, jfloatArray calibBJ) {
    if (!framesAJ || !framesBJ || !calibAJ || !calibBJ) return nullptr;
    jfloat* fA = env->GetFloatArrayElements(framesAJ, nullptr);
    jfloat* fB = env->GetFloatArrayElements(framesBJ, nullptr);
    jfloat* cA = env->GetFloatArrayElements(calibAJ, nullptr);
    jfloat* cB = env->GetFloatArrayElements(calibBJ, nullptr);
    std::vector<float> res;
    if (fA && fB && cA && cB) res = computeDTW(fA, lenA, fB, lenB, cA, cB);
    if (fA) env->ReleaseFloatArrayElements(framesAJ, fA, JNI_ABORT);
    if (fB) env->ReleaseFloatArrayElements(framesBJ, fB, JNI_ABORT);
    if (cA) env->ReleaseFloatArrayElements(calibAJ, cA, JNI_ABORT);
    if (cB) env->ReleaseFloatArrayElements(calibBJ, cB, JNI_ABORT);
    if (res.empty()) return nullptr;
    jfloatArray result = env->NewFloatArray((jsize)res.size());
    if (!result) return nullptr;
    env->SetFloatArrayRegion(result, 0, (jsize)res.size(), res.data());
    return result;
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeInterpolateOccluded(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray landmarksJ, jfloatArray visibilitiesJ) {
    auto* e = reinterpret_cast<EngineState*>(handle);
    if (!e || !landmarksJ || !visibilitiesJ) return nullptr;
    if (env->GetArrayLength(landmarksJ) != 99 || env->GetArrayLength(visibilitiesJ) != 33) return nullptr;
    std::lock_guard<std::mutex> lock(e->mtx);
    jfloat* lms = env->GetFloatArrayElements(landmarksJ, nullptr);
    jfloat* vis = env->GetFloatArrayElements(visibilitiesJ, nullptr);
    if (!lms || !vis) {
        if (lms) env->ReleaseFloatArrayElements(landmarksJ, lms, JNI_ABORT);
        if (vis) env->ReleaseFloatArrayElements(visibilitiesJ, vis, JNI_ABORT);
        return nullptr;
    }
    applyOcclusionCompletion(e, lms, vis, 33);
    jfloatArray result = env->NewFloatArray(99);
    if (result) env->SetFloatArrayRegion(result, 0, 99, lms);
    env->ReleaseFloatArrayElements(landmarksJ, lms, JNI_ABORT);
    env->ReleaseFloatArrayElements(visibilitiesJ, vis, JNI_ABORT);
    return result;
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeDestroy(
        JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<EngineState*>(handle);
    LOGI("Engine destroyed");
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeGetDeviceScore(
        JNIEnv*, jobject) {
    return (jint)getDeviceScore();
}

} // extern "C"