#pragma once
#include <jni.h>
#include <cstdint>
#include <vector>
#include <atomic>
#include <mutex>
#include <cmath>

namespace fitness {

    constexpr int LANDMARK_COUNT = 33;

    struct Landmark3D {
        float x, y, z, visibility;
    };

    struct PoseFrame {
        uint32_t frameIndex;
        int64_t timestampNs;
        Landmark3D landmarks[LANDMARK_COUNT];
    };

    struct DeviationReport {
        float jointAngles[14];
        float deviationScores[14];
        float overallScore;
        int errorJointMask;
        char errorMessage[256];
    };

    struct ActionCycleState {
        int phase;
        int cycleCount;
        float phaseProgress;
    };

    struct DtwCompareResult {
        float totalDistance;
        std::vector<std::pair<int,int>> warpPath;
        std::vector<float> frameDeviations;
    };

} // namespace fitness

#ifdef __cplusplus
extern "C" {
#endif

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeInit(
        JNIEnv* env, jobject thiz, jstring actionType);

JNIEXPORT jbyteArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeProcessFrame(
        JNIEnv* env, jobject thiz, jlong handle,
        jfloatArray landmarks, jfloatArray visibilities, jlong timestampNs);

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeGetCycleState(
        JNIEnv* env, jobject thiz, jlong handle);

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeComputeDtw(
        JNIEnv* env, jobject thiz,
        jfloatArray framesA, jint lenA,
        jfloatArray framesB, jint lenB,
        jfloatArray calibParamsA, jfloatArray calibParamsB);

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeInterpolateOccluded(
        JNIEnv* env, jobject thiz, jlong handle,
        jfloatArray landmarks, jfloatArray visibilities);

JNIEXPORT void JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeDestroy(
        JNIEnv* env, jobject thiz, jlong handle);

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_examples_poselandmarker_native_FitnessEngine_nativeGetDeviceScore(
        JNIEnv* env, jobject thiz);

#ifdef __cplusplus
}
#endif