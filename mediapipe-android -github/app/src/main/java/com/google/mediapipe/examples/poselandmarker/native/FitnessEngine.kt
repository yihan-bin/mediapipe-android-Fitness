package com.google.mediapipe.examples.poselandmarker.native

import android.util.Log
import com.google.mediapipe.examples.poselandmarker.data.db.TrainingSessionEntity
import com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto
import java.nio.ByteBuffer
import java.nio.ByteOrder

object FitnessEngine {

    private const val TAG = "FitnessEngine"

    init {
        try {
            System.loadLibrary("fitness_native")
        } catch (e: UnsatisfiedLinkError) {
            Log.e(TAG, "Native library load failed: ${e.message}")
        }
    }

    // 注意：external fun 不能使用 @JvmStatic，这是编译报错的根因
    external fun nativeInit(actionType: String): Long

    external fun nativeProcessFrame(
        handle: Long,
        landmarks: FloatArray,
        visibilities: FloatArray,
        timestampNs: Long
    ): ByteArray?

    external fun nativeGetCycleState(handle: Long): IntArray?

    external fun nativeComputeDtw(
        framesA: FloatArray, lenA: Int,
        framesB: FloatArray, lenB: Int,
        calibParamsA: FloatArray,
        calibParamsB: FloatArray
    ): FloatArray?

    external fun nativeInterpolateOccluded(
        handle: Long,
        landmarks: FloatArray,
        visibilities: FloatArray
    ): FloatArray?

    external fun nativeDestroy(handle: Long)

    external fun nativeGetDeviceScore(): Int

    // ==================== 数据类 ====================

    data class DeviationReport(
        val overallScore: Float,
        val jointAngles: FloatArray,
        val deviationScores: FloatArray,
        val errorJointMask: Int,
        val errorMessage: String,
        val detectedAction: String = "",
        val actionConfidence: Float = 0f
    )

    data class CycleState(
        val phase: Int,
        val cycleCount: Int,
        val phaseProgress: Float
    )

    data class DtwResult(
        val totalDistance: Float,
        val warpPath: List<Pair<Int, Int>>,
        val frameDeviations: FloatArray
    )

    // ==================== 解析函数 ====================

    fun parseDeviationReport(raw: ByteArray?): DeviationReport? {
        if (raw == null || raw.size < 132) return null
        return try {
            val buf = ByteBuffer.wrap(raw).order(ByteOrder.nativeOrder())
            val score = buf.float
            val angles = FloatArray(14) { buf.float }
            val devs = FloatArray(14) { buf.float }
            val mask = buf.int
            val msgLen = buf.int.coerceAtLeast(0)
            val msg = if (msgLen > 0 && buf.remaining() >= msgLen) {
                val bytes = ByteArray(msgLen); buf.get(bytes); String(bytes, Charsets.UTF_8)
            } else ""
            val detectedAction = if (buf.remaining() >= 4) {
                val actLen = buf.int.coerceAtLeast(0)
                if (actLen > 0 && buf.remaining() >= actLen) {
                    val bytes = ByteArray(actLen); buf.get(bytes); String(bytes, Charsets.UTF_8)
                } else ""
            } else ""
            val conf = if (buf.remaining() >= 4) buf.float else 0f
            DeviationReport(score, angles, devs, mask, msg, detectedAction, conf)
        } catch (e: Exception) {
            Log.e(TAG, "parseDeviationReport failed: ${e.message}")
            null
        }
    }

    fun parseCycleState(raw: IntArray?): CycleState? {
        if (raw == null || raw.size < 3) return null
        return CycleState(raw[0], raw[1], raw[2] / 1000f)
    }

    fun parseDtwResult(raw: FloatArray?, lenA: Int): DtwResult? {
        if (raw == null || raw.size < 2) return null
        return try {
            val totalDist = raw[0]
            val pathLen = raw[1].toInt().coerceAtLeast(0)
            val expectedMinSize = 2 + pathLen * 2
            if (raw.size < expectedMinSize) return null
            val path = List(pathLen) {
                Pair(raw[2 + it * 2].toInt(), raw[2 + it * 2 + 1].toInt())
            }
            val devOffset = 2 + pathLen * 2
            val devCount = minOf(lenA, raw.size - devOffset).coerceAtLeast(0)
            val devs = FloatArray(lenA) { i -> if (i < devCount) raw[devOffset + i] else 0f }
            DtwResult(totalDist, path, devs)
        } catch (e: Exception) {
            Log.e(TAG, "parseDtwResult failed: ${e.message}")
            null
        }
    }

    // ==================== 工具函数 ====================

    fun landmarksToFloatArrays(
        poseLandmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>
    ): Pair<FloatArray, FloatArray> {
        val count = minOf(33, poseLandmarks.size)
        val coords = FloatArray(99)
        val vis = FloatArray(33)
        for (i in 0 until count) {
            val lm = poseLandmarks[i]
            coords[i * 3]     = lm.x()
            coords[i * 3 + 1] = lm.y()
            coords[i * 3 + 2] = lm.z()
            vis[i] = lm.visibility().orElse(0f)
        }
        return Pair(coords, vis)
    }

    fun flattenFrames(frames: List<PoseFrameProto.PoseFrame>): FloatArray {
        val out = FloatArray(frames.size * 33 * 4)
        var cursor = 0
        frames.forEach { frame ->
            for (i in 0 until 33) {
                val lm = if (i < frame.landmarksCount) frame.getLandmarks(i) else null
                out[cursor++] = lm?.x ?: 0f
                out[cursor++] = lm?.y ?: 0f
                out[cursor++] = lm?.z ?: 0f
                out[cursor++] = lm?.visibility ?: 0f
            }
        }
        return out
    }

    fun sessionCalib(session: TrainingSessionEntity): FloatArray {
        return floatArrayOf(
            session.hipCenterX, session.hipCenterY, session.hipCenterZ,
            if (session.bodyScale <= 0f) 1f else session.bodyScale
        )
    }

    fun actionDisplayName(engineAction: String): String {
        return when (engineAction) {
            "squat"  -> "深蹲"
            "pushup" -> "俯卧撑"
            "situp"  -> "仰卧起坐"
            "lunge"  -> "弓步蹲"
            "crunch" -> "卷腹"
            else     -> "通用动作"
        }
    }
}