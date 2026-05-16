package com.google.mediapipe.examples.poselandmarker

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Process
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import com.google.mediapipe.examples.poselandmarker.util.BitmapPool
import com.google.mediapipe.examples.poselandmarker.util.ImageProxyConverter
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class PoseLandmarkerHelper(
    var minPoseDetectionConfidence: Float = DEFAULT_POSE_DETECTION_CONFIDENCE,
    var minPoseTrackingConfidence: Float = DEFAULT_POSE_TRACKING_CONFIDENCE,
    var minPosePresenceConfidence: Float = DEFAULT_POSE_PRESENCE_CONFIDENCE,
    var currentModel: Int = MODEL_POSE_LANDMARKER_LITE,
    var currentDelegate: Int = DELEGATE_GPU,
    var numPoses: Int = 1,
    var inputResolutionMode: Int = RESOLUTION_720P,
    var runningMode: RunningMode = RunningMode.LIVE_STREAM,
    val context: Context,
    val listener: LandmarkerListener? = null
) {
    val poseLandmarkerHelperListener: LandmarkerListener? get() = listener

    @Volatile private var poseLandmarker: PoseLandmarker? = null
    private val helperLock = Any()
    @Volatile private var isDestroying = false

    private val inFlight = AtomicBoolean(false)
    private val lastTimestampMs = AtomicLong(0L)
    private val bitmapPool = BitmapPool(maxPerSize = 12)

    private var fpsFrameCount = 0
    private var fpsStartMs = SystemClock.elapsedRealtime()
    @Volatile private var lastReportedFps: Float = 0f
    private var firstFrameLogged = false

    // 轻量级帧元数据，仅记录计时和尺寸，无Bitmap引用
    @Volatile private var pendingInferStartNs: Long = 0L
    @Volatile private var pendingInputWidth: Int = 0
    @Volatile private var pendingInputHeight: Int = 0
    @Volatile private var pendingRotation: Int = 0
    // 独立持有Bitmap引用以便回调时释放
    @Volatile private var pendingBitmap: Bitmap? = null

    init {
        setupPoseLandmarker()
    }

    fun isClose(): Boolean = poseLandmarker == null

    fun getActualDelegate(): String =
        if (currentDelegate == DELEGATE_GPU) "GPU" else "CPU+XNNPACK"

    fun setupPoseLandmarker() {
        synchronized(helperLock) {
            try {
                val baseOptionBuilder = BaseOptions.builder()
                when (currentDelegate) {
                    DELEGATE_CPU -> baseOptionBuilder.setDelegate(Delegate.CPU)
                    DELEGATE_GPU -> baseOptionBuilder.setDelegate(Delegate.GPU)
                }
                val modelName = modelAssetName()
                baseOptionBuilder.setModelAssetPath(modelName)

                if (runningMode == RunningMode.LIVE_STREAM && listener == null) {
                    throw IllegalStateException(
                        "listener must be set when runningMode is LIVE_STREAM."
                    )
                }

                val baseOptions = baseOptionBuilder.build()
                val optionsBuilder = PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setMinPoseDetectionConfidence(minPoseDetectionConfidence)
                    .setMinTrackingConfidence(minPoseTrackingConfidence)
                    .setMinPosePresenceConfidence(minPosePresenceConfidence)
                    .setNumPoses(numPoses.coerceIn(1, 4))
                    .setRunningMode(runningMode)

                if (runningMode == RunningMode.LIVE_STREAM) {
                    optionsBuilder
                        .setResultListener(this::returnLivestreamResult)
                        .setErrorListener(this::returnLivestreamError)
                }

                poseLandmarker = PoseLandmarker.createFromOptions(context, optionsBuilder.build())
                isDestroying = false

                Log.i(TAG, "═══ PoseLandmarker Initialized ═══")
                Log.i(TAG, "  model      : $modelName")
                Log.i(TAG, "  delegate   : ${getActualDelegate()}")
                Log.i(TAG, "  num_poses  : $numPoses")
                Log.i(TAG, "  running    : $runningMode")
                Log.i(TAG, "  resolution : ${resolutionLabel()}")
                Log.i(TAG, "═══════════════════════════════════")
            } catch (e: IllegalStateException) {
                listener?.onError("Pose Landmarker failed to initialize")
                Log.e(TAG, "MediaPipe failed: ${e.message}", e)
            } catch (e: RuntimeException) {
                listener?.onError("Pose Landmarker GPU init failed", GPU_ERROR)
                Log.e(TAG, "GPU init error: ${e.message}", e)
            }
        }
    }

    fun clearPoseLandmarker() {
        isDestroying = true
        // 等待 inflight 帧完成（最多200ms）
        var waited = 0
        while (inFlight.get() && waited < 10) {
            try { Thread.sleep(20) } catch (_: InterruptedException) {}
            waited++
        }
        synchronized(helperLock) {
            try { poseLandmarker?.close() } catch (t: Throwable) {
                Log.w(TAG, "close error", t)
            }
            poseLandmarker = null
            pendingBitmap?.let { bitmapPool.release(it) }
            pendingBitmap = null
            bitmapPool.clear()
            inFlight.set(false)
            lastTimestampMs.set(0L)
        }
    }

    private fun modelAssetName(): String = when (currentModel) {
        MODEL_POSE_LANDMARKER_FULL -> "pose_landmarker_full.task"
        MODEL_POSE_LANDMARKER_LITE -> "pose_landmarker_lite.task"
        MODEL_POSE_LANDMARKER_HEAVY -> "pose_landmarker_heavy.task"
        else -> "pose_landmarker_lite.task"
    }

    private fun resolutionLabel(): String = when (inputResolutionMode) {
        RESOLUTION_480P -> "480P"
        RESOLUTION_720P -> "720P"
        else -> "1080P"
    }

    /**
     * 核心性能优化：
     * 1. Bitmap拷贝在锁外完成（节省3-5ms锁持有时间）
     * 2. 锁内仅做poseLandmarker null检查 + detectAsync调用（最小临界区）
     * 3. inFlight在returnLivestreamResult回调头部立即释放（减少GPU空闲等待）
     */
    fun detectLiveStream(imageProxy: ImageProxy, isFrontCamera: Boolean) {
        if (runningMode != RunningMode.LIVE_STREAM) {
            throw IllegalArgumentException("Not using RunningMode.LIVE_STREAM")
        }
        if (isDestroying) return
        if (!inFlight.compareAndSet(false, true)) return

        try {
            if (!firstFrameLogged) {
                try { Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY) } catch (_: Throwable) {}
                logFirstFrameDiagnostic(imageProxy)
                firstFrameLogged = true
            }

            val rotationDegrees = imageProxy.imageInfo.rotationDegrees

            // ★ 关键：Bitmap拷贝在锁外执行，不占用helperLock
            val rotatedBitmap = ImageProxyConverter.toRotatedBitmap(
                imageProxy = imageProxy,
                rotationDegrees = rotationDegrees,
                isFrontCamera = isFrontCamera,
                pool = bitmapPool
            )
            if (rotatedBitmap == null) {
                inFlight.set(false)
                return
            }

            val ts = ensureMonotonicTimestamp()
            val mpImage: MPImage = BitmapImageBuilder(rotatedBitmap).build()
            val inferStart = SystemClock.elapsedRealtimeNanos()

            // ★ 最小临界区：仅保护 detectAsync 调用
            synchronized(helperLock) {
                if (isDestroying) {
                    bitmapPool.release(rotatedBitmap)
                    inFlight.set(false)
                    return
                }
                val landmarker = poseLandmarker
                if (landmarker == null) {
                    bitmapPool.release(rotatedBitmap)
                    inFlight.set(false)
                    return
                }

                try {
                    landmarker.detectAsync(mpImage, ts)
                    // 记录元数据（回调时使用）
                    pendingBitmap = rotatedBitmap
                    pendingInferStartNs = inferStart
                    pendingInputWidth = mpImage.width
                    pendingInputHeight = mpImage.height
                    pendingRotation = rotationDegrees
                } catch (t: Throwable) {
                    Log.e(TAG, "detectAsync exception", t)
                    bitmapPool.release(rotatedBitmap)
                    inFlight.set(false)
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "detectLiveStream exception", t)
            inFlight.set(false)
        }
    }

    private fun ensureMonotonicTimestamp(): Long {
        var ts = SystemClock.uptimeMillis()
        val last = lastTimestampMs.get()
        if (ts <= last) ts = last + 1
        lastTimestampMs.set(ts)
        return ts
    }

    private fun returnLivestreamResult(result: PoseLandmarkerResult, input: MPImage) {
        // ★ 关键优化：立即释放inFlight，让下一帧尽快开始处理
        // （减少GPU空闲等待时间，提升有效帧率）
        val bitmap = pendingBitmap
        pendingBitmap = null
        val inferMs = (SystemClock.elapsedRealtimeNanos() - pendingInferStartNs) / 1_000_000L
        val w = pendingInputWidth
        val h = pendingInputHeight
        val rot = pendingRotation

        inFlight.set(false)  // ★ 尽早释放，允许下一帧开始bitmap拷贝

        // 以下操作与下一帧推理并行执行
        fpsFrameCount++
        val elapsed = SystemClock.elapsedRealtime() - fpsStartMs
        if (elapsed >= 1000L) {
            lastReportedFps = fpsFrameCount * 1000f / elapsed
            fpsFrameCount = 0
            fpsStartMs = SystemClock.elapsedRealtime()
            Log.i(TAG, "FPS=%.1f | size=%dx%d | rot=%d° | model=%s | delegate=%s | infer=%dms".format(
                lastReportedFps, w, h, rot, modelName(), getActualDelegate(), inferMs
            ))
        }

        listener?.onResults(
            ResultBundle(
                results = listOf(result),
                inferenceTime = inferMs,
                inputImageHeight = h.takeIf { it > 0 } ?: input.height,
                inputImageWidth = w.takeIf { it > 0 } ?: input.width,
                rotationDegrees = rot
            )
        )

        bitmap?.let { bitmapPool.release(it) }
    }

    private fun returnLivestreamError(error: RuntimeException) {
        val bitmap = pendingBitmap
        pendingBitmap = null
        bitmap?.let { bitmapPool.release(it) }
        inFlight.set(false)
        listener?.onError(error.message ?: "Unknown error")
    }

    fun detectImage(bitmap: Bitmap): ResultBundle? {
        if (runningMode != RunningMode.IMAGE) return null
        synchronized(helperLock) {
            val landmarker = poseLandmarker ?: return null
            val mpImage = BitmapImageBuilder(bitmap).build()
            val start = SystemClock.elapsedRealtimeNanos()
            return try {
                val result = landmarker.detect(mpImage) ?: return null
                val inferMs = (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000L
                ResultBundle(listOf(result), inferMs, bitmap.width, bitmap.height, 0)
            } catch (e: Exception) { Log.e(TAG, "detectImage error", e); null }
        }
    }

    fun detectVideoFile(uri: Uri, intervalMs: Long): ResultBundle? {
        if (runningMode != RunningMode.VIDEO) return null
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            if (durationMs <= 0) return null
            val results = mutableListOf<PoseLandmarkerResult>()
            var width = 0; var height = 0; var totalInferMs = 0L; var t = 0L
            while (t <= durationMs) {
                val frameBitmap = try {
                    retriever.getFrameAtTime(t * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                } catch (_: Exception) { null }
                if (frameBitmap != null) {
                    width = frameBitmap.width; height = frameBitmap.height
                    val mpImage = BitmapImageBuilder(frameBitmap).build()
                    val start = SystemClock.elapsedRealtimeNanos()
                    val res = synchronized(helperLock) {
                        try { poseLandmarker?.detectForVideo(mpImage, t) } catch (_: Exception) { null }
                    }
                    totalInferMs += (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000L
                    if (res != null) results.add(res)
                    if (!frameBitmap.isRecycled) frameBitmap.recycle()
                }
                t += intervalMs
            }
            ResultBundle(results, if (results.isNotEmpty()) totalInferMs / results.size else 0L, width, height, 0)
        } catch (e: Exception) { Log.e(TAG, "detectVideoFile error", e); null }
        finally { try { retriever.release() } catch (_: Exception) {} }
    }

    private fun logFirstFrameDiagnostic(imageProxy: ImageProxy) {
        val plane = imageProxy.planes[0]
        Log.i(TAG, "═══ ImageProxy Diagnostic (first frame) ═══")
        Log.i(TAG, "  format       : ${imageProxy.format}")
        Log.i(TAG, "  size         : ${imageProxy.width}x${imageProxy.height}")
        Log.i(TAG, "  rotation     : ${imageProxy.imageInfo.rotationDegrees}°")
        Log.i(TAG, "  rowStride    : ${plane.rowStride} (expected ${imageProxy.width * 4})")
        Log.i(TAG, "  pixelStride  : ${plane.pixelStride}")
        Log.i(TAG, "  buf.remain   : ${plane.buffer.remaining()}")
        Log.i(TAG, "═══════════════════════════════════════════")
    }

    private fun modelName(): String = when (currentModel) {
        MODEL_POSE_LANDMARKER_FULL -> "Full"
        MODEL_POSE_LANDMARKER_HEAVY -> "Heavy"
        else -> "Lite"
    }

    data class ResultBundle(
        val results: List<PoseLandmarkerResult>,
        val inferenceTime: Long,
        val inputImageHeight: Int,
        val inputImageWidth: Int,
        val rotationDegrees: Int = 0
    )

    interface LandmarkerListener {
        fun onError(error: String, errorCode: Int = OTHER_ERROR)
        fun onResults(resultBundle: ResultBundle)
    }

    companion object {
        const val TAG = "PoseLandmarkerHelper"
        const val DELEGATE_CPU = 0
        const val DELEGATE_GPU = 1
        const val DEFAULT_POSE_DETECTION_CONFIDENCE = 0.5f
        const val DEFAULT_POSE_TRACKING_CONFIDENCE = 0.5f
        const val DEFAULT_POSE_PRESENCE_CONFIDENCE = 0.5f
        const val DEFAULT_NUM_POSES = 1
        const val MODEL_POSE_LANDMARKER_FULL = 0
        const val MODEL_POSE_LANDMARKER_LITE = 1
        const val MODEL_POSE_LANDMARKER_HEAVY = 2
        const val OTHER_ERROR = 0
        const val GPU_ERROR = 1
        const val RESOLUTION_1080P = 0
        const val RESOLUTION_720P = 1
        const val RESOLUTION_480P = 2
    }
}