package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/OverlayView.kt
//
// 【性能优化】节流 lockCanvas 调用，防止 setResults 高频触发导致绘制风暴
// - 最大绘制频率 30fps（drawIntervalMs=33ms）
// - 渲染线程优先级 DISPLAY，与推理优先级分离避免争抢
// - 关键点位映射逻辑严格保持 FILL_CENTER 不变（问题38要求）

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.PorterDuff
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.os.SystemClock
import android.util.AttributeSet
import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.core.content.ContextCompat
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : SurfaceView(context, attrs, defStyleAttr), SurfaceHolder.Callback {

    enum class ScaleType { FILL_CENTER, FIT_CENTER }

    @Volatile var enablePersistentHistory: Boolean = false
    @Volatile var trailEnabled: Boolean = false
    @Volatile var consistencyScore: Float = -1f

    private var scaleType: ScaleType = ScaleType.FILL_CENTER
    @Volatile private var simplifyMode: Boolean = false
    @Volatile private var trailWindowMs: Long = 60_000L

    @Volatile private var currentResult: PoseLandmarkerResult? = null
    @Volatile private var inputImageWidth = 1
    @Volatile private var inputImageHeight = 1
    @Volatile private var actualImageWidth = 0
    @Volatile private var actualImageHeight = 0
    @Volatile private var isFrontCamera = false
    @Volatile private var surfaceReady = false
    @Volatile private var statusText: String = ""
    @Volatile private var isRecording: Boolean = false
    @Volatile private var highlightIndices: Set<Int> = emptySet()

    // 节流：最小绘制间隔 33ms ≈ 30fps
    private val DRAW_INTERVAL_MS = 33L
    @Volatile private var lastDrawMs = 0L
    @Volatile private var pendingDraw = false

    private data class TrailFrame(
        val landmarks: List<List<NormalizedLandmark>>,
        val timestampMs: Long
    )
    private val trailLock = Any()
    private val trailFrames = ArrayDeque<TrailFrame>()
    private val maxTrailFrames = 1000

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.mp_color_primary)
        strokeWidth = 8f
        style = Paint.Style.STROKE
    }
    private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.mp_color_secondary)
        strokeWidth = 8f
        style = Paint.Style.FILL
    }
    private val highlightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.RED
        strokeWidth = 12f
        style = Paint.Style.STROKE
    }
    private val trailPointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(120, 100, 220, 100)
        strokeWidth = 4f
        style = Paint.Style.FILL
    }
    private val statusPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }
    private val statusBgPaint = Paint().apply {
        color = Color.argb(170, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val recordDotPaint = Paint().apply {
        color = Color.RED
        style = Paint.Style.FILL
    }
    private val scorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.GREEN
        textSize = 32f
    }

    private var renderThread: HandlerThread? = null
    private var renderHandler: Handler? = null

    init {
        setZOrderMediaOverlay(true)
        holder.setFormat(PixelFormat.TRANSLUCENT)
        holder.addCallback(this)
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        renderThread = HandlerThread("Overlay-Render", Process.THREAD_PRIORITY_DISPLAY).also {
            it.start()
            renderHandler = Handler(it.looper)
        }
        surfaceReady = true
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        requestDraw()
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        renderThread?.quitSafely()
        try { renderThread?.join(50) } catch (_: InterruptedException) {}
        renderThread = null
        renderHandler = null
    }

    fun clear() {
        currentResult = null
        synchronized(trailLock) { trailFrames.clear() }
        highlightIndices = emptySet()
        statusText = ""
        consistencyScore = -1f
        isRecording = false
        requestClear()
    }

    fun setPreviewScaleType(type: ScaleType) { scaleType = type }
    fun setSimplifyMode(enabled: Boolean) { simplifyMode = enabled; requestDraw() }
    fun setTrailWindowSeconds(sec: Int) {
        trailWindowMs = if (sec >= Int.MAX_VALUE / 1000) Long.MAX_VALUE
        else sec.toLong().coerceAtLeast(0L) * 1000L
    }
    fun setActualImageSize(w: Int, h: Int) { actualImageWidth = w; actualImageHeight = h }
    fun updateStatusText(text: String, recording: Boolean) {
        statusText = text; isRecording = recording; requestDraw()
    }

    fun setResults(
        result: PoseLandmarkerResult?,
        inputImageWidth: Int,
        inputImageHeight: Int,
        isFrontCamera: Boolean,
        highlightJointIndices: Set<Int> = emptySet()
    ) {
        setResultsInternal(result, inputImageWidth, inputImageHeight, isFrontCamera, highlightJointIndices)
    }

    fun setResults(
        result: PoseLandmarkerResult?,
        inputImageHeight: Int,
        inputImageWidth: Int,
        runningMode: RunningMode,
        isFrontCamera: Boolean = false,
        highlightJointIndices: Set<Int> = emptySet()
    ) {
        setResultsInternal(result, inputImageWidth, inputImageHeight, isFrontCamera, highlightJointIndices)
    }

    private fun setResultsInternal(
        result: PoseLandmarkerResult?,
        inputImageWidth: Int,
        inputImageHeight: Int,
        isFrontCamera: Boolean,
        highlightJointIndices: Set<Int>
    ) {
        this.currentResult = result
        this.inputImageWidth = inputImageWidth.coerceAtLeast(1)
        this.inputImageHeight = inputImageHeight.coerceAtLeast(1)
        this.isFrontCamera = isFrontCamera
        this.highlightIndices = highlightJointIndices

        if (enablePersistentHistory && result != null && result.landmarks().isNotEmpty()) {
            val now = SystemClock.elapsedRealtime()
            synchronized(trailLock) {
                trailFrames.addLast(TrailFrame(result.landmarks().toList(), now))
                if (trailWindowMs != Long.MAX_VALUE) {
                    while (trailFrames.isNotEmpty() &&
                        now - trailFrames.first().timestampMs > trailWindowMs) {
                        trailFrames.removeFirst()
                    }
                }
                while (trailFrames.size > maxTrailFrames) {
                    trailFrames.removeFirst()
                }
            }
        }
        requestDraw()
    }

    /**
     * 节流绘制：最大 30fps。如果距离上次绘制 < 33ms，延迟到 33ms 后再绘制。
     */
    private fun requestDraw() {
        val h = renderHandler ?: return
        if (!surfaceReady) return
        val now = SystemClock.uptimeMillis()
        val sinceLast = now - lastDrawMs
        if (sinceLast >= DRAW_INTERVAL_MS) {
            // 立即绘制
            h.removeCallbacks(drawRunnable)
            h.post(drawRunnable)
        } else if (!pendingDraw) {
            // 排队等下一个 33ms 窗口
            pendingDraw = true
            h.postDelayed(drawRunnable, DRAW_INTERVAL_MS - sinceLast)
        }
    }

    private fun requestClear() {
        val h = renderHandler ?: return
        if (!surfaceReady) return
        h.post(clearRunnable)
    }

    private val clearRunnable = Runnable {
        if (!surfaceReady) return@Runnable
        val canvas = try { holder.lockCanvas() } catch (_: Throwable) { null } ?: return@Runnable
        try {
            canvas.drawColor(0, PorterDuff.Mode.CLEAR)
        } finally {
            try { holder.unlockCanvasAndPost(canvas) } catch (_: Throwable) {}
        }
    }

    private val drawRunnable = Runnable {
        pendingDraw = false
        if (!surfaceReady) return@Runnable
        lastDrawMs = SystemClock.uptimeMillis()
        val canvas = try { holder.lockCanvas() } catch (_: Throwable) { null } ?: return@Runnable
        try {
            canvas.drawColor(0, PorterDuff.Mode.CLEAR)
            drawTrailsLayer(canvas)
            drawCurrentLandmarks(canvas)
            drawStatusText(canvas)
            drawConsistencyScore(canvas)
        } finally {
            try { holder.unlockCanvasAndPost(canvas) } catch (_: Throwable) {}
        }
    }

    private fun computeMapping(viewW: Float, viewH: Float, out: FloatArray) {
        val srcW = inputImageWidth.toFloat()
        val srcH = inputImageHeight.toFloat()
        val scale = if (scaleType == ScaleType.FILL_CENTER) {
            maxOf(viewW / srcW, viewH / srcH)
        } else {
            minOf(viewW / srcW, viewH / srcH)
        }
        out[0] = srcW * scale
        out[1] = srcH * scale
        out[2] = (viewW - out[0]) / 2f
        out[3] = (viewH - out[1]) / 2f
    }

    private val mappingBuf = FloatArray(4)

    private fun drawCurrentLandmarks(canvas: Canvas) {
        val result = currentResult ?: return
        if (result.landmarks().isEmpty()) return
        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        computeMapping(viewW, viewH, mappingBuf)
        val drawnW = mappingBuf[0]
        val drawnH = mappingBuf[1]
        val offsetX = mappingBuf[2]
        val offsetY = mappingBuf[3]

        val hl = highlightIndices

        for (poseLandmarks in result.landmarks()) {
            for (connection in PoseLandmarker.POSE_LANDMARKS) {
                val s = poseLandmarks[connection.start()]
                val e = poseLandmarks[connection.end()]
                val sx = s.x() * drawnW + offsetX
                val sy = s.y() * drawnH + offsetY
                val ex = e.x() * drawnW + offsetX
                val ey = e.y() * drawnH + offsetY
                canvas.drawLine(sx, sy, ex, ey, linePaint)
            }
            poseLandmarks.forEachIndexed { idx, lm ->
                if (simplifyMode && !CORE_JOINTS.contains(idx)) return@forEachIndexed
                val px = lm.x() * drawnW + offsetX
                val py = lm.y() * drawnH + offsetY
                val paint = if (hl.contains(idx)) highlightPaint else pointPaint
                canvas.drawCircle(px, py, 10f, paint)
            }
        }
    }

    private fun drawTrailsLayer(canvas: Canvas) {
        if (!trailEnabled) return
        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        computeMapping(viewW, viewH, mappingBuf)
        val drawnW = mappingBuf[0]
        val drawnH = mappingBuf[1]
        val offsetX = mappingBuf[2]
        val offsetY = mappingBuf[3]

        synchronized(trailLock) {
            if (trailFrames.isEmpty()) return
            val now = SystemClock.elapsedRealtime()
            for (frame in trailFrames) {
                val ageRatio = if (trailWindowMs == Long.MAX_VALUE) 0.5f
                else ((now - frame.timestampMs).toFloat() / trailWindowMs.toFloat())
                    .coerceIn(0f, 1f)
                val alpha = ((1f - ageRatio) * 100f).toInt().coerceIn(20, 120)
                trailPointPaint.alpha = alpha
                for (poseLandmarks in frame.landmarks) {
                    poseLandmarks.forEachIndexed { idx, lm ->
                        if (!CORE_JOINTS.contains(idx)) return@forEachIndexed
                        val px = lm.x() * drawnW + offsetX
                        val py = lm.y() * drawnH + offsetY
                        canvas.drawCircle(px, py, 5f, trailPointPaint)
                    }
                }
            }
        }
    }

    private fun drawStatusText(canvas: Canvas) {
        if (statusText.isBlank() && !isRecording) return
        val baseY = 90f
        var x = 30f
        if (isRecording) {
            canvas.drawCircle(x + 14f, baseY - 12f, 14f, recordDotPaint)
            x += 44f
        }
        if (statusText.isNotBlank()) {
            val tw = statusPaint.measureText(statusText)
            canvas.drawRoundRect(
                x - 12f, baseY - 36f,
                x + tw + 12f, baseY + 12f,
                14f, 14f, statusBgPaint
            )
            canvas.drawText(statusText, x, baseY, statusPaint)
        }
    }

    private fun drawConsistencyScore(canvas: Canvas) {
        if (consistencyScore < 0f) return
        val viewW = width.toFloat()
        val viewH = height.toFloat()
        val score = (consistencyScore * 100f).toInt().coerceIn(0, 100)
        val text = "一致性: $score%"
        scorePaint.color = when {
            score >= 80 -> Color.GREEN
            score >= 60 -> Color.YELLOW
            else -> Color.RED
        }
        val tw = scorePaint.measureText(text)
        val x = viewW - tw - 30f
        val y = viewH - 50f
        canvas.drawRoundRect(
            x - 14f, y - 32f,
            x + tw + 14f, y + 12f,
            12f, 12f, statusBgPaint
        )
        canvas.drawText(text, x, y, scorePaint)
    }

    companion object {
        private val CORE_JOINTS = setOf(
            0, 11, 12, 13, 14, 15, 16,
            23, 24, 25, 26, 27, 28
        )
    }
}