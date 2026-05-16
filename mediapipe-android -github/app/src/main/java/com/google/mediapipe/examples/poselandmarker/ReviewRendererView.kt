package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/ReviewRendererView.kt
//
// 问题5修复：
//   1. upY=1f（已修复头朝下问题）
//   2. 初始视角 yaw=0 pitch=0（正面，与检测界面一致）
//   3. 双指分开=放大，靠近=缩小（pinchStartDist 仅在 POINTER_DOWN 初始化）
//   4. resetView() 一键还原初始视角（yaw=0 pitch=0 scale=500 panX=0 panY=0）
//
// 问题12新增：轨迹残影模式（trailMode）
//   同时渲染过去 N 帧的骨架（半透明叠加），形成运动轨迹残影效果
//   N 由 setTrailFrameCount(n) 控制，默认 0（关闭残影）
//   残影帧按时间从远到近，alpha 从 0.1 → 0.5 渐变

import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.AttributeSet
import android.view.MotionEvent
import com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.sqrt

class ReviewRendererView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs) {

    private val renderer = SkeletonRenderer()

    init {
        setEGLContextClientVersion(2)
        setRenderer(renderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    fun submitSingleData(frames: List<PoseFrameProto.PoseFrame>) {
        renderer.setData(frames, emptyList(), single = true)
        renderer.setIndices(0, 0)
        requestRender()
    }

    fun submitDualData(
        fA: List<PoseFrameProto.PoseFrame>,
        fB: List<PoseFrameProto.PoseFrame>
    ) {
        renderer.setData(fA, fB, single = false)
        renderer.setIndices(0, 0)
        requestRender()
    }

    fun setPlayIndexSingle(index: Int) {
        renderer.setIndices(index, 0)
        requestRender()
    }

    fun setPlayIndexDual(indexA: Int, indexB: Int) {
        renderer.setIndices(indexA, indexB)
        requestRender()
    }

    fun setSimplifyMode(enabled: Boolean) {
        renderer.simplifyMode = enabled
        requestRender()
    }

    /**
     * 问题12：设置残影帧数（0=关闭，>0=显示过去N帧半透明骨架）
     */
    fun setTrailFrameCount(n: Int) {
        renderer.trailFrameCount = n.coerceAtLeast(0)
        requestRender()
    }

    fun zoom(delta: Float) {
        renderer.scale = (renderer.scale + delta).coerceIn(80f, 2000f)
        requestRender()
    }

    fun pan(dx: Float, dy: Float) {
        renderer.panX += dx / renderer.scale
        renderer.panY += dy / renderer.scale
        requestRender()
    }

    /**
     * 问题5：一键还原初始视角
     * 还原到进入界面时的正面视角（与检测界面一致）
     */
    fun resetView() {
        renderer.yaw = 0f
        renderer.pitch = 0f
        renderer.scale = 500f
        renderer.panX = 0f
        renderer.panY = 0f
        requestRender()
    }

    // ==================== 触摸处理 ====================

    private var lastTouchX = 0f
    private var lastTouchY = 0f
    private var inertiaVelYaw = 0f
    private var inertiaVelPitch = 0f
    // 问题5：pinchStartDist 初始为-1，仅在 POINTER_DOWN 时初始化
    private var pinchStartDist = -1f
    private var pinchStartScale = 0f

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastTouchX = event.x
                lastTouchY = event.y
                inertiaVelYaw = 0f
                inertiaVelPitch = 0f
                pinchStartDist = -1f
            }

            MotionEvent.ACTION_MOVE -> {
                if (event.pointerCount == 1 && pinchStartDist < 0f) {
                    // 单指旋转
                    val dx = event.x - lastTouchX
                    val dy = event.y - lastTouchY
                    renderer.yaw += dx * 0.35f
                    renderer.pitch = (renderer.pitch + dy * 0.35f).coerceIn(-90f, 90f)
                    inertiaVelYaw = dx * 0.12f
                    inertiaVelPitch = dy * 0.12f
                    lastTouchX = event.x
                    lastTouchY = event.y
                    requestRender()
                } else if (event.pointerCount >= 2 && pinchStartDist > 0f) {
                    // 问题5：双指缩放（分开=放大，靠近=缩小）
                    val dx = event.getX(0) - event.getX(1)
                    val dy = event.getY(0) - event.getY(1)
                    val dist = sqrt((dx * dx + dy * dy).toDouble()).toFloat()
                    renderer.scale = (pinchStartScale * dist / pinchStartDist).coerceIn(80f, 2000f)
                    requestRender()
                }
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                // 问题5：仅在 POINTER_DOWN 初始化，防止 scale 跳变
                if (event.pointerCount == 2) {
                    val dx = event.getX(0) - event.getX(1)
                    val dy = event.getY(0) - event.getY(1)
                    pinchStartDist = sqrt((dx * dx + dy * dy).toDouble()).toFloat()
                    pinchStartScale = renderer.scale
                }
            }

            MotionEvent.ACTION_POINTER_UP -> {
                pinchStartDist = -1f
            }

            MotionEvent.ACTION_UP -> {
                startInertia(inertiaVelYaw, inertiaVelPitch)
                pinchStartDist = -1f
            }
        }
        return true
    }

    private fun startInertia(vy: Float, vp: Float) {
        if (vy * vy + vp * vp < 0.001f) return
        renderer.yaw += vy
        renderer.pitch = (renderer.pitch + vp).coerceIn(-90f, 90f)
        requestRender()
        postDelayed({ startInertia(vy * 0.88f, vp * 0.88f) }, 16L)
    }

    // ==================== OpenGL ES 2.0 渲染器 ====================

    inner class SkeletonRenderer : Renderer {

        // 问题5：初始视角正面（yaw=0, pitch=0）
        var yaw = 0f
        var pitch = 0f
        var scale = 500f
        var panX = 0f
        var panY = 0f
        var simplifyMode = false
        // 问题12：残影帧数（0=关闭）
        var trailFrameCount = 0

        @Volatile private var pendingFramesA: List<PoseFrameProto.PoseFrame>? = null
        @Volatile private var pendingFramesB: List<PoseFrameProto.PoseFrame>? = null
        @Volatile private var pendingSingle = true
        @Volatile private var pendingIdxA = 0
        @Volatile private var pendingIdxB = 0

        private var framesA: List<PoseFrameProto.PoseFrame> = emptyList()
        private var framesB: List<PoseFrameProto.PoseFrame> = emptyList()
        private var isSingle = true
        private var idxA = 0
        private var idxB = 0

        private var program = 0
        private var vboId = 0
        private var viewWidth = 1
        private var viewHeight = 1

        private val MAX_FLOAT_COUNT = 4096  // 问题12：增大缓冲区支持残影
        private val vertexBuf: FloatBuffer = ByteBuffer
            .allocateDirect(MAX_FLOAT_COUNT * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()

        private val BONE_PAIRS = intArrayOf(
            11, 13, 13, 15,
            12, 14, 14, 16,
            11, 12,
            11, 23, 12, 24,
            23, 24,
            23, 25, 25, 27,
            24, 26, 26, 28,
            0, 11, 0, 12
        )

        private val SIMPLIFY_PAIRS = intArrayOf(
            0, 1, 1, 2, 2, 3, 1, 4, 4, 5, 5, 6
        )

        private val VS = """
            attribute vec3 aPos;
            attribute vec4 aColor;
            uniform mat4 uMVP;
            varying vec4 vColor;
            void main() {
                gl_Position = uMVP * vec4(aPos, 1.0);
                gl_PointSize = 9.0;
                vColor = aColor;
            }
        """.trimIndent()

        private val FS = """
            precision mediump float;
            varying vec4 vColor;
            void main() {
                gl_FragColor = vColor;
            }
        """.trimIndent()

        fun setData(
            a: List<PoseFrameProto.PoseFrame>,
            b: List<PoseFrameProto.PoseFrame>,
            single: Boolean
        ) {
            pendingFramesA = a
            pendingFramesB = b
            pendingSingle = single
        }

        fun setIndices(a: Int, b: Int) {
            pendingIdxA = a
            pendingIdxB = b
        }

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            GLES20.glClearColor(0.05f, 0.07f, 0.1f, 1f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)
            GLES20.glDepthFunc(GLES20.GL_LEQUAL)
            GLES20.glEnable(GLES20.GL_BLEND)
            GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
            GLES20.glLineWidth(4f)
            program = createProgram(VS, FS)
            val bufs = IntArray(1)
            GLES20.glGenBuffers(1, bufs, 0)
            vboId = bufs[0]
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboId)
            GLES20.glBufferData(
                GLES20.GL_ARRAY_BUFFER, MAX_FLOAT_COUNT * 4, null, GLES20.GL_DYNAMIC_DRAW
            )
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        }

        override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
            GLES20.glViewport(0, 0, width, height)
            viewWidth = width
            viewHeight = height
        }

        override fun onDrawFrame(gl: GL10?) {
            pendingFramesA?.also { framesA = it; pendingFramesA = null }
            pendingFramesB?.also { framesB = it; pendingFramesB = null }
            isSingle = pendingSingle
            idxA = pendingIdxA
            idxB = pendingIdxB

            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if (framesA.isEmpty()) return

            val mvp = buildMVPMatrix()

            // 问题12：残影帧（当前帧之前 N 帧，半透明）
            if (trailFrameCount > 0) {
                drawTrailFrames(framesA, idxA, mvp, r = 1f, g = 0.27f, b = 0.27f)
                if (!isSingle && framesB.isNotEmpty()) {
                    drawTrailFrames(framesB, idxB, mvp, r = 1f, g = 0.84f, b = 0f)
                }
            }

            // 当前帧（不透明）
            framesA.getOrNull(idxA)?.let { frame ->
                drawFrame(frame, mvp, r = 1f, g = 0.27f, b = 0.27f, alpha = 1f)
            }
            if (!isSingle) {
                framesB.getOrNull(idxB)?.let { frame ->
                    drawFrame(frame, mvp, r = 1f, g = 0.84f, b = 0f, alpha = 1f)
                }
            }

            drawGrid(mvp)
        }

        /**
         * 问题12核心：渲染残影帧
         * 从 currentIdx-trailFrameCount 到 currentIdx-1，alpha 从 0.1 渐变到 0.45
         */
        private fun drawTrailFrames(
            frames: List<PoseFrameProto.PoseFrame>,
            currentIdx: Int,
            mvp: FloatArray,
            r: Float, g: Float, b: Float
        ) {
            val n = trailFrameCount.coerceAtMost(10)  // 最多10帧残影
            for (i in 1..n) {
                val trailIdx = currentIdx - i
                if (trailIdx < 0) break
                val frame = frames.getOrNull(trailIdx) ?: break
                // alpha 从远到近：0.08 → 0.40
                val alpha = 0.08f + (n - i).toFloat() / n.toFloat() * 0.32f
                drawFrame(frame, mvp, r, g, b, alpha)
            }
        }

        /**
         * 问题5核心修复：upY=1f，画面正立
         */
        private fun buildMVPMatrix(): FloatArray {
            val proj = FloatArray(16)
            val view = FloatArray(16)
            val model = FloatArray(16)
            val tmp = FloatArray(16)
            val mvp = FloatArray(16)

            val aspect = viewWidth.toFloat() / viewHeight.toFloat()
            Matrix.perspectiveM(proj, 0, 45f, aspect, 0.01f, 100f)

            // 问题5：upY=1f（正立），原-1f导致画面倒置
            Matrix.setLookAtM(
                view, 0,
                0f, 0f, scale / 250f,
                0f, 0f, 0f,
                0f, 1f, 0f
            )

            Matrix.setIdentityM(model, 0)
            Matrix.translateM(model, 0, panX, panY, 0f)
            Matrix.rotateM(model, 0, pitch, 1f, 0f, 0f)
            Matrix.rotateM(model, 0, yaw, 0f, 1f, 0f)

            Matrix.multiplyMM(tmp, 0, view, 0, model, 0)
            Matrix.multiplyMM(mvp, 0, proj, 0, tmp, 0)
            return mvp
        }

        private fun drawFrame(
            frame: PoseFrameProto.PoseFrame,
            mvp: FloatArray,
            r: Float, g: Float, b: Float,
            alpha: Float = 1f
        ) {
            val lms = frame.landmarksList
            if (lms.isEmpty()) return
            if (simplifyMode) drawFrameSimplified(lms, mvp, r, g, b, alpha)
            else drawFrameFull(lms, mvp, r, g, b, alpha)
        }

        private fun drawFrameFull(
            lms: List<PoseFrameProto.Landmark3D>,
            mvp: FloatArray, r: Float, g: Float, b: Float, alpha: Float
        ) {
            val stride = 7
            val pairCount = BONE_PAIRS.size / 2
            vertexBuf.clear()
            var validPairs = 0

            for (k in 0 until pairCount) {
                val si = BONE_PAIRS[k * 2]; val ei = BONE_PAIRS[k * 2 + 1]
                if (si >= lms.size || ei >= lms.size) continue
                val ls = lms[si]; val le = lms[ei]
                vertexBuf.put(ls.x - 0.5f); vertexBuf.put(-(ls.y - 0.5f)); vertexBuf.put(-ls.z)
                vertexBuf.put(r); vertexBuf.put(g); vertexBuf.put(b); vertexBuf.put(alpha * 0.9f)
                vertexBuf.put(le.x - 0.5f); vertexBuf.put(-(le.y - 0.5f)); vertexBuf.put(-le.z)
                vertexBuf.put(r); vertexBuf.put(g); vertexBuf.put(b); vertexBuf.put(alpha * 0.9f)
                validPairs++
            }
            vertexBuf.flip()
            drawWithVBO(mvp, vertexBuf, validPairs * 2, stride, GLES20.GL_LINES)

            vertexBuf.clear()
            lms.forEach { lm ->
                vertexBuf.put(lm.x - 0.5f); vertexBuf.put(-(lm.y - 0.5f)); vertexBuf.put(-lm.z)
                vertexBuf.put(r); vertexBuf.put(g); vertexBuf.put(b); vertexBuf.put(alpha)
            }
            vertexBuf.flip()
            drawWithVBO(mvp, vertexBuf, lms.size, stride, GLES20.GL_POINTS)
        }

        private fun drawFrameSimplified(
            lms: List<PoseFrameProto.Landmark3D>,
            mvp: FloatArray, r: Float, g: Float, b: Float, alpha: Float
        ) {
            if (lms.size < 29) return
            fun pt(i: Int) = Triple(lms[i].x - 0.5f, -(lms[i].y - 0.5f), -lms[i].z)
            fun mid(i: Int, j: Int): Triple<Float, Float, Float> {
                val pi = pt(i); val pj = pt(j)
                return Triple((pi.first+pj.first)/2f, (pi.second+pj.second)/2f, (pi.third+pj.third)/2f)
            }
            val nodes = listOf(
                pt(0), mid(11,12), mid(13,14), mid(15,16),
                mid(23,24), mid(25,26), mid(27,28)
            )
            val stride = 7; val pairCount = SIMPLIFY_PAIRS.size / 2
            vertexBuf.clear(); var validPairs = 0
            for (k in 0 until pairCount) {
                val si = SIMPLIFY_PAIRS[k*2]; val ei = SIMPLIFY_PAIRS[k*2+1]
                if (si >= nodes.size || ei >= nodes.size) continue
                val s = nodes[si]; val e = nodes[ei]
                vertexBuf.put(s.first); vertexBuf.put(s.second); vertexBuf.put(s.third)
                vertexBuf.put(r); vertexBuf.put(g); vertexBuf.put(b); vertexBuf.put(alpha*0.9f)
                vertexBuf.put(e.first); vertexBuf.put(e.second); vertexBuf.put(e.third)
                vertexBuf.put(r); vertexBuf.put(g); vertexBuf.put(b); vertexBuf.put(alpha*0.9f)
                validPairs++
            }
            vertexBuf.flip()
            drawWithVBO(mvp, vertexBuf, validPairs * 2, stride, GLES20.GL_LINES)

            vertexBuf.clear()
            nodes.forEach { n ->
                vertexBuf.put(n.first); vertexBuf.put(n.second); vertexBuf.put(n.third)
                vertexBuf.put(r); vertexBuf.put(g); vertexBuf.put(b); vertexBuf.put(alpha)
            }
            vertexBuf.flip()
            drawWithVBO(mvp, vertexBuf, nodes.size, stride, GLES20.GL_POINTS)
        }

        private fun drawGrid(mvp: FloatArray) {
            val step = 0.12f; val count = 9; val halfCount = count / 2
            val stride = 7; vertexBuf.clear(); var lineCount = 0
            for (i in 0 until count) {
                val v = (i - halfCount) * step
                vertexBuf.put(-halfCount*step); vertexBuf.put(-0.5f); vertexBuf.put(v)
                vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.6f)
                vertexBuf.put(halfCount*step); vertexBuf.put(-0.5f); vertexBuf.put(v)
                vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.6f)
                lineCount++
                vertexBuf.put(v); vertexBuf.put(-0.5f); vertexBuf.put(-halfCount*step)
                vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.6f)
                vertexBuf.put(v); vertexBuf.put(-0.5f); vertexBuf.put(halfCount*step)
                vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.12f); vertexBuf.put(0.6f)
                lineCount++
            }
            vertexBuf.flip()
            drawWithVBO(mvp, vertexBuf, lineCount * 2, stride, GLES20.GL_LINES)
        }

        private fun drawWithVBO(
            mvp: FloatArray, buf: FloatBuffer, vertCount: Int, stride: Int, mode: Int
        ) {
            if (vertCount <= 0 || program == 0) return
            GLES20.glUseProgram(program)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboId)
            val byteCount = vertCount * stride * 4
            if (byteCount <= MAX_FLOAT_COUNT * 4) {
                GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, 0, byteCount, buf)
            } else {
                GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, byteCount, buf, GLES20.GL_DYNAMIC_DRAW)
            }
            val strideBytes = stride * 4
            val posLoc = GLES20.glGetAttribLocation(program, "aPos")
            val colLoc = GLES20.glGetAttribLocation(program, "aColor")
            val mvpLoc = GLES20.glGetUniformLocation(program, "uMVP")
            if (posLoc >= 0) {
                GLES20.glEnableVertexAttribArray(posLoc)
                GLES20.glVertexAttribPointer(posLoc, 3, GLES20.GL_FLOAT, false, strideBytes, 0)
            }
            if (colLoc >= 0) {
                GLES20.glEnableVertexAttribArray(colLoc)
                GLES20.glVertexAttribPointer(colLoc, 4, GLES20.GL_FLOAT, false, strideBytes, 12)
            }
            if (mvpLoc >= 0) GLES20.glUniformMatrix4fv(mvpLoc, 1, false, mvp, 0)
            GLES20.glDrawArrays(mode, 0, vertCount)
            if (posLoc >= 0) GLES20.glDisableVertexAttribArray(posLoc)
            if (colLoc >= 0) GLES20.glDisableVertexAttribArray(colLoc)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        }

        private fun createProgram(vs: String, fs: String): Int {
            val vsId = compileShader(GLES20.GL_VERTEX_SHADER, vs)
            val fsId = compileShader(GLES20.GL_FRAGMENT_SHADER, fs)
            if (vsId == 0 || fsId == 0) return 0
            val prog = GLES20.glCreateProgram(); if (prog == 0) return 0
            GLES20.glAttachShader(prog, vsId); GLES20.glAttachShader(prog, fsId)
            GLES20.glLinkProgram(prog)
            val status = IntArray(1)
            GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, status, 0)
            GLES20.glDeleteShader(vsId); GLES20.glDeleteShader(fsId)
            if (status[0] == 0) { GLES20.glDeleteProgram(prog); return 0 }
            return prog
        }

        private fun compileShader(type: Int, src: String): Int {
            val id = GLES20.glCreateShader(type); if (id == 0) return 0
            GLES20.glShaderSource(id, src); GLES20.glCompileShader(id)
            val status = IntArray(1)
            GLES20.glGetShaderiv(id, GLES20.GL_COMPILE_STATUS, status, 0)
            if (status[0] == 0) { GLES20.glDeleteShader(id); return 0 }
            return id
        }
    }
}