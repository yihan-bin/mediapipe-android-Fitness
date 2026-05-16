package com.google.mediapipe.examples.poselandmarker.util

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/util/ImageProxyConverter.kt
//
// 【性能关键】
// 由于 TrainingFragment 启用了 ImageAnalysis.Builder.setOutputImageRotationEnabled(true)，
// 后置摄像头时 rotationDegrees=0 + isFrontCamera=false → 命中 fast path 仅做一次内存拷贝。
// 前置摄像头才需要镜像（Canvas + Matrix scale）。
// 极端情况下相机硬件不支持硬件旋转回退到软件旋转，此处仍然保留旋转逻辑做兜底。

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer

object ImageProxyConverter {

    /** 直接拷贝缓冲区到指定 Bitmap，不做旋转。 */
    fun copyToBitmap(imageProxy: ImageProxy, dst: Bitmap): Boolean {
        val width = imageProxy.width
        val height = imageProxy.height
        if (dst.width != width || dst.height != height) return false
        if (dst.config != Bitmap.Config.ARGB_8888) return false

        val plane = imageProxy.planes[0]
        val src: ByteBuffer = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val rowBytes = width * 4

        val originalPos = src.position()
        val originalLim = src.limit()

        return try {
            if (rowStride == rowBytes && pixelStride == 4 && src.remaining() >= rowBytes * height) {
                val view = src.duplicate().apply {
                    position(originalPos)
                    limit(originalPos + rowBytes * height)
                }
                dst.copyPixelsFromBuffer(view)
                true
            } else {
                val packed = ByteArray(rowBytes * height)
                val rowBuf = ByteArray(rowStride)
                for (y in 0 until height) {
                    val rowOffset = originalPos + y.toLong() * rowStride
                    if (rowOffset + rowStride > originalLim) break
                    src.position(rowOffset.toInt())
                    src.get(rowBuf, 0, rowStride)
                    System.arraycopy(rowBuf, 0, packed, y * rowBytes, rowBytes)
                }
                dst.copyPixelsFromBuffer(ByteBuffer.wrap(packed))
                true
            }
        } catch (t: Throwable) {
            false
        } finally {
            try {
                src.position(originalPos)
                src.limit(originalLim)
            } catch (_: Throwable) {}
        }
    }

    /**
     * 转换 ImageProxy 到旋转 + 镜像后的 Bitmap。
     * 启用了 setOutputImageRotationEnabled(true) 时：
     *   - 后置：rotationDegrees=0，isFrontCamera=false → 直接返回 raw（fast path）
     *   - 前置：rotationDegrees=0，isFrontCamera=true → 仅做镜像 Matrix scale(-1,1)
     * 兜底场景（硬件不支持旋转）：rotationDegrees!=0 → 走完整 Canvas Matrix 旋转
     */
    fun toRotatedBitmap(
        imageProxy: ImageProxy,
        rotationDegrees: Int,
        isFrontCamera: Boolean,
        pool: BitmapPool
    ): Bitmap? {
        val rawW = imageProxy.width
        val rawH = imageProxy.height

        val raw = pool.acquire(rawW, rawH)
        if (!copyToBitmap(imageProxy, raw)) {
            pool.release(raw)
            return null
        }

        // Fast path：后置摄像头 + 已硬件旋转 → 零软件旋转
        if (rotationDegrees == 0 && !isFrontCamera) {
            return raw
        }

        val needSwap = (rotationDegrees % 180) != 0
        val dstW = if (needSwap) rawH else rawW
        val dstH = if (needSwap) rawW else rawH

        val dst = pool.acquire(dstW, dstH)
        val canvas = Canvas(dst)
        canvas.drawColor(0, android.graphics.PorterDuff.Mode.CLEAR)

        val m = sMatrix
        m.reset()
        m.postTranslate(-rawW / 2f, -rawH / 2f)
        if (rotationDegrees != 0) m.postRotate(rotationDegrees.toFloat())
        if (isFrontCamera) m.postScale(-1f, 1f)
        m.postTranslate(dstW / 2f, dstH / 2f)
        canvas.drawBitmap(raw, m, sPaint)

        pool.release(raw)
        return dst
    }

    private val sMatrix = Matrix()
    private val sPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
}