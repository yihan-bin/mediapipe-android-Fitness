package com.google.mediapipe.examples.poselandmarker.util

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/util/BitmapPool.kt
//
// 【内存优化】默认 maxPerSize 从 6 → 12，充分利用 12GB 内存设备
// 720P 单 Bitmap 约 2.7MB，12 个总计 32.4MB，largeHeap 完全 cover

import android.graphics.Bitmap
import java.util.ArrayDeque

class BitmapPool(private val maxPerSize: Int = 12) {

    private val cache = HashMap<Long, ArrayDeque<Bitmap>>(8)

    private fun key(w: Int, h: Int): Long = (w.toLong() shl 32) or (h.toLong() and 0xFFFFFFFFL)

    @Synchronized
    fun acquire(width: Int, height: Int): Bitmap {
        val k = key(width, height)
        val deque = cache[k]
        if (deque != null && deque.isNotEmpty()) {
            val bm = deque.pollLast()
            if (bm != null && !bm.isRecycled) return bm
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    }

    @Synchronized
    fun release(bitmap: Bitmap?) {
        if (bitmap == null || bitmap.isRecycled) return
        if (bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.recycle()
            return
        }
        val k = key(bitmap.width, bitmap.height)
        val deque = cache.getOrPut(k) { ArrayDeque(maxPerSize) }
        if (deque.size >= maxPerSize) {
            bitmap.recycle()
        } else {
            deque.addLast(bitmap)
        }
    }

    @Synchronized
    fun clear() {
        cache.values.forEach { deque ->
            while (deque.isNotEmpty()) {
                deque.pollLast()?.takeIf { !it.isRecycled }?.recycle()
            }
        }
        cache.clear()
    }
}