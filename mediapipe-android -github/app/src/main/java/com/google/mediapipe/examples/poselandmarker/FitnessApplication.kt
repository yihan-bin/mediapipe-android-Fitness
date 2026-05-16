package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/FitnessApplication.kt
//
// 【P0 新增】自定义 Application 类
// 核心职责：
//   1. 替代 androidx.multidex.MultiDexApplication（修复启动崩溃）
//   2. 应用启动时预加载 native 库（避免首次推理冷启动延迟）
//   3. 全局设置进程优先级（让 OS 优先调度本应用）
//   4. 内存监控，按需释放
//   5. 启用全局硬件加速 hint
//
// 注：minSdk=24 默认支持 native multidex（无需引入 androidx.multidex 库）
// 此类继承 android.app.Application 即可

import android.app.Application
import android.content.ComponentCallbacks2
import android.content.res.Configuration
import android.os.Build
import android.os.Process
import android.util.Log

class FitnessApplication : Application() {

    companion object {
        private const val TAG = "FitnessApp"

        // Native 库是否已加载（避免重复 System.loadLibrary）
        @Volatile
        private var nativeLibLoaded = false

        fun ensureNativeLibLoaded() {
            if (!nativeLibLoaded) {
                synchronized(this) {
                    if (!nativeLibLoaded) {
                        try {
                            System.loadLibrary("fitness_native")
                            nativeLibLoaded = true
                            Log.i(TAG, "Native library loaded successfully")
                        } catch (e: UnsatisfiedLinkError) {
                            Log.e(TAG, "Native library load failed: ${e.message}", e)
                        }
                    }
                }
            }
        }
    }

    override fun onCreate() {
        super.onCreate()

        // ============================================================
        // 1. 设置应用主进程优先级为前台（让 OS 优先调度）
        // ============================================================
        try {
            // setThreadPriority 设置当前线程（主线程）优先级
            Process.setThreadPriority(Process.THREAD_PRIORITY_FOREGROUND)
            Log.i(TAG, "Main thread priority set to FOREGROUND")
        } catch (e: Throwable) {
            Log.w(TAG, "Set main thread priority failed: ${e.message}")
        }

        // ============================================================
        // 2. 预加载 Native 库（避免首次进入训练页冷启动延迟）
        // ============================================================
        ensureNativeLibLoaded()

        // ============================================================
        // 3. 提前触发设备能力检测（缓存结果）
        // 异步进行，不阻塞 onCreate
        // ============================================================
        Thread({
            try {
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                DeviceCapability.detect(this@FitnessApplication)
                Log.i(TAG, "Device capability pre-detection completed")
            } catch (e: Throwable) {
                Log.w(TAG, "Pre-detect failed (non-fatal): ${e.message}")
            }
        }, "DeviceCapPreloadThread").apply {
            isDaemon = true
            start()
        }

        // ============================================================
        // 4. 打印启动诊断信息
        // ============================================================
        try {
            val runtime = Runtime.getRuntime()
            val maxMb = runtime.maxMemory() / (1024 * 1024)
            val availMb = (runtime.totalMemory() - runtime.freeMemory()) / (1024 * 1024)
            Log.i(TAG, "═══ Application Started ═══")
            Log.i(TAG, "  device      : ${Build.MANUFACTURER} ${Build.MODEL}")
            Log.i(TAG, "  android_sdk : ${Build.VERSION.SDK_INT} (${Build.VERSION.RELEASE})")
            Log.i(TAG, "  abi         : ${Build.SUPPORTED_ABIS.joinToString(",")}")
            Log.i(TAG, "  cores       : ${Runtime.getRuntime().availableProcessors()}")
            Log.i(TAG, "  heap_max    : ${maxMb}MB (largeHeap=enabled)")
            Log.i(TAG, "  heap_used   : ${availMb}MB")
            Log.i(TAG, "═══════════════════════════")
        } catch (e: Throwable) {
            Log.w(TAG, "Diagnostic log failed: ${e.message}")
        }
    }

    /**
     * 内存压力回调：在系统内存吃紧时主动释放可重建资源
     * 不主动 GC（让 ART 自己决策），仅清理可重建的缓存
     */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        when (level) {
            ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL,
            ComponentCallbacks2.TRIM_MEMORY_COMPLETE -> {
                Log.w(TAG, "Memory pressure level=$level, clearing caches")
                // 清空可重建的设备能力缓存
                DeviceCapability.reset()
            }
            else -> {
                Log.d(TAG, "onTrimMemory level=$level (no action)")
            }
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        Log.d(TAG, "Configuration changed: orientation=${newConfig.orientation}")
    }

    override fun onLowMemory() {
        super.onLowMemory()
        Log.w(TAG, "onLowMemory: clearing all rebuildable caches")
        DeviceCapability.reset()
    }
}