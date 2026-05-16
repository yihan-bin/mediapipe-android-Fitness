package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/DeviceCapability.kt
//
// 【精简】
// 1. 保留设备硬件信息检测，仅用于 UI 显示设备信息
// 2. 移除 recommendedDelegate / recommendedModel / recommendedResolution 的"推荐覆盖"语义
// 3. 用户的选择是唯一来源，DeviceCapability 不再替用户做选择

import android.app.ActivityManager
import android.content.Context
import android.opengl.GLES20
import android.os.Build
import android.util.Log
import javax.microedition.khronos.egl.EGL10
import javax.microedition.khronos.egl.EGLContext

object DeviceCapability {

    private const val TAG = "DeviceCapability"

    enum class Platform { QUALCOMM, MEDIATEK, HISILICON, SAMSUNG, UNISOC, UNKNOWN }
    enum class Tier { LOW, MID, HIGH }

    data class Profile(
        val platform: Platform,
        val tier: Tier,
        val cores: Int,
        val ramGb: Float,
        val gpuRenderer: String,
        val sdkInt: Int,
        val deviceModel: String,
        val socInfo: String
    )

    @Volatile private var cached: Profile? = null

    fun detect(context: Context): Profile {
        cached?.let { return it }

        val platform = detectPlatform()
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val ramGb = detectRamGb(context)
        val gpuRenderer = detectGpuRenderer()
        val socInfo = getSocInfo()
        val deviceModel = (Build.MODEL ?: "unknown").lowercase()

        val tier = when {
            cores >= 8 && ramGb >= 8f && isHighEndSoc(platform, socInfo, deviceModel) -> Tier.HIGH
            cores >= 6 && ramGb >= 4f -> Tier.MID
            else -> Tier.LOW
        }

        val profile = Profile(
            platform = platform,
            tier = tier,
            cores = cores,
            ramGb = ramGb,
            gpuRenderer = gpuRenderer,
            sdkInt = Build.VERSION.SDK_INT,
            deviceModel = deviceModel,
            socInfo = socInfo
        )

        Log.i(TAG, "Device profile: platform=$platform, tier=$tier, cores=$cores, " +
                "ram=${"%.1f".format(ramGb)}G, gpu=$gpuRenderer, soc=[$socInfo]")

        cached = profile
        return profile
    }

    private fun getSocInfo(): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return ""
        return try {
            val mfr = Build.SOC_MANUFACTURER ?: ""
            val model = Build.SOC_MODEL ?: ""
            "$mfr $model".lowercase().trim()
        } catch (e: Throwable) { "" }
    }

    private fun detectPlatform(): Platform {
        val hardware = (Build.HARDWARE ?: "").lowercase()
        val board = (Build.BOARD ?: "").lowercase()
        val manufacturer = (Build.MANUFACTURER ?: "").lowercase()
        val brand = (Build.BRAND ?: "").lowercase()
        val soc = getSocInfo()

        return when {
            hardware.contains("qcom") || hardware.contains("snapdragon") ||
                    hardware.contains("sm") || hardware.contains("sdm") ||
                    soc.contains("qualcomm") || soc.contains("snapdragon") ||
                    board.contains("msm") || board.contains("sdm") ||
                    manufacturer.contains("qualcomm") -> Platform.QUALCOMM

            hardware.contains("mt") || hardware.contains("mediatek") ||
                    soc.contains("mediatek") || soc.contains("dimensity") || soc.contains("helio") ||
                    board.contains("mt") || manufacturer.contains("mediatek") ||
                    brand.contains("mediatek") -> Platform.MEDIATEK

            hardware.contains("kirin") || hardware.contains("hi3") || hardware.contains("hisi") ||
                    soc.contains("hisilicon") || soc.contains("kirin") -> Platform.HISILICON

            hardware.contains("exynos") || soc.contains("samsung") || soc.contains("exynos") ||
                    manufacturer.contains("samsung") && hardware.contains("universal") -> Platform.SAMSUNG

            hardware.contains("ums") || hardware.contains("sp") || hardware.contains("sc") ||
                    soc.contains("unisoc") || soc.contains("spreadtrum") -> Platform.UNISOC

            else -> Platform.UNKNOWN
        }
    }

    private fun isHighEndSoc(platform: Platform, socInfo: String, deviceModel: String): Boolean {
        val combined = "$socInfo $deviceModel"
        return when (platform) {
            Platform.QUALCOMM -> combined.contains("8 gen") || combined.contains("8gen") ||
                    combined.contains("870") || combined.contains("888") || combined.contains("865") ||
                    combined.contains("sm8") || combined.contains("sdm8")
            Platform.MEDIATEK -> combined.contains("9000") || combined.contains("9100") ||
                    combined.contains("9200") || combined.contains("9300") ||
                    combined.contains("8000") || combined.contains("8100") || combined.contains("8200") ||
                    combined.contains("8300") || combined.contains("1100") || combined.contains("1200") ||
                    combined.contains("1300") || combined.contains("dimensity 9") ||
                    combined.contains("dimensity 8")
            Platform.HISILICON -> combined.contains("990") || combined.contains("9000") ||
                    combined.contains("kirin 9")
            else -> false
        }
    }

    private fun detectRamGb(context: Context): Float {
        return try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                ?: return 4f
            val info = ActivityManager.MemoryInfo()
            am.getMemoryInfo(info)
            (info.totalMem / 1024f / 1024f / 1024f).coerceAtLeast(0.5f)
        } catch (e: Throwable) { 4f }
    }

    @Suppress("DEPRECATION")
    private fun detectGpuRenderer(): String {
        return try {
            val egl = EGLContext.getEGL() as? EGL10 ?: return "unknown"
            val display = egl.eglGetDisplay(EGL10.EGL_DEFAULT_DISPLAY) ?: return "unknown"
            val version = IntArray(2)
            if (!egl.eglInitialize(display, version)) return "unknown"
            val configs = arrayOfNulls<javax.microedition.khronos.egl.EGLConfig>(1)
            val numConfigs = IntArray(1)
            val attribList = intArrayOf(
                EGL10.EGL_RED_SIZE, 8, EGL10.EGL_GREEN_SIZE, 8,
                EGL10.EGL_BLUE_SIZE, 8, EGL10.EGL_ALPHA_SIZE, 8,
                EGL10.EGL_RENDERABLE_TYPE, 4, EGL10.EGL_NONE
            )
            if (!egl.eglChooseConfig(display, attribList, configs, 1, numConfigs) ||
                numConfigs[0] == 0 || configs[0] == null) {
                egl.eglTerminate(display)
                return "unknown"
            }
            val context = egl.eglCreateContext(
                display, configs[0],
                EGL10.EGL_NO_CONTEXT, intArrayOf(0x3098, 2, EGL10.EGL_NONE)
            ) ?: run { egl.eglTerminate(display); return "unknown" }
            val surface = egl.eglCreatePbufferSurface(
                display, configs[0],
                intArrayOf(EGL10.EGL_WIDTH, 64, EGL10.EGL_HEIGHT, 64, EGL10.EGL_NONE)
            ) ?: run {
                egl.eglDestroyContext(display, context); egl.eglTerminate(display); return "unknown"
            }
            egl.eglMakeCurrent(display, surface, surface, context)
            val renderer = (GLES20.glGetString(GLES20.GL_RENDERER) ?: "unknown").take(64)
            egl.eglMakeCurrent(display, EGL10.EGL_NO_SURFACE, EGL10.EGL_NO_SURFACE, EGL10.EGL_NO_CONTEXT)
            egl.eglDestroySurface(display, surface)
            egl.eglDestroyContext(display, context)
            egl.eglTerminate(display)
            renderer
        } catch (e: Throwable) { "unknown" }
    }

    fun reset() { cached = null }
}