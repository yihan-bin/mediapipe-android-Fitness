package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/TrainingActivity.kt
//
// 【P0 性能优化】训练 Activity 启动优化
// 1. 屏幕常亮（防止亮度降低导致 CPU 降频）
// 2. 关闭进入/退出动画（减少 GPU 占用）
// 3. CPU WakeLock 保持运行频率
// 4. 主线程优先级提升

import android.os.Bundle
import android.os.PowerManager
import android.os.Process
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import com.google.mediapipe.examples.poselandmarker.databinding.ActivityTrainingBinding

class TrainingActivity : AppCompatActivity() {

    private lateinit var binding: ActivityTrainingBinding
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // ============================================================
        // 1. 屏幕常亮（防止亮度降低导致 CPU 降频）
        // ============================================================
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // ============================================================
        // 2. 关闭进入/退出动画（减少 GPU 占用）
        // ============================================================
        overridePendingTransition(0, 0)

        // ============================================================
        // 3. 主线程优先级提升
        // ============================================================
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_FOREGROUND)
            android.util.Log.d("TrainingActivity", "Main thread priority set to FOREGROUND")
        } catch (e: Throwable) {
            android.util.Log.w("TrainingActivity", "setThreadPriority failed: ${e.message}")
        }

        binding = ActivityTrainingBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // ============================================================
        // 4. CPU WakeLock 保持运行频率
        // ============================================================
        try {
            val pm = getSystemService(POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(
                PowerManager.PARTIAL_WAKE_LOCK,
                "FitnessApp:InferenceLock"
            ).also {
                it.setReferenceCounted(false)
                it.acquire(30 * 60 * 1000L) // 最长30分钟
            }
            android.util.Log.d("TrainingActivity", "WakeLock acquired (max 30min)")
        } catch (e: Exception) {
            android.util.Log.w("TrainingActivity", "WakeLock failed: ${e.message}")
        }

        if (savedInstanceState == null) {
            supportFragmentManager.beginTransaction()
                .replace(
                    R.id.training_container,
                    com.google.mediapipe.examples.poselandmarker.fragment.TrainingFragment()
                )
                .commitNow()
        }
    }

    override fun onDestroy() {
        try {
            wakeLock?.let { if (it.isHeld) it.release() }
            wakeLock = null
            android.util.Log.d("TrainingActivity", "WakeLock released")
        } catch (e: Exception) {
            android.util.Log.w("TrainingActivity", "WakeLock release failed: ${e.message}")
        }
        super.onDestroy()
    }
}