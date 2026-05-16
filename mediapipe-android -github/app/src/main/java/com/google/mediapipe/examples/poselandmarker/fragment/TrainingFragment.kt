package com.google.mediapipe.examples.poselandmarker.fragment

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/fragment/TrainingFragment.kt
//
// 【关键修复与性能优化】
// 1. onPause 不再 close helper（修复崩溃）：仅 unbind camera 停止送帧；helper 销毁延迟到 onDestroyView
// 2. ImageAnalysis 启用 setOutputImageRotationEnabled(true)：相机硬件旋转，省去 Canvas Matrix 软件旋转 15-25ms
// 3. 移除 applyFirstLaunchConfigIfNeeded：完全用户自主选择，不替用户做选择
// 4. ImageReader queue depth 设为 2（默认）配合 STRATEGY_KEEP_ONLY_LATEST 充分利用大内存
// 5. inferenceExecutor 优先级 URGENT_DISPLAY，主线程更新节流到 200ms 一次

import android.Manifest
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import android.util.Size
import android.view.LayoutInflater
import android.view.Surface
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.fragment.app.viewModels
import androidx.lifecycle.lifecycleScope
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.mediapipe.examples.poselandmarker.DeviceCapability
import com.google.mediapipe.examples.poselandmarker.OverlayView
import com.google.mediapipe.examples.poselandmarker.PoseLandmarkerHelper
import com.google.mediapipe.examples.poselandmarker.R
import com.google.mediapipe.examples.poselandmarker.data.AppPreferences
import com.google.mediapipe.examples.poselandmarker.data.PoseFrameRepository
import com.google.mediapipe.examples.poselandmarker.databinding.FragmentTrainingBinding
import com.google.mediapipe.examples.poselandmarker.native.FitnessEngine
import com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto
import com.google.mediapipe.examples.poselandmarker.training.TrainingViewModel
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.vision.core.RunningMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

class TrainingFragment : Fragment(), PoseLandmarkerHelper.LandmarkerListener {

    companion object {
        private const val TAG = "TrainingFragment"
    }

    private var _binding: FragmentTrainingBinding? = null
    private val binding get() = _binding!!

    private val viewModel: TrainingViewModel by viewModels()

    @Volatile private var poseLandmarkerHelper: PoseLandmarkerHelper? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var preview: Preview? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var camera: Camera? = null

    private lateinit var inferenceExecutor: ExecutorService
    private lateinit var modelLoadExecutor: ExecutorService
    private lateinit var nativeExecutor: ExecutorService
    private val mainHandler = Handler(Looper.getMainLooper())

    private lateinit var repository: PoseFrameRepository
    private lateinit var appPreferences: AppPreferences

    private var engineHandle: Long = 0L
    private var frameIndex = 0
    private var calibHipX = 0f
    private var calibHipY = 0f
    private var calibHipZ = 0f
    private var bodyScale = 1f

    private var lensFacing = CameraSelector.LENS_FACING_BACK
    @Volatile private var isRecording = false
    private var sessionClosed = false

    @Volatile private var currentNumPoses = 1
    private var currentModel = PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_LITE
    private var currentDelegate = PoseLandmarkerHelper.DELEGATE_CPU
    private var currentDetectionConf = 0.5f
    private var currentTrackingConf = 0.5f
    private var currentPresenceConf = 0.5f
    private var currentInputResolution = PoseLandmarkerHelper.RESOLUTION_720P

    @Volatile private var settingsLoaded = false
    @Volatile private var deviceProfile: DeviceCapability.Profile? = null
    @Volatile private var isModelLoading = false

    @Volatile private var currentDisplayRotation: Int = Surface.ROTATION_0

    private val STILL_THRESHOLD_MS = 3000L
    private val STILL_MOVE_THRESHOLD = 0.015f
    private val STILL_CONFIRM_WINDOW = 10
    private var prevKeyLandmarks: FloatArray? = null
    private var stillStartTimeMs = -1L
    private var stillConsecutiveFrames = 0
    private var stillTriggered = false

    private var fpsFrameCount = 0
    private var fpsWindowStartMs = 0L
    private var currentFps = 0f

    private var lastDetectedAction = ""
    private var lastActionConfidence = 0f

    private var actualImageWidth = 0
    private var actualImageHeight = 0
    private var trailTimeoutSec = 60

    @Volatile private var latestNativeReport: FitnessEngine.DeviationReport? = null
    @Volatile private var latestCycleState: FitnessEngine.CycleState? = null

    private var lastToastMs = 0L
    private var lastToastMsg = ""
    private val TOAST_THROTTLE_MS = 5000L

    private var lastUiUpdateMs = 0L
    private val UI_UPDATE_INTERVAL_MS = 200L

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            viewModel.updatePermission(granted)
            if (granted) {
                _binding?.viewFinder?.post { setupCamera() }
            } else {
                showThrottledToast("需要相机权限以进行姿态分析", Toast.LENGTH_LONG)
            }
        }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentTrainingBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        appPreferences = AppPreferences(requireContext())
        repository = PoseFrameRepository(requireContext())

        // 推理线程：URGENT_DISPLAY 优先级（OS 层 nice=-8）
        inferenceExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r, "InferenceThread").apply {
                priority = Thread.MAX_PRIORITY
            }
        }
        modelLoadExecutor = Executors.newSingleThreadExecutor()
        nativeExecutor = Executors.newSingleThreadExecutor()

        currentDisplayRotation = getActivityRotation()
        Log.i(TAG, "Initial display rotation: $currentDisplayRotation")

        initUi()

        viewLifecycleOwner.lifecycleScope.launch {
            ensureDisclaimerOnce()
            loadSettingsFromPrefs()
            ensureCameraPermission()
        }
    }

    /**
     * 关键修复：onPause 不 close helper，仅 unbind camera 停止送帧。
     * 避免 detectAsync 与 close 的竞态导致 SIGSEGV。
     * helper 真正的释放放到 onDestroyView。
     */
    override fun onPause() {
        super.onPause()
        try {
            cameraProvider?.unbindAll()
            imageAnalyzer?.clearAnalyzer()
        } catch (_: Exception) {}
    }

    /**
     * onResume 时如果 helper 仍然存活，仅需要重新 bind camera。
     * 否则等首次 setupCamera 完成。
     */
    override fun onResume() {
        super.onResume()
        val helper = poseLandmarkerHelper
        if (helper != null && !helper.isClose() && cameraProvider != null) {
            bindCameraUseCases()
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        val newRot = getActivityRotation()
        if (newRot != currentDisplayRotation) {
            Log.i(TAG, "Display rotation changed: $currentDisplayRotation → $newRot")
            currentDisplayRotation = newRot
            imageAnalyzer?.targetRotation = newRot
            preview?.targetRotation = newRot
        }
    }

    override fun onDestroyView() {
        // 第1步：同步保存会话数据（必须在 cleanup 之前完成）
        saveSessionSync()

        // 第2步：释放所有硬件和原生资源
        releaseAllResources()

        // 第3步：清理 repository 内存（帧列表已在 endSession.finally 中清空，此处为安全兜底）
        try { repository.cleanup() } catch (_: Exception) {}

        // 第4步：关闭线程池
        try { inferenceExecutor.shutdown() } catch (_: Exception) {}
        try { modelLoadExecutor.shutdown() } catch (_: Exception) {}
        try { nativeExecutor.shutdown() } catch (_: Exception) {}

        _binding = null
        super.onDestroyView()
    }

    private fun initUi() {
        val b = _binding ?: return
        b.overlay.setPreviewScaleType(OverlayView.ScaleType.FILL_CENTER)
        b.overlay.enablePersistentHistory = false
        b.overlay.trailEnabled = true
        b.overlay.setTrailWindowSeconds(trailTimeoutSec)

        b.switchShowTrail.setOnCheckedChangeListener { _, checked ->
            b.overlay.trailEnabled = checked
            b.overlay.invalidate()
        }
        b.switchSimplify.setOnCheckedChangeListener { _, checked ->
            b.overlay.setSimplifyMode(checked)
        }
        b.btnSwitchCamera.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK)
                CameraSelector.LENS_FACING_FRONT else CameraSelector.LENS_FACING_BACK
            Log.i(TAG, "Camera lens switched to ${if (lensFacing == CameraSelector.LENS_FACING_BACK) "BACK" else "FRONT"}")
            rebuildHelperAndCamera(currentNumPoses)
        }
        b.switchMultiPose.setOnCheckedChangeListener { _, checked ->
            currentNumPoses = if (checked) 2 else 1
            showThrottledToast(if (checked) "开启双人检测" else "切换单人检测")
            rebuildHelperAndCamera(currentNumPoses)
        }
        b.btnSetTrailTimeout.setOnClickListener {
            val options = arrayOf("30秒", "60秒（默认）", "120秒", "300秒", "永不清除")
            val values = intArrayOf(30, 60, 120, 300, Int.MAX_VALUE)
            MaterialAlertDialogBuilder(requireContext())
                .setTitle("设置历史点位保留时长")
                .setItems(options) { _, which ->
                    trailTimeoutSec = values[which]
                    b.overlay.setTrailWindowSeconds(trailTimeoutSec)
                    b.tvTrailTimeout.text = "历史点位保留：${options[which]}"
                }.show()
        }
        b.overlay.updateStatusText("请站入画面，保持静止 3s 后将自动开始记录...", false)
    }

    private fun getActivityRotation(): Int = try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            requireActivity().display?.rotation ?: Surface.ROTATION_0
        } else {
            @Suppress("DEPRECATION")
            requireActivity().windowManager.defaultDisplay.rotation
        }
    } catch (_: Throwable) { Surface.ROTATION_0 }

    private fun showThrottledToast(msg: String, duration: Int = Toast.LENGTH_SHORT) {
        val now = System.currentTimeMillis()
        if (msg == lastToastMsg && now - lastToastMs < TOAST_THROTTLE_MS) return
        lastToastMs = now
        lastToastMsg = msg
        try { Toast.makeText(requireContext(), msg, duration).show() } catch (_: Exception) {}
    }

    private suspend fun ensureDisclaimerOnce() {
        if (!appPreferences.disclaimerShown.first()) {
            withContext(Dispatchers.Main) {
                MaterialAlertDialogBuilder(requireContext())
                    .setTitle(getString(R.string.disclaimer_title))
                    .setMessage(getString(R.string.disclaimer_content))
                    .setCancelable(false)
                    .setPositiveButton("我已知晓") { _, _ ->
                        viewLifecycleOwner.lifecycleScope.launch {
                            appPreferences.setDisclaimerShown(true)
                            viewModel.acceptDisclaimer()
                        }
                    }.show()
            }
        } else {
            viewModel.acceptDisclaimer()
        }
    }

    private suspend fun loadSettingsFromPrefs() {
        try {
            val snapshot = appPreferences.getSnapshot()
            currentModel = snapshot.model
            currentDelegate = snapshot.delegate
            currentDetectionConf = snapshot.detectionConf
            currentTrackingConf = snapshot.trackingConf
            currentPresenceConf = snapshot.presenceConf
            currentInputResolution = snapshot.inputResolution
            settingsLoaded = true

            val mName = when (currentModel) {
                PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_LITE -> "Lite"
                PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_HEAVY -> "Heavy"
                else -> "Full"
            }
            val dName = if (currentDelegate == PoseLandmarkerHelper.DELEGATE_GPU) "GPU" else "CPU"
            val rName = when (currentInputResolution) {
                PoseLandmarkerHelper.RESOLUTION_720P -> "720P"
                PoseLandmarkerHelper.RESOLUTION_480P -> "480P"
                else -> "1080P"
            }
            Log.i(TAG, "Settings loaded: model=$mName, delegate=$dName, resolution=$rName")

            withContext(Dispatchers.Main) {
                _binding?.tvCurrentModelInfo?.text =
                    "模型:$mName | $dName | 输入:$rName | 检测:${"%.1f".format(currentDetectionConf)}"
            }
        } catch (e: Exception) {
            Log.e(TAG, "loadSettingsFromPrefs failed: ${e.message}", e)
            settingsLoaded = true
        }
    }

    private fun ensureCameraPermission() {
        val granted = ContextCompat.checkSelfPermission(
            requireContext(), Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        viewModel.updatePermission(granted)
        if (granted) _binding?.viewFinder?.post { setupCamera() }
        else requestPermissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun setupCamera() {
        if (!settingsLoaded) {
            _binding?.viewFinder?.postDelayed({ setupCamera() }, 100)
            return
        }
        val future = ProcessCameraProvider.getInstance(requireContext())
        future.addListener({
            cameraProvider = future.get()
            _binding?.tvFeedback?.text = "模型加载中，请稍候..."
            _binding?.tvFeedback?.visibility = View.VISIBLE

            loadModelAsync(currentNumPoses) {
                bindCameraUseCases()
                initEngine()
                updateDeviceInfo()  // ← 改为此方法名
                _binding?.viewFinder?.previewStreamState?.observe(viewLifecycleOwner) { state ->
                    if (state == PreviewView.StreamState.STREAMING) recalcOverlayTransform()
                }
                _binding?.overlay?.updateStatusText("请站入画面，保持静止 3s 后将自动开始记录...", false)
            }
        }, ContextCompat.getMainExecutor(requireContext()))
    }

    private fun loadModelAsync(poses: Int, onComplete: () -> Unit) {
        if (isModelLoading) return
        isModelLoading = true
        modelLoadExecutor.execute {
            try {
                Process.setThreadPriority(Process.THREAD_PRIORITY_FOREGROUND)
            } catch (_: Throwable) {}
            try { createHelperSync(poses) } catch (e: Exception) {
                Log.e(TAG, "createHelperSync failed: ${e.message}", e)
            } finally { isModelLoading = false }
            mainHandler.post { if (isAdded) onComplete() }
        }
    }

    private fun createHelperSync(poses: Int) {
        try { poseLandmarkerHelper?.clearPoseLandmarker() } catch (_: Exception) {}
        poseLandmarkerHelper = PoseLandmarkerHelper(
            context = requireContext(),
            runningMode = RunningMode.LIVE_STREAM,
            minPoseDetectionConfidence = currentDetectionConf,
            minPoseTrackingConfidence = currentTrackingConf,
            minPosePresenceConfidence = currentPresenceConf,
            currentDelegate = currentDelegate,
            currentModel = currentModel,
            numPoses = poses.coerceIn(1, 4),
            inputResolutionMode = currentInputResolution,
            listener = this@TrainingFragment
        )
    }

    private fun buildResolutionSelector(): ResolutionSelector {
        val size = when (currentInputResolution) {
            PoseLandmarkerHelper.RESOLUTION_480P -> Size(640, 480)
            PoseLandmarkerHelper.RESOLUTION_720P -> Size(960, 720)
            else -> Size(1440, 1080)
        }
        return ResolutionSelector.Builder()
            .setResolutionStrategy(
                ResolutionStrategy(
                    size,
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                )
            )
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .build()
    }

    /**
     * 性能关键：ImageAnalysis 启用 setOutputImageRotationEnabled(true)。
     * - 让 CameraX 在硬件层做旋转（OpenGL 离屏），省去应用层 Canvas Matrix 软件旋转
     * - 启用后 ImageProxy.imageInfo.rotationDegrees=0，width/height 已 swap 为 upright
     * - 节省 15-25ms/帧（720P 软件旋转开销）
     */
    private fun bindCameraUseCases() {
        val provider = cameraProvider ?: return

        val cameraSelector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
        val resolutionSelector = buildResolutionSelector()

        currentDisplayRotation = getActivityRotation()

        preview = Preview.Builder()
            .setResolutionSelector(resolutionSelector)
            .setTargetRotation(currentDisplayRotation)
            .build()
            .also { it.setSurfaceProvider(_binding?.viewFinder?.surfaceProvider) }

        imageAnalyzer = ImageAnalysis.Builder()
            .setResolutionSelector(resolutionSelector)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setOutputImageRotationEnabled(true)  // 关键性能优化
            .setTargetRotation(currentDisplayRotation)
            .build()
            .also { analyzer ->
                analyzer.setAnalyzer(inferenceExecutor) { imageProxy ->
                    try {
                        val helper = poseLandmarkerHelper
                        if (helper != null && !helper.isClose()) {
                            val isFront = lensFacing == CameraSelector.LENS_FACING_FRONT
                            helper.detectLiveStream(imageProxy, isFront)
                        }
                    } finally {
                        imageProxy.close()
                    }
                }
            }

        try {
            provider.unbindAll()
            camera = provider.bindToLifecycle(
                this, cameraSelector, preview, imageAnalyzer
            )
            Log.i(TAG, "═══ Camera Bound ═══")
            Log.i(TAG, "  display_rotation : $currentDisplayRotation")
            Log.i(TAG, "  lens             : ${if (lensFacing == CameraSelector.LENS_FACING_BACK) "BACK" else "FRONT"}")
            Log.i(TAG, "  rotation_enabled : true (硬件旋转)")
            Log.i(TAG, "  view_size        : ${_binding?.viewFinder?.width}x${_binding?.viewFinder?.height}")
            Log.i(TAG, "═══════════════════════")
        } catch (e: Exception) {
            Log.e(TAG, "bindCameraUseCases failed", e)
        }
    }

    private fun rebuildHelperAndCamera(poses: Int) {
        try { imageAnalyzer?.clearAnalyzer() } catch (_: Exception) {}
        _binding?.tvFeedback?.text = "正在切换检测模式，请稍候..."
        _binding?.tvFeedback?.visibility = View.VISIBLE
        loadModelAsync(poses) {
            bindCameraUseCases()
            _binding?.overlay?.updateStatusText("请站入画面，保持静止 3s 后将自动开始记录...", false)
        }
    }

    private fun recalcOverlayTransform() {
        if (actualImageWidth <= 0 || actualImageHeight <= 0) return
        _binding?.overlay?.setActualImageSize(actualImageWidth, actualImageHeight)
    }

    /**
     * 显示当前配置信息（非警告，纯展示）
     * 移除了所有"设备能力不足"警告逻辑 —— 用户的选择是最终决定
     */
    private fun updateDeviceInfo() {
        val b = _binding ?: return
        val mName = when (currentModel) {
            PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_LITE -> "Lite"
            PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_HEAVY -> "Heavy"
            else -> "Full"
        }
        val dName = if (currentDelegate == PoseLandmarkerHelper.DELEGATE_GPU) "GPU" else "CPU"
        val rName = when (currentInputResolution) {
            PoseLandmarkerHelper.RESOLUTION_720P -> "720P"
            PoseLandmarkerHelper.RESOLUTION_480P -> "480P"
            else -> "1080P"
        }
        val actualDelegate = poseLandmarkerHelper?.getActualDelegate() ?: dName
        b.tvWarning.text = "模型:$mName | 推理:$actualDelegate | 输入:$rName"
        b.tvWarning.visibility = View.VISIBLE
    }

    private fun initEngine() {
        if (engineHandle != 0L) return
        engineHandle = try {
            FitnessEngine.nativeInit(viewModel.uiState.value.actionName)
        } catch (e: Exception) {
            Log.e(TAG, "FitnessEngine.nativeInit failed: ${e.message}", e)
            0L
        }
    }

    override fun onResults(resultBundle: PoseLandmarkerHelper.ResultBundle) {
        mainHandler.post {
            if (_binding == null) return@post
            onResultsOnUiThread(resultBundle)
        }
    }

    override fun onError(error: String, errorCode: Int) {
        mainHandler.post {
            if (_binding == null) return@post
            showThrottledToast(error)
            if (errorCode == PoseLandmarkerHelper.GPU_ERROR &&
                currentDelegate == PoseLandmarkerHelper.DELEGATE_GPU) {
                Log.w(TAG, "GPU error, falling back to CPU once")
                currentDelegate = PoseLandmarkerHelper.DELEGATE_CPU
                viewLifecycleOwner.lifecycleScope.launch {
                    try { appPreferences.setDelegate(PoseLandmarkerHelper.DELEGATE_CPU) } catch (_: Exception) {}
                }
                rebuildHelperAndCamera(currentNumPoses)
            }
        }
    }

    private fun onResultsOnUiThread(resultBundle: PoseLandmarkerHelper.ResultBundle) {
        val b = _binding ?: return
        val nowMs = SystemClock.uptimeMillis()
        fpsFrameCount++
        if (fpsWindowStartMs == 0L) fpsWindowStartMs = nowMs
        val windowMs = nowMs - fpsWindowStartMs
        if (windowMs >= 1000L) {
            currentFps = fpsFrameCount * 1000f / windowMs
            fpsFrameCount = 0
            fpsWindowStartMs = nowMs
        }

        val fps = currentFps
        val inferMs = resultBundle.inferenceTime
        val result = resultBundle.results.firstOrNull() ?: return
        val rawW = resultBundle.inputImageWidth
        val rawH = resultBundle.inputImageHeight

        if (rawW > 0 && rawH > 0 &&
            (actualImageWidth != rawW || actualImageHeight != rawH)) {
            actualImageWidth = rawW
            actualImageHeight = rawH
            b.overlay.setActualImageSize(rawW, rawH)
            Log.d(TAG, "Image size updated: ${rawW}x${rawH} (rotation=${resultBundle.rotationDegrees}°)")
        }

        b.overlay.setResults(
            result = result,
            inputImageWidth = rawW,
            inputImageHeight = rawH,
            isFrontCamera = lensFacing == CameraSelector.LENS_FACING_FRONT
        )

        val landmarkList: List<NormalizedLandmark>? = result.landmarks().firstOrNull()
        if (landmarkList.isNullOrEmpty()) {
            if (!stillTriggered) {
                stillStartTimeMs = -1L
                stillConsecutiveFrames = 0
                prevKeyLandmarks = null
                updateOverlayStatusThrottled("未检测到人体，请完整站入画面", false, nowMs)
            }
            if (nowMs - lastUiUpdateMs >= UI_UPDATE_INTERVAL_MS) {
                b.tvMetrics.text = "${fps.toInt()} fps | 推理 ${inferMs}ms | 周期:0 | 准备"
                lastUiUpdateMs = nowMs
            }
            return
        }

        val arrays = FitnessEngine.landmarksToFloatArrays(landmarkList)
        val coords = arrays.first
        val vis = arrays.second

        if (!stillTriggered) {
            val keyPts = extractKeyPoints(coords)
            val prev = prevKeyLandmarks
            val isStill = if (prev != null && prev.size == keyPts.size) {
                var maxDiff = 0f
                for (i in keyPts.indices) maxDiff = maxOf(maxDiff, abs(keyPts[i] - prev[i]))
                maxDiff < STILL_MOVE_THRESHOLD
            } else false
            prevKeyLandmarks = keyPts.copyOf()

            if (isStill) {
                stillConsecutiveFrames++
                if (stillConsecutiveFrames >= STILL_CONFIRM_WINDOW) {
                    if (stillStartTimeMs < 0L) stillStartTimeMs = SystemClock.elapsedRealtime()
                    val elapsedMs = SystemClock.elapsedRealtime() - stillStartTimeMs
                    val remaining = ((STILL_THRESHOLD_MS - elapsedMs) / 1000L).coerceAtLeast(0L)
                    if (elapsedMs >= STILL_THRESHOLD_MS) {
                        stillTriggered = true
                        stillStartTimeMs = -1L
                        stillConsecutiveFrames = 0
                        prevKeyLandmarks = null
                        triggerVibration()
                        startRecordingSession()
                    } else {
                        updateOverlayStatusThrottled("✋ 保持静止 ${remaining}s 后自动开始记录...", false, nowMs)
                    }
                } else {
                    updateOverlayStatusThrottled("检测到人物，稳定中...", false, nowMs)
                }
            } else {
                stillStartTimeMs = -1L
                stillConsecutiveFrames = 0
                updateOverlayStatusThrottled("检测到人物 → 保持静止 3s 后自动记录", false, nowMs)
            }
        }

        if (isRecording) {
            persistFrameDirect(coords, vis)
            frameIndex++
        }

        if (landmarkList.size >= 25) {
            calibHipX = (landmarkList[23].x() + landmarkList[24].x()) / 2f
            calibHipY = (landmarkList[23].y() + landmarkList[24].y()) / 2f
            calibHipZ = (landmarkList[23].z() + landmarkList[24].z()) / 2f
            bodyScale = maxOf(1e-4f,
                abs(((landmarkList[11].y() + landmarkList[12].y()) / 2f) - calibHipY))
        }

        if (nowMs - lastUiUpdateMs >= UI_UPDATE_INTERVAL_MS) {
            updateUiWithNativeResult(b, fps, inferMs, latestNativeReport, latestCycleState)
            lastUiUpdateMs = nowMs
        }

        if (engineHandle != 0L) {
            val coordsCopy = coords.copyOf()
            val visCopy = vis.copyOf()
            val tsNs = System.nanoTime()
            val handle = engineHandle
            nativeExecutor.execute {
                try {
                    val raw = FitnessEngine.nativeProcessFrame(handle, coordsCopy, visCopy, tsNs)
                    val report = FitnessEngine.parseDeviationReport(raw)
                    val cycleRaw = FitnessEngine.nativeGetCycleState(handle)
                    val cycle = FitnessEngine.parseCycleState(cycleRaw)
                    latestNativeReport = report
                    latestCycleState = cycle
                    viewModel.updateCycleState(
                        cycle?.phase ?: 0,
                        cycle?.cycleCount ?: 0,
                        cycle?.phaseProgress ?: 0f
                    )
                } catch (_: Exception) {}
            }
        }
    }

    private fun updateUiWithNativeResult(
        b: FragmentTrainingBinding,
        fps: Float,
        inferMs: Long,
        report: FitnessEngine.DeviationReport?,
        cycleState: FitnessEngine.CycleState?
    ) {
        if (report != null && report.actionConfidence > 0.8f && report.detectedAction.isNotBlank()) {
            if (report.detectedAction != lastDetectedAction) {
                lastDetectedAction = report.detectedAction
                lastActionConfidence = report.actionConfidence
                val displayName = FitnessEngine.actionDisplayName(report.detectedAction)
                b.tvAiAction.text = "AI识别：$displayName（${(report.actionConfidence * 100).toInt()}%）"
                b.tvAiAction.visibility = View.VISIBLE
            }
        } else if (report?.detectedAction.isNullOrBlank()) {
            b.tvAiAction.visibility = View.GONE
        }

        val score = report?.overallScore ?: -1f
        b.overlay.consistencyScore = if (isRecording && score >= 0f) score else -1f

        if (isRecording) {
            val feedback = when {
                report?.errorMessage?.isNotBlank() == true -> "⚠ ${report.errorMessage}"
                score >= 0f -> "✓ 录制中 $frameIndex 帧 | 一致性: ${(score * 100).toInt()}%"
                else -> "✓ 录制中 | $frameIndex 帧"
            }
            b.tvFeedback.text = feedback
            b.tvFeedback.visibility = View.VISIBLE
            b.tvRecordingIndicator.visibility = View.VISIBLE
            viewModel.updateFeedback(feedback)
        }

        val phaseText = when (cycleState?.phase ?: 0) {
            1 -> "向心"; 2 -> "离心"; 3 -> "顶峰"; else -> "准备"
        }
        b.tvMetrics.text = "${fps.toInt()} fps | 推理 ${inferMs}ms | 周期:${cycleState?.cycleCount ?: 0} | $phaseText"
        viewModel.updateInferenceTime(inferMs)
    }

    private fun extractKeyPoints(coords: FloatArray): FloatArray {
        if (coords.size < 99) return FloatArray(12)
        return floatArrayOf(
            coords[11 * 3], coords[11 * 3 + 1],
            coords[12 * 3], coords[12 * 3 + 1],
            coords[23 * 3], coords[23 * 3 + 1],
            coords[24 * 3], coords[24 * 3 + 1],
            coords[25 * 3], coords[25 * 3 + 1],
            coords[26 * 3], coords[26 * 3 + 1]
        )
    }

    @Suppress("DEPRECATION")
    private fun triggerVibration() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                requireContext().getSystemService(VibratorManager::class.java)?.defaultVibrator
                    ?.vibrate(VibrationEffect.createOneShot(300, VibrationEffect.DEFAULT_AMPLITUDE))
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                requireContext().getSystemService(Vibrator::class.java)
                    ?.vibrate(VibrationEffect.createOneShot(300, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                requireContext().getSystemService(Vibrator::class.java)?.vibrate(300)
            }
        } catch (_: Exception) {}
    }

    private fun startRecordingSession() {
        if (isRecording || sessionClosed) return
        isRecording = true
        val b = _binding ?: return
        b.overlay.enablePersistentHistory = true
        b.overlay.setTrailWindowSeconds(trailTimeoutSec)

        val actionName = if (lastDetectedAction.isNotBlank() && lastActionConfidence > 0.8f)
            lastDetectedAction else viewModel.uiState.value.actionName
        val modelVersionName = when (currentModel) {
            PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_LITE -> "pose_landmarker_lite.task"
            PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_HEAVY -> "pose_landmarker_heavy.task"
            else -> "pose_landmarker_full.task"
        }

        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            try {
                repository.startSession(actionName, modelVersionName)
                withContext(Dispatchers.Main) {
                    viewModel.updateRunning(true)
                    sessionClosed = false
                    _binding?.overlay?.updateStatusText("✓ 录制已开始，开始运动吧！", true)
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    showThrottledToast("开始记录失败: ${e.message}")
                }
                isRecording = false
                stillTriggered = false
                _binding?.overlay?.enablePersistentHistory = false
            }
        }
    }

    private fun persistFrameDirect(coords: FloatArray, vis: FloatArray) {
        try {
            val builder = PoseFrameProto.PoseFrame.newBuilder()
                .setFrameIndex(frameIndex)
                .setTimestampNs(System.nanoTime())
            for (i in 0 until 33) {
                builder.addLandmarks(
                    PoseFrameProto.Landmark3D.newBuilder()
                        .setX(coords[i * 3])
                        .setY(coords[i * 3 + 1])
                        .setZ(coords[i * 3 + 2])
                        .setVisibility(vis[i])
                        .build()
                )
            }
            repository.appendFrame(builder.build())
        } catch (_: Exception) {}
    }

    private fun updateOverlayStatusThrottled(text: String, recording: Boolean, nowMs: Long) {
        if (nowMs - lastUiUpdateMs < UI_UPDATE_INTERVAL_MS) return
        _binding?.overlay?.updateStatusText(text, recording)
    }

    private fun releaseAllResources() {
        try { cameraProvider?.unbindAll() } catch (_: Exception) {}
        try { imageAnalyzer?.clearAnalyzer() } catch (_: Exception) {}
        try {
            poseLandmarkerHelper?.clearPoseLandmarker()
            poseLandmarkerHelper = null
        } catch (_: Exception) {}

        if (engineHandle != 0L) {
            try { FitnessEngine.nativeDestroy(engineHandle) } catch (_: Exception) {}
            engineHandle = 0L
        }

        latestNativeReport = null
        latestCycleState = null
        viewModel.updateRunning(false)
        isRecording = false
        stillStartTimeMs = -1L
        stillConsecutiveFrames = 0
        prevKeyLandmarks = null
        stillTriggered = false
        fpsFrameCount = 0
        fpsWindowStartMs = 0L
        currentFps = 0f
        lastUiUpdateMs = 0L
        _binding?.overlay?.enablePersistentHistory = false
        _binding?.overlay?.consistencyScore = -1f
    }
    private fun saveSessionSync() {
        if (!isRecording || sessionClosed) return
        if (!::repository.isInitialized) return

        sessionClosed = true
        isRecording = false

        Log.i(TAG, "saveSessionSync: saving session, frameIndex=$frameIndex")

        try {
            runBlocking {
                withTimeout(5000L) {
                    repository.endSession(calibHipX, calibHipY, calibHipZ, bodyScale)
                }
            }
            Log.i(TAG, "saveSessionSync: session saved successfully")
        } catch (e: Exception) {
            Log.e(TAG, "saveSessionSync failed: ${e.message}", e)
            // 兜底：尝试 markSessionInterrupted
            try {
                runBlocking {
                    withTimeout(3000L) {
                        repository.markSessionInterrupted(calibHipX, calibHipY, calibHipZ, bodyScale)
                    }
                }
            } catch (e2: Exception) {
                Log.e(TAG, "saveSessionSync fallback also failed: ${e2.message}")
            }
        }
    }
}