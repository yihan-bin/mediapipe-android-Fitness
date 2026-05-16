package com.google.mediapipe.examples.poselandmarker.fragment

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import com.google.mediapipe.examples.poselandmarker.PoseLandmarkerHelper
import com.google.mediapipe.examples.poselandmarker.data.AppPreferences
import com.google.mediapipe.examples.poselandmarker.data.PoseFrameRepository
import com.google.mediapipe.examples.poselandmarker.databinding.FragmentGalleryBinding
import com.google.mediapipe.tasks.vision.core.RunningMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

class GalleryFragment : Fragment(), PoseLandmarkerHelper.LandmarkerListener {

    enum class MediaType { IMAGE, VIDEO, UNKNOWN }

    private var _binding: FragmentGalleryBinding? = null
    private val binding get() = _binding!!

    private lateinit var appPreferences: AppPreferences
    private var prefSnapshot: AppPreferences.Snapshot? = null

    private lateinit var backgroundExecutor: ScheduledExecutorService
    private var repository: PoseFrameRepository? = null

    private var lastInferenceSessionId: String? = null
    private var lastInferenceActionName: String = "squat"
    private var lastModelVersion: String = "pose_landmarker_full.task"

    private val getContent =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            uri?.let {
                when (val type = loadMediaType(it)) {
                    MediaType.IMAGE -> runDetectionOnImage(it)
                    MediaType.VIDEO -> runDetectionOnVideo(it)
                    MediaType.UNKNOWN -> {
                        updateDisplayView(type)
                        Toast.makeText(requireContext(), "不支持的文件类型", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?
    ): View {
        _binding = FragmentGalleryBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        appPreferences = AppPreferences(requireContext())
        repository = PoseFrameRepository(requireContext())

        lifecycleScope.launch {
            prefSnapshot = appPreferences.getSnapshot()
        }

        binding.fabGetContent.setOnClickListener {
            getContent.launch(arrayOf("image/*", "video/*"))
        }

        binding.switchShowTrail.setOnCheckedChangeListener { _, checked ->
            binding.overlay.enablePersistentHistory = checked
            binding.overlay.trailEnabled = checked
            binding.overlay.invalidate()
        }

        binding.switchSimplify.setOnCheckedChangeListener { _, checked ->
            binding.overlay.setSimplifyMode(checked)
        }

        binding.btnSaveAsReference.setOnClickListener { showSaveReferenceDialog() }
        binding.btnSaveAsReference.isEnabled = false
        updateInferenceTimeText(0)
    }

    override fun onPause() {
        binding.overlay.clear()
        if (binding.videoView.isPlaying) binding.videoView.stopPlayback()
        binding.videoView.visibility = View.GONE
        super.onPause()
    }

    private fun updateInferenceTimeText(ms: Long) {
        _binding?.tvInferenceTime?.text = if (ms > 0) "推理耗时: ${ms}ms" else ""
    }

    private fun currentModel(): Int = prefSnapshot?.model ?: PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_FULL
    private fun currentDelegate(): Int = prefSnapshot?.delegate ?: PoseLandmarkerHelper.DELEGATE_CPU
    private fun currentDetConf(): Float = prefSnapshot?.detectionConf ?: 0.5f
    private fun currentTrkConf(): Float = prefSnapshot?.trackingConf ?: 0.5f
    private fun currentPreConf(): Float = prefSnapshot?.presenceConf ?: 0.5f
    private fun currentResMode(): Int = prefSnapshot?.inputResolution ?: PoseLandmarkerHelper.RESOLUTION_1080P

    private fun modelVersionName(): String = when (currentModel()) {
        PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_LITE  -> "pose_landmarker_lite.task"
        PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_HEAVY -> "pose_landmarker_heavy.task"
        else -> "pose_landmarker_full.task"
    }

    private fun runDetectionOnImage(uri: Uri) {
        setUiEnabled(false)
        binding.progress.visibility = View.VISIBLE
        binding.tvPlaceholder.visibility = View.GONE
        if (!::backgroundExecutor.isInitialized || backgroundExecutor.isShutdown) {
            backgroundExecutor = Executors.newSingleThreadScheduledExecutor()
        }
        updateDisplayView(MediaType.IMAGE)

        backgroundExecutor.execute {
            try {
                val bitmap = loadBitmap(uri)
                activity?.runOnUiThread { binding.imageResult.setImageBitmap(bitmap) }

                lastModelVersion = modelVersionName()

                val helper = PoseLandmarkerHelper(
                    context = requireContext(),
                    runningMode = RunningMode.IMAGE,
                    minPoseDetectionConfidence = currentDetConf(),
                    minPoseTrackingConfidence = currentTrkConf(),
                    minPosePresenceConfidence = currentPreConf(),
                    currentDelegate = currentDelegate(),
                    currentModel = currentModel(),
                    inputResolutionMode = currentResMode()
                )
                val result = helper.detectImage(bitmap)
                helper.clearPoseLandmarker()

                if (result != null) {
                    saveGalleryInferenceResult(result, bitmap.height, bitmap.width)
                    activity?.runOnUiThread {
                        val b = _binding ?: return@runOnUiThread
                        b.overlay.enablePersistentHistory = b.switchShowTrail.isChecked

                        // 同步采用最新的 Overlay API (由于默认参数 isFrontCamera = false, 故匹配图片场景)
                        b.overlay.setResults(result.results[0], bitmap.height, bitmap.width, RunningMode.IMAGE)

                        b.progress.visibility = View.GONE
                        setUiEnabled(true)
                        updateInferenceTimeText(result.inferenceTime)
                        b.btnSaveAsReference.isEnabled = true
                    }
                } else {
                    activity?.runOnUiThread {
                        _binding?.progress?.visibility = View.GONE; setUiEnabled(true)
                        Toast.makeText(requireContext(), "未检测到人体姿态", Toast.LENGTH_SHORT).show()
                    }
                }
            } catch (e: Exception) {
                activity?.runOnUiThread {
                    _binding?.progress?.visibility = View.GONE; setUiEnabled(true)
                    Toast.makeText(requireContext(), "图片处理失败: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    @Suppress("DEPRECATION")
    private fun loadBitmap(uri: Uri): Bitmap {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(requireActivity().contentResolver, uri)) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE; decoder.isMutableRequired = true
            }
        } else MediaStore.Images.Media.getBitmap(requireActivity().contentResolver, uri).copy(Bitmap.Config.ARGB_8888, true)
    }

    private fun saveGalleryInferenceResult(result: PoseLandmarkerHelper.ResultBundle, imageHeight: Int, imageWidth: Int) {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val repo = repository ?: return@launch
                val sessionId = repo.startSession(lastInferenceActionName, lastModelVersion)
                result.results.firstOrNull()?.landmarks()?.firstOrNull()?.let { landmarks ->
                    val builder = com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto.PoseFrame.newBuilder().setFrameIndex(0).setTimestampNs(System.nanoTime())
                    for (i in 0 until minOf(33, landmarks.size)) {
                        val lm = landmarks[i]
                        builder.addLandmarks(com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto.Landmark3D.newBuilder().setX(lm.x()).setY(lm.y()).setZ(lm.z()).setVisibility(lm.visibility().orElse(0f)).build())
                    }
                    repo.appendFrame(builder.build())
                }
                val landmarks = result.results.firstOrNull()?.landmarks()?.firstOrNull()
                val hipX = if (landmarks != null && landmarks.size >= 25) (landmarks[23].x() + landmarks[24].x()) / 2f else 0f
                val hipY = if (landmarks != null && landmarks.size >= 25) (landmarks[23].y() + landmarks[24].y()) / 2f else 0f
                val hipZ = if (landmarks != null && landmarks.size >= 25) (landmarks[23].z() + landmarks[24].z()) / 2f else 0f
                val scale = if (landmarks != null && landmarks.size >= 13) kotlin.math.abs(((landmarks[11].y() + landmarks[12].y()) / 2f) - hipY).coerceAtLeast(1e-4f) else 1f
                repo.endSession(hipX, hipY, hipZ, scale)
                lastInferenceSessionId = sessionId
            } catch (_: Exception) {}
        }
    }

    private fun showSaveReferenceDialog() {
        val sessionId = lastInferenceSessionId ?: run { Toast.makeText(requireContext(), "请先进行图库推理", Toast.LENGTH_SHORT).show(); return }
        val actions = arrayOf("深蹲 (squat)", "俯卧撑 (pushup)", "仰卧起坐 (situp)", "弓步蹲 (lunge)", "通用动作")
        val actionKeys = arrayOf("squat", "pushup", "situp", "lunge", "general")
        var selectedActionIdx = 0
        val editText = android.widget.EditText(requireContext()).apply { hint = "输入标准动作名称（如：标准深蹲）"; inputType = android.text.InputType.TYPE_CLASS_TEXT }
        AlertDialog.Builder(requireContext())
            .setTitle("保存为标准动作")
            .setSingleChoiceItems(actions, 0) { _, which -> selectedActionIdx = which }
            .setView(editText)
            .setPositiveButton("保存") { _, _ ->
                val name = editText.text.toString().trim().takeIf { it.isNotBlank() } ?: actions[selectedActionIdx]
                saveReferenceSession(sessionId, name, actionKeys[selectedActionIdx])
            }.setNegativeButton("取消", null).show()
    }

    private fun saveReferenceSession(sessionId: String, name: String, actionKey: String) {
        lifecycleScope.launch {
            try {
                val refId = repository?.saveAsReferenceSession(sessionId, name, actionKey, lastModelVersion)
                if (refId != null) { Toast.makeText(requireContext(), "已保存标准动作：$name", Toast.LENGTH_SHORT).show(); binding.btnSaveAsReference.isEnabled = false }
                else Toast.makeText(requireContext(), "保存失败，请重试", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) { Toast.makeText(requireContext(), "保存失败：${e.message}", Toast.LENGTH_SHORT).show() }
        }
    }

    private fun runDetectionOnVideo(uri: Uri) {
        setUiEnabled(false)
        binding.progress.visibility = View.VISIBLE
        updateDisplayView(MediaType.VIDEO)
        with(binding.videoView) { setVideoURI(uri); setOnPreparedListener { it.setVolume(0f, 0f) }; requestFocus() }
        if (!::backgroundExecutor.isInitialized || backgroundExecutor.isShutdown) backgroundExecutor = Executors.newSingleThreadScheduledExecutor()
        backgroundExecutor.execute {
            try {
                val helper = PoseLandmarkerHelper(context = requireContext(), runningMode = RunningMode.VIDEO, minPoseDetectionConfidence = currentDetConf(), minPoseTrackingConfidence = currentTrkConf(), minPosePresenceConfidence = currentPreConf(), currentDelegate = currentDelegate(), currentModel = currentModel(), inputResolutionMode = currentResMode())
                val result = helper.detectVideoFile(uri, VIDEO_INTERVAL_MS)
                helper.clearPoseLandmarker()
                result?.let { activity?.runOnUiThread { displayVideoResult(it) } } ?: activity?.runOnUiThread { _binding?.progress?.visibility = View.GONE; setUiEnabled(true); Toast.makeText(requireContext(), "视频处理失败", Toast.LENGTH_SHORT).show() }
            } catch (e: Exception) { activity?.runOnUiThread { _binding?.progress?.visibility = View.GONE; setUiEnabled(true) } }
        }
    }

    private fun displayVideoResult(result: PoseLandmarkerHelper.ResultBundle) {
        val b = _binding ?: return
        b.videoView.visibility = View.VISIBLE; b.progress.visibility = View.GONE; b.videoView.start()
        val videoStartMs = SystemClock.uptimeMillis()
        backgroundExecutor.scheduleAtFixedRate({
            activity?.runOnUiThread {
                val bInner = _binding ?: return@runOnUiThread
                val elapsed = SystemClock.uptimeMillis() - videoStartMs
                val idx = (elapsed / VIDEO_INTERVAL_MS).toInt()
                if (idx >= result.results.size || bInner.videoView.visibility == View.GONE) backgroundExecutor.shutdown()
                else {
                    bInner.overlay.enablePersistentHistory = bInner.switchShowTrail.isChecked
                    bInner.overlay.setResults(result.results[idx], result.inputImageHeight, result.inputImageWidth, RunningMode.VIDEO)
                    setUiEnabled(true); updateInferenceTimeText(result.inferenceTime)
                }
            }
        }, 0, VIDEO_INTERVAL_MS, TimeUnit.MILLISECONDS)
    }

    private fun updateDisplayView(mediaType: MediaType) {
        binding.imageResult.visibility = if (mediaType == MediaType.IMAGE) View.VISIBLE else View.GONE
        binding.videoView.visibility   = if (mediaType == MediaType.VIDEO) View.VISIBLE else View.GONE
        binding.tvPlaceholder.visibility = if (mediaType == MediaType.UNKNOWN) View.VISIBLE else View.GONE
    }

    private fun loadMediaType(uri: Uri): MediaType {
        val mime = context?.contentResolver?.getType(uri) ?: return MediaType.UNKNOWN
        return when { mime.startsWith("image") -> MediaType.IMAGE; mime.startsWith("video") -> MediaType.VIDEO; else -> MediaType.UNKNOWN }
    }

    private fun setUiEnabled(enabled: Boolean) { _binding?.fabGetContent?.isEnabled = enabled }

    override fun onError(error: String, errorCode: Int) {
        activity?.runOnUiThread { _binding?.progress?.visibility = View.GONE; setUiEnabled(true); updateDisplayView(MediaType.UNKNOWN); Toast.makeText(requireContext(), error, Toast.LENGTH_SHORT).show() }
    }

    override fun onResults(resultBundle: PoseLandmarkerHelper.ResultBundle) { }

    override fun onDestroyView() { repository?.cleanup(); repository = null; _binding = null; super.onDestroyView() }

    companion object { private const val TAG = "GalleryFragment"; private const val VIDEO_INTERVAL_MS = 300L }
}