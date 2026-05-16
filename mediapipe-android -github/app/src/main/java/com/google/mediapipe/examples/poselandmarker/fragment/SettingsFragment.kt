package com.google.mediapipe.examples.poselandmarker.fragment

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/fragment/SettingsFragment.kt
//
// 问题6修复：
//   分辨率选项改为明确标签：1080P / 720P / 480P
//   0=1080P（默认，摄像头采集后短边限制1080，高端设备最佳效果）
//   1=720P（平衡帧率与精度，推荐日常使用）
//   2=480P（最高帧率，适合低端设备）
//   实测摄像头通常采集640x480或1080x1440，选1080P相当于原始（短边<=1080不缩放）
//   720P/480P会在传给模型前缩放，显著提升推理帧率

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.lifecycleScope
import com.google.mediapipe.examples.poselandmarker.MainViewModel
import com.google.mediapipe.examples.poselandmarker.PoseLandmarkerHelper
import com.google.mediapipe.examples.poselandmarker.data.AppPreferences
import com.google.mediapipe.examples.poselandmarker.databinding.FragmentSettingsBinding
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.util.Locale

class SettingsFragment : Fragment() {

    private var _binding: FragmentSettingsBinding? = null
    private val binding get() = _binding!!

    private val viewModel: MainViewModel by activityViewModels()
    private lateinit var appPrefs: AppPreferences

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?): View {
        _binding = FragmentSettingsBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        appPrefs = AppPreferences(requireContext())

        setupModelSettings()
        setupDetectionSettings()
        setupResolutionSettings()   // 问题6
        setupBodyParams()
        setupAbout()
        loadSavedSettings()
    }

    private fun setupModelSettings() {
        val b = binding
        b.spinnerModel.adapter = ArrayAdapter.createFromResource(
            requireContext(), com.google.mediapipe.examples.poselandmarker.R.array.models_spinner_titles,
            android.R.layout.simple_spinner_dropdown_item
        )
        b.spinnerDelegate.adapter = ArrayAdapter.createFromResource(
            requireContext(), com.google.mediapipe.examples.poselandmarker.R.array.delegate_spinner_titles,
            android.R.layout.simple_spinner_dropdown_item
        )

        b.spinnerModel.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p0: AdapterView<*>?, p1: View?, pos: Int, p3: Long) {
                viewModel.setModel(pos)
                lifecycleScope.launch { appPrefs.setModel(pos) }
            }
            override fun onNothingSelected(p0: AdapterView<*>?) {}
        }

        b.spinnerDelegate.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p0: AdapterView<*>?, p1: View?, pos: Int, p3: Long) {
                viewModel.setDelegate(pos)
                lifecycleScope.launch { appPrefs.setDelegate(pos) }
            }
            override fun onNothingSelected(p0: AdapterView<*>?) {}
        }
    }

    private fun setupDetectionSettings() {
        val b = binding
        b.detectionThresholdMinus.setOnClickListener {
            val cur = viewModel.currentMinPoseDetectionConfidence
            if (cur >= 0.2f) { viewModel.setMinPoseDetectionConfidence(cur - 0.1f); lifecycleScope.launch { appPrefs.setDetectionConf(viewModel.currentMinPoseDetectionConfidence) }; updateThresholdText() }
        }
        b.detectionThresholdPlus.setOnClickListener {
            val cur = viewModel.currentMinPoseDetectionConfidence
            if (cur <= 0.8f) { viewModel.setMinPoseDetectionConfidence(cur + 0.1f); lifecycleScope.launch { appPrefs.setDetectionConf(viewModel.currentMinPoseDetectionConfidence) }; updateThresholdText() }
        }
        b.trackingThresholdMinus.setOnClickListener {
            val cur = viewModel.currentMinPoseTrackingConfidence
            if (cur >= 0.2f) { viewModel.setMinPoseTrackingConfidence(cur - 0.1f); lifecycleScope.launch { appPrefs.setTrackingConf(viewModel.currentMinPoseTrackingConfidence) }; updateThresholdText() }
        }
        b.trackingThresholdPlus.setOnClickListener {
            val cur = viewModel.currentMinPoseTrackingConfidence
            if (cur <= 0.8f) { viewModel.setMinPoseTrackingConfidence(cur + 0.1f); lifecycleScope.launch { appPrefs.setTrackingConf(viewModel.currentMinPoseTrackingConfidence) }; updateThresholdText() }
        }
        b.presenceThresholdMinus.setOnClickListener {
            val cur = viewModel.currentMinPosePresenceConfidence
            if (cur >= 0.2f) { viewModel.setMinPosePresenceConfidence(cur - 0.1f); lifecycleScope.launch { appPrefs.setPresenceConf(viewModel.currentMinPosePresenceConfidence) }; updateThresholdText() }
        }
        b.presenceThresholdPlus.setOnClickListener {
            val cur = viewModel.currentMinPosePresenceConfidence
            if (cur <= 0.8f) { viewModel.setMinPosePresenceConfidence(cur + 0.1f); lifecycleScope.launch { appPrefs.setPresenceConf(viewModel.currentMinPosePresenceConfidence) }; updateThresholdText() }
        }
    }

    /**
     * 问题6：输入分辨率设置
     * 选项明确为 1080P / 720P / 480P
     * 0=1080P：高端设备，效果最佳（摄像头短边>1080时缩放到1080，通常等于原始）
     * 1=720P：平衡帧率与精度，推荐日常使用
     * 2=480P：最高帧率，适合低端设备
     * 关键点归一化坐标 [0,1] 不受缩放影响，屏幕映射始终正确
     */
    private fun setupResolutionSettings() {
        val b = binding
        val resOptions = arrayOf(
            "1080P（默认，效果最佳）",
            "720P（平衡帧率与精度，推荐）",
            "480P（最高帧率，适合低端设备）"
        )
        b.spinnerResolution.adapter = ArrayAdapter(
            requireContext(),
            android.R.layout.simple_spinner_dropdown_item,
            resOptions
        )
        b.spinnerResolution.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p0: AdapterView<*>?, p1: View?, pos: Int, p3: Long) {
                viewModel.setInputResolution(pos)
                lifecycleScope.launch { appPrefs.setInputResolution(pos) }
                updateResolutionHint(pos)
            }
            override fun onNothingSelected(p0: AdapterView<*>?) {}
        }
    }

    private fun updateResolutionHint(pos: Int) {
        val b = _binding ?: return
        b.tvResolutionHint.text = when (pos) {
            0 -> "• 1080P：输入图像短边限制1080像素\n• 大多数摄像头采集分辨率即为此等级，通常无需额外缩放\n• 关键点精度最高，高端设备推荐"
            1 -> "• 720P：输入图像短边限制720像素\n• 相比1080P，推理速度提升约20~40%\n• 关键点精度略有降低，日常训练推荐"
            2 -> "• 480P：输入图像短边限制480像素\n• 相比1080P，推理速度提升约50~80%\n• 关键点精度有所降低，适合低端设备追求流畅"
            else -> ""
        }
    }

    private fun setupBodyParams() {
        val b = binding
        b.btnSaveBodyParams.setOnClickListener {
            val heightStr = b.etHeight.text.toString().trim()
            val legStr = b.etLegLength.text.toString().trim()
            val torsoStr = b.etTorsoLength.text.toString().trim()
            val height = heightStr.toFloatOrNull()
            val leg = legStr.toFloatOrNull()
            val torso = torsoStr.toFloatOrNull()
            if (height == null || height < 100f || height > 250f) {
                Toast.makeText(requireContext(), "身高请输入100~250cm之间的数值", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            lifecycleScope.launch {
                appPrefs.setBodyHeight(height)
                if (leg != null) appPrefs.setLegLength(leg)
                if (torso != null) appPrefs.setTorsoLength(torso)
                Toast.makeText(requireContext(), "身体参数已保存", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun setupAbout() {
        binding.tvAbout.text = buildString {
            appendLine("健身动作分析 v1.0")
            appendLine()
            appendLine("基于 MediaPipe Pose Landmarker 构建")
            appendLine("支持 Lite / Full / Heavy 三种模型")
            appendLine("支持 CPU / GPU 硬件加速")
            appendLine()
            appendLine("【免责声明】本APP仅为动作分析辅助工具，")
            appendLine("不可替代专业健身教练与医疗建议。")
            appendLine("所有数据仅保存在本机，不会上传至任何服务器。")
        }
    }

    private fun loadSavedSettings() {
        lifecycleScope.launch {
            val model = appPrefs.selectedModel.first()
            val delegate = appPrefs.selectedDelegate.first()
            val detConf = appPrefs.detectionConf.first()
            val trkConf = appPrefs.trackingConf.first()
            val preConf = appPrefs.presenceConf.first()
            val height = appPrefs.bodyHeight.first()
            val leg = appPrefs.legLength.first()
            val torso = appPrefs.torsoLength.first()
            val inputRes = appPrefs.inputResolution.first()  // 问题6

            viewModel.setModel(model)
            viewModel.setDelegate(delegate)
            viewModel.setMinPoseDetectionConfidence(detConf)
            viewModel.setMinPoseTrackingConfidence(trkConf)
            viewModel.setMinPosePresenceConfidence(preConf)
            viewModel.setInputResolution(inputRes)  // 问题6

            val b = _binding ?: return@launch
            b.spinnerModel.setSelection(model, false)
            b.spinnerDelegate.setSelection(delegate, false)
            b.spinnerResolution.setSelection(inputRes, false)  // 问题6
            updateResolutionHint(inputRes)

            if (height > 0f) b.etHeight.setText("%.0f".format(height)) else b.etHeight.setText("178")
            if (leg > 0f) b.etLegLength.setText("%.0f".format(leg))
            if (torso > 0f) b.etTorsoLength.setText("%.0f".format(torso))

            updateThresholdText()
        }
    }

    private fun updateThresholdText() {
        val b = _binding ?: return
        b.tvDetectionConf.text = String.format(Locale.US, "%.2f", viewModel.currentMinPoseDetectionConfidence)
        b.tvTrackingConf.text = String.format(Locale.US, "%.2f", viewModel.currentMinPoseTrackingConfidence)
        b.tvPresenceConf.text = String.format(Locale.US, "%.2f", viewModel.currentMinPosePresenceConfidence)
    }

    override fun onDestroyView() { _binding = null; super.onDestroyView() }
}