package com.google.mediapipe.examples.poselandmarker.fragment

// 文件位置: app/src/main/java/com/google/mediapipe/examples/poselandmarker/fragment/ReviewFragment.kt
//
// 问题1修复：播放速度可调
//   - seek_speed SeekBar（max=39，共40档），progress映射到实际速度倍率：
//       0~9   → 0.1x、0.2x、0.3x、0.4x、0.5x、0.6x、0.7x、0.8x、0.9x、1.0x
//       10~19 → 1.2x、1.4x、1.6x、1.8x、2.0x、2.2x、2.4x、2.6x、2.8x、3.0x
//       20~29 → 3.2x、3.4x、3.6x、3.8x、4.0x（后续档位封顶4x）
//   - 实际间隔 = (33ms / speedMultiplier).toLong().coerceIn(8, 500)
//   - 默认progress=9 → 1.0x → 33ms/帧（约30fps，与原始行为一致）
//   - 拖动SeekBar期间若正在播放，立即以新速度生效（无需重启播放）
//
// 问题2修复：残影强度可调（SeekBar替代Switch）
//   - seek_trail_ghost SeekBar（max=10），progress=0表示关闭（调用setTrailFrameCount(0)）
//   - progress 1~10 直接对应帧数（setTrailFrameCount(progress)）
//   - tv_trail_label 实时显示 "关闭" / "1帧" / "N帧(强烈)"
//   - 默认progress=0（关闭残影，与原始行为一致）
//   - 原有 switch_trail_ghost 保留在布局中（visibility=gone），此处不绑定

import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.SeekBar
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import com.google.mediapipe.examples.poselandmarker.data.PoseFrameRepository
import com.google.mediapipe.examples.poselandmarker.databinding.FragmentReviewBinding
import com.google.mediapipe.examples.poselandmarker.native.FitnessEngine
import com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class ReviewFragment : Fragment() {

    private val TAG = "ReviewFragment"

    private var _binding: FragmentReviewBinding? = null
    private val binding get() = _binding!!

    private var repository: PoseFrameRepository? = null
    private val handler = Handler(Looper.getMainLooper())
    private var autoPlay = false

    private var framesA: List<PoseFrameProto.PoseFrame> = emptyList()
    private var framesB: List<PoseFrameProto.PoseFrame> = emptyList()
    private var isSingleMode = true

    private var indexA = 0
    private var indexB = 0

    private var seekListenerA: SeekBar.OnSeekBarChangeListener? = null
    private var seekListenerB: SeekBar.OnSeekBarChangeListener? = null

    // 问题1：播放速度，默认1.0x，实际帧间隔 = (33 / speedMultiplier).toLong()
    private var speedMultiplier: Float = 1.0f

    /**
     * 问题1：speed SeekBar 档位 → 倍率映射表（共40档）
     * progress 0~9  → 0.1x ~ 1.0x（步长0.1，慢速区间）
     * progress 10~29 → 1.2x ~ 5.0x（步长0.2，快速区间）
     * progress 30~39 → 5.5x ~ 10.0x（步长0.5，极速区间，用于超大帧数快速预览）
     */
    private val SPEED_TABLE = floatArrayOf(
        // 0~9: 0.1x ~ 1.0x
        0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f,
        // 10~29: 1.2x ~ 5.0x
        1.2f, 1.4f, 1.6f, 1.8f, 2.0f, 2.2f, 2.4f, 2.6f, 2.8f, 3.0f,
        3.2f, 3.4f, 3.6f, 3.8f, 4.0f, 4.2f, 4.4f, 4.6f, 4.8f, 5.0f,
        // 30~39: 5.5x ~ 10.0x
        5.5f, 6.0f, 6.5f, 7.0f, 7.5f, 8.0f, 8.5f, 9.0f, 9.5f, 10.0f
    )

    /** 问题1：根据当前 speedMultiplier 计算帧间隔（毫秒），至少8ms防止UI卡死 */
    private fun frameIntervalMs(): Long {
        return (33f / speedMultiplier).toLong().coerceIn(8L, 2000L)
    }

    private val playRunnable = object : Runnable {
        override fun run() {
            if (!autoPlay) return
            val b = _binding ?: run { autoPlay = false; return }

            if (isSingleMode) {
                if (framesA.isEmpty()) { stopAutoPlay(); return }
                indexA = (indexA + 1) % framesA.size
                setSeekSilent(b.seekFrameA, indexA, seekListenerA)
                b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size}"
                b.reviewRenderer.setPlayIndexSingle(indexA)
            } else {
                var anyActive = false
                if (framesA.isNotEmpty()) {
                    indexA = (indexA + 1) % framesA.size
                    setSeekSilent(b.seekFrameA, indexA, seekListenerA)
                    b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size}"
                    anyActive = true
                }
                if (framesB.isNotEmpty()) {
                    indexB = (indexB + 1) % framesB.size
                    setSeekSilent(b.seekFrameB, indexB, seekListenerB)
                    b.tvFrameInfoB.text = "B: ${indexB + 1}/${framesB.size}"
                    anyActive = true
                }
                if (!anyActive) { stopAutoPlay(); return }
                b.reviewRenderer.setPlayIndexDual(indexA, indexB)
            }
            // 问题1核心：用当前速度对应的间隔延迟下一帧
            handler.postDelayed(this, frameIntervalMs())
        }
    }

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?): View {
        _binding = FragmentReviewBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        try { repository = PoseFrameRepository(requireContext()) }
        catch (e: Exception) { showError("初始化失败：${e.message}"); return }

        val sessionIdA: String? = try { arguments?.getString("sessionIdA") } catch (_: Exception) { null }
        val sessionIdB: String? = try { arguments?.getString("sessionIdB") } catch (_: Exception) { null }

        if (sessionIdA.isNullOrBlank()) {
            showError("参数错误：未指定训练记录ID，请从历史记录重新打开")
            return
        }

        setupControls()

        val b = _binding ?: return
        b.tvSummary.text = "数据加载中..."
        b.progressLoading.visibility = View.VISIBLE

        lifecycleScope.launch {
            val result = try {
                withContext(Dispatchers.IO) { loadData(sessionIdA, sessionIdB) }
            } catch (e: Exception) {
                Log.e(TAG, "loadData exception: ${e.message}")
                ReviewData(emptyList(), emptyList(), "加载失败：${e.message}", true, isError = true)
            }

            val bAfter = _binding ?: return@launch
            bAfter.progressLoading.visibility = View.GONE

            if (result.isError) {
                bAfter.tvSummary.text = result.summary
                try { Toast.makeText(requireContext(), result.summary, Toast.LENGTH_LONG).show() } catch (_: Exception) {}
                disableControls(); return@launch
            }

            applyData(result)
        }
    }

    override fun onResume() {
        super.onResume()
        try { _binding?.reviewRenderer?.onResume() } catch (_: Exception) {}
    }

    override fun onPause() {
        try { _binding?.reviewRenderer?.onPause() } catch (_: Exception) {}
        super.onPause()
    }

    private fun showError(msg: String) {
        val b = _binding ?: return
        b.tvSummary.text = msg; b.progressLoading.visibility = View.GONE
        disableControls()
    }

    private fun disableControls() {
        val b = _binding ?: return
        b.btnPlayPause.isEnabled = false
        b.btnPrev.isEnabled = false
        b.btnNext.isEnabled = false
        b.seekFrameA.isEnabled = false
        b.seekFrameB.isEnabled = false
        b.seekSpeed.isEnabled = false
        b.seekTrailGhost.isEnabled = false
    }

    private fun setupControls() {
        val b = _binding ?: return

        // ==================== 播放控制 ====================
        b.btnPlayPause.setOnClickListener {
            autoPlay = !autoPlay
            b.btnPlayPause.text = if (autoPlay) "暂停" else "播放"
            if (autoPlay) handler.post(playRunnable)
            else handler.removeCallbacks(playRunnable)
        }

        b.btnPrev.setOnClickListener {
            stopAutoPlay()
            if (isSingleMode) {
                indexA = (indexA - 1).coerceAtLeast(0)
                setSeekSilent(b.seekFrameA, indexA, seekListenerA)
                b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size.coerceAtLeast(1)}"
                b.reviewRenderer.setPlayIndexSingle(indexA)
            } else {
                if (framesA.isNotEmpty()) {
                    indexA = (indexA - 1).coerceAtLeast(0)
                    setSeekSilent(b.seekFrameA, indexA, seekListenerA)
                    b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size}"
                }
                if (framesB.isNotEmpty()) {
                    indexB = (indexB - 1).coerceAtLeast(0)
                    setSeekSilent(b.seekFrameB, indexB, seekListenerB)
                    b.tvFrameInfoB.text = "B: ${indexB + 1}/${framesB.size}"
                }
                b.reviewRenderer.setPlayIndexDual(indexA, indexB)
            }
        }

        b.btnNext.setOnClickListener {
            stopAutoPlay()
            if (isSingleMode) {
                val maxA = (framesA.size - 1).coerceAtLeast(0)
                indexA = (indexA + 1).coerceAtMost(maxA)
                setSeekSilent(b.seekFrameA, indexA, seekListenerA)
                b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size.coerceAtLeast(1)}"
                b.reviewRenderer.setPlayIndexSingle(indexA)
            } else {
                if (framesA.isNotEmpty()) {
                    indexA = (indexA + 1).coerceAtMost(framesA.size - 1)
                    setSeekSilent(b.seekFrameA, indexA, seekListenerA)
                    b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size}"
                }
                if (framesB.isNotEmpty()) {
                    indexB = (indexB + 1).coerceAtMost(framesB.size - 1)
                    setSeekSilent(b.seekFrameB, indexB, seekListenerB)
                    b.tvFrameInfoB.text = "B: ${indexB + 1}/${framesB.size}"
                }
                b.reviewRenderer.setPlayIndexDual(indexA, indexB)
            }
        }

        // ==================== 视角控制 ====================
        b.btnZoomIn.setOnClickListener  { b.reviewRenderer.zoom(60f) }
        b.btnZoomOut.setOnClickListener { b.reviewRenderer.zoom(-60f) }
        b.btnPanLeft.setOnClickListener  { b.reviewRenderer.pan(-20f, 0f) }
        b.btnPanRight.setOnClickListener { b.reviewRenderer.pan(20f, 0f) }
        b.btnPanUp.setOnClickListener    { b.reviewRenderer.pan(0f, -20f) }
        b.btnPanDown.setOnClickListener  { b.reviewRenderer.pan(0f, 20f) }
        b.btnResetView.setOnClickListener { b.reviewRenderer.resetView() }

        // ==================== 简化模式 ====================
        b.switchSimplify.setOnCheckedChangeListener { _, checked ->
            b.reviewRenderer.setSimplifyMode(checked)
        }

        // ==================== 问题1：播放速度 SeekBar ====================
        // 初始化：progress=9 → index 9 → SPEED_TABLE[9]=1.0x
        b.seekSpeed.max = SPEED_TABLE.size - 1
        b.seekSpeed.progress = 9
        speedMultiplier = SPEED_TABLE[4]
        b.tvSpeedLabel.text = formatSpeed(speedMultiplier)

        b.seekSpeed.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                val idx = progress.coerceIn(0, SPEED_TABLE.size - 1)
                speedMultiplier = SPEED_TABLE[idx]
                b.tvSpeedLabel.text = formatSpeed(speedMultiplier)
                // 若正在播放，speed变化即时生效（handler会在下一帧用新间隔）
                // 无需重启playRunnable，frameIntervalMs()会在下次postDelayed时取新值
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        // ==================== 问题2：残影强度 SeekBar ====================
        b.seekTrailGhost.max = 10
        b.seekTrailGhost.progress = 0
        b.tvTrailLabel.text = formatTrailLabel(0)
        b.reviewRenderer.setTrailFrameCount(0)

        b.seekTrailGhost.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                val frames = progress.coerceIn(0, 10)
                b.reviewRenderer.setTrailFrameCount(frames)
                b.tvTrailLabel.text = formatTrailLabel(frames)
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })
    }

    /**
     * 问题1：格式化速度显示
     * 1.0x 以下显示为 "0.5x"，以上显示为 "2.0x"，10x显示为 "10x"
     */
    private fun formatSpeed(speed: Float): String {
        return when {
            speed >= 10f -> "10x"
            speed >= 1f -> "${"%.1f".format(speed)}x"
            else -> "${"%.1f".format(speed)}x"
        }
    }

    /**
     * 问题2：格式化残影标签
     * 0=关闭，1~3=轻微，4~6=中等，7~10=强烈
     */
    private fun formatTrailLabel(frames: Int): String {
        return when (frames) {
            0 -> "关闭"
            1, 2, 3 -> "${frames}帧"
            4, 5, 6 -> "${frames}帧★"
            else -> "${frames}帧★★"
        }
    }

    private fun stopAutoPlay() {
        autoPlay = false
        handler.removeCallbacks(playRunnable)
        _binding?.btnPlayPause?.text = "播放"
    }

    private data class ReviewData(
        val framesA: List<PoseFrameProto.PoseFrame>,
        val framesB: List<PoseFrameProto.PoseFrame>,
        val summary: String,
        val isSingle: Boolean,
        val isError: Boolean = false
    )

    private suspend fun loadData(sessionIdA: String, sessionIdB: String?): ReviewData {
        val repo = repository ?: return ReviewData(emptyList(), emptyList(),
            "内部错误：repository未初始化", true, isError = true)

        val sessionA = try { repo.getSessionById(sessionIdA) }
        catch (e: Exception) { return ReviewData(emptyList(), emptyList(),
            "数据库读取失败：${e.message}", true, isError = true) }
            ?: return ReviewData(emptyList(), emptyList(),
                "训练记录不存在（可能已被删除）", true, isError = true)

        val fA = try { repo.loadFrames(sessionIdA) }
        catch (e: Exception) { return ReviewData(emptyList(), emptyList(),
            "读取数据文件失败：${e.message}", true, isError = true) }
            ?: return ReviewData(emptyList(), emptyList(),
                "无法读取训练数据文件，请检查存储空间", true, isError = true)

        if (fA.isEmpty()) return ReviewData(emptyList(), emptyList(),
            "训练数据为空（录制时间过短或未检测到人体）", true, isError = true)

        if (sessionIdB.isNullOrBlank()) {
            return ReviewData(fA, emptyList(),
                "单组复盘：${sessionA.actionDisplayName}（${fA.size}帧 | ${sessionA.durationMs/1000}s）",
                isSingle = true)
        }

        val sessionB = try { repo.getSessionById(sessionIdB) } catch (e: Exception) { null }
            ?: return ReviewData(fA, emptyList(),
                "B组记录加载失败，仅显示A：${sessionA.actionDisplayName}", isSingle = false)

        val fB = try { repo.loadFrames(sessionIdB) } catch (e: Exception) { null }
            ?: return ReviewData(fA, emptyList(), "B组数据文件无法读取，仅显示A", isSingle = false)

        if (fB.isEmpty()) return ReviewData(fA, emptyList(), "B组数据为空，仅显示A", isSingle = false)

        val dtwSummary = try {
            val flatA = FitnessEngine.flattenFrames(fA)
            val flatB = FitnessEngine.flattenFrames(fB)
            val raw = FitnessEngine.nativeComputeDtw(
                flatA, fA.size, flatB, fB.size,
                FitnessEngine.sessionCalib(sessionA),
                FitnessEngine.sessionCalib(sessionB)
            )
            val dtw = FitnessEngine.parseDtwResult(raw, fA.size)
            if (dtw != null) "相似度距离=${"%.3f".format(dtw.totalDistance)}" else ""
        } catch (_: Exception) { "" }

        val summary = buildString {
            append("A：${sessionA.actionDisplayName}（${fA.size}帧）  对比  ")
            append("B：${sessionB.actionDisplayName}（${fB.size}帧）")
            if (dtwSummary.isNotBlank()) append("\nDTW $dtwSummary")
        }
        return ReviewData(fA, fB, summary, isSingle = false)
    }

    private fun applyData(data: ReviewData) {
        val b = _binding ?: return
        framesA = data.framesA; framesB = data.framesB; isSingleMode = data.isSingle
        indexA = 0; indexB = 0
        b.tvSummary.text = data.summary

        if (framesA.isEmpty()) { disableControls(); return }

        b.seekFrameA.max = (framesA.size - 1).coerceAtLeast(0)
        b.seekFrameA.isEnabled = true
        b.seekFrameA.setOnSeekBarChangeListener(null)
        b.seekFrameA.progress = 0
        b.tvFrameInfoA.text = "A: 1/${framesA.size}"

        seekListenerA = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                if (!fromUser) return
                indexA = p.coerceIn(0, (framesA.size - 1).coerceAtLeast(0))
                b.tvFrameInfoA.text = "A: ${indexA + 1}/${framesA.size}"
                if (isSingleMode) b.reviewRenderer.setPlayIndexSingle(indexA)
                else b.reviewRenderer.setPlayIndexDual(indexA, indexB)
            }
            override fun onStartTrackingTouch(sb: SeekBar?) { stopAutoPlay() }
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        }
        b.seekFrameA.setOnSeekBarChangeListener(seekListenerA)

        if (!isSingleMode && framesB.isNotEmpty()) {
            b.seekFrameB.visibility = View.VISIBLE
            b.tvLabelB.visibility = View.VISIBLE
            b.tvFrameInfoB.visibility = View.VISIBLE
            b.seekFrameB.max = (framesB.size - 1).coerceAtLeast(0)
            b.seekFrameB.isEnabled = true
            b.seekFrameB.setOnSeekBarChangeListener(null)
            b.seekFrameB.progress = 0
            b.tvFrameInfoB.text = "B: 1/${framesB.size}"

            seekListenerB = object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    indexB = p.coerceIn(0, (framesB.size - 1).coerceAtLeast(0))
                    b.tvFrameInfoB.text = "B: ${indexB + 1}/${framesB.size}"
                    b.reviewRenderer.setPlayIndexDual(indexA, indexB)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) { stopAutoPlay() }
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            }
            b.seekFrameB.setOnSeekBarChangeListener(seekListenerB)
        } else {
            b.seekFrameB.visibility = View.GONE
            b.tvLabelB.visibility = View.GONE
            b.tvFrameInfoB.visibility = View.GONE
        }

        if (isSingleMode) b.reviewRenderer.submitSingleData(framesA)
        else b.reviewRenderer.submitDualData(framesA, framesB)

        b.btnPlayPause.isEnabled = true
        b.btnPrev.isEnabled = true
        b.btnNext.isEnabled = true
        b.seekSpeed.isEnabled = true
        b.seekTrailGhost.isEnabled = true
    }

    private fun setSeekSilent(
        seekBar: SeekBar,
        progress: Int,
        listener: SeekBar.OnSeekBarChangeListener?
    ) {
        seekBar.setOnSeekBarChangeListener(null)
        seekBar.progress = progress.coerceIn(0, seekBar.max.coerceAtLeast(0))
        seekBar.setOnSeekBarChangeListener(listener)
    }

    override fun onDestroyView() {
        stopAutoPlay()
        handler.removeCallbacksAndMessages(null)
        try { repository?.cleanup() } catch (_: Exception) {}
        repository = null
        seekListenerA = null
        seekListenerB = null
        _binding = null
        super.onDestroyView()
    }
}