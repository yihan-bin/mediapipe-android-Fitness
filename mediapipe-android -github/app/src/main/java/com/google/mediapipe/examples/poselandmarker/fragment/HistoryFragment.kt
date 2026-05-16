package com.google.mediapipe.examples.poselandmarker.fragment

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.core.os.bundleOf
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import androidx.navigation.fragment.findNavController
import androidx.recyclerview.widget.DividerItemDecoration
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.mediapipe.examples.poselandmarker.R
import com.google.mediapipe.examples.poselandmarker.data.PoseFrameRepository
import com.google.mediapipe.examples.poselandmarker.data.db.TrainingSessionEntity
import com.google.mediapipe.examples.poselandmarker.databinding.FragmentHistoryBinding
import com.google.mediapipe.examples.poselandmarker.databinding.ItemSessionBinding
import com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class HistoryFragment : Fragment() {

    private var _binding: FragmentHistoryBinding? = null
    private val binding get() = _binding!!

    private lateinit var adapter: SessionAdapter
    private var repository: PoseFrameRepository? = null

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?): View {
        _binding = FragmentHistoryBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        try { repository = PoseFrameRepository(requireContext()) }
        catch (e: Exception) {
            Toast.makeText(requireContext(), "初始化失败：${e.message}", Toast.LENGTH_SHORT).show()
            return
        }

        adapter = SessionAdapter(
            onOpen = { session ->
                // 修复：移除 totalFrames <= 0 拦截
                // 允许用户尝试打开任何记录，ReviewFragment 会处理空数据
                showJointAngleChart(session)
            },
            onSelectionChanged = { selectedCount -> updateActionButtons(selectedCount) },
            onDelete = { session -> showDeleteDialog(session) }
        )

        binding.recyclerView.layoutManager = LinearLayoutManager(requireContext())
        binding.recyclerView.addItemDecoration(DividerItemDecoration(requireContext(), DividerItemDecoration.VERTICAL))
        binding.recyclerView.adapter = adapter

        binding.btnCompare.setOnClickListener {
            val ids = adapter.getSelectedIds()
            if (ids.size != 2) {
                Toast.makeText(requireContext(),
                    "对比需要恰好选择2条记录（当前已选 ${ids.size} 条）\n提示：取消多余选中再点对比",
                    Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            navigateToReview(ids[0], ids[1])
        }

        binding.btnDeleteSelected.setOnClickListener {
            val ids = adapter.getSelectedIds()
            if (ids.isEmpty()) return@setOnClickListener
            AlertDialog.Builder(requireContext())
                .setTitle("批量删除")
                .setMessage("确定删除选中的 ${ids.size} 条训练记录？此操作不可恢复。")
                .setPositiveButton("全部删除") { _, _ ->
                    lifecycleScope.launch {
                        var successCount = 0
                        ids.forEach { id ->
                            try { repository?.deleteSession(id); successCount++ } catch (_: Exception) {}
                        }
                        adapter.clearSelection()
                        updateActionButtons(0)
                        Toast.makeText(requireContext(), "已删除 $successCount 条记录", Toast.LENGTH_SHORT).show()
                    }
                }
                .setNegativeButton("取消", null).show()
        }

        binding.btnSelectAll.setOnClickListener {
            if (adapter.isAllSelected()) {
                adapter.clearSelection()
                updateActionButtons(0)
            } else {
                adapter.selectAll()
                updateActionButtons(adapter.getSelectedIds().size)
            }
        }

        viewLifecycleOwner.lifecycleScope.launch {
            repository?.getAllSessions()?.collect { list ->
                adapter.submitList(list)
                binding.tvEmpty.visibility = if (list.isEmpty()) View.VISIBLE else View.GONE
            }
        }
    }

    private fun showJointAngleChart(session: TrainingSessionEntity) {
        val ctx = context ?: return
        val loadingDialog = AlertDialog.Builder(ctx)
            .setTitle("分析训练数据...")
            .setMessage("正在计算关节角度时序曲线，请稍候...")
            .setCancelable(false).create()
        loadingDialog.show()

        lifecycleScope.launch {
            val angleData = withContext(Dispatchers.IO) {
                try {
                    val frames = repository?.loadFrames(session.sessionId) ?: return@withContext null
                    computeJointAnglesTimeSeries(frames)
                } catch (e: Exception) { null }
            }
            loadingDialog.dismiss()

            if (angleData == null || angleData.isEmpty()) {
                navigateToReview(session.sessionId, null); return@launch
            }

            val chartView = JointAngleChartView(ctx, angleData)
            AlertDialog.Builder(ctx)
                .setTitle("关节角度趋势 — ${session.actionDisplayName}")
                .setView(chartView)
                .setPositiveButton("进入复盘") { _, _ -> navigateToReview(session.sessionId, null) }
                .setNegativeButton("关闭", null).show()
        }
    }

    private fun computeJointAnglesTimeSeries(
        frames: List<PoseFrameProto.PoseFrame>
    ): Map<String, List<Float>> {
        val kneeAngles = mutableListOf<Float>()
        val elbowAngles = mutableListOf<Float>()
        val hipAngles = mutableListOf<Float>()
        val step = maxOf(1, frames.size / 200)

        for (i in frames.indices step step) {
            val f = frames[i]
            if (f.landmarksCount < 29) continue
            val lms = f.landmarksList

            fun angle(ai: Int, bi: Int, ci: Int): Float {
                val a = lms[ai]; val b = lms[bi]; val c = lms[ci]
                val bax = a.x - b.x; val bay = a.y - b.y; val baz = a.z - b.z
                val bcx = c.x - b.x; val bcy = c.y - b.y; val bcz = c.z - b.z
                val dot = bax*bcx + bay*bcy + baz*bcz
                val la = kotlin.math.sqrt((bax*bax+bay*bay+baz*baz).toDouble()).toFloat()
                val lc = kotlin.math.sqrt((bcx*bcx+bcy*bcy+bcz*bcz).toDouble()).toFloat()
                if (la < 1e-6f || lc < 1e-6f) return 180f
                return (kotlin.math.acos((dot/(la*lc)).coerceIn(-1f,1f).toDouble())*180.0/Math.PI).toFloat()
            }

            kneeAngles.add(angle(23, 25, 27))
            elbowAngles.add(angle(11, 13, 15))
            hipAngles.add(angle(11, 23, 25))
        }

        return buildMap {
            if (kneeAngles.isNotEmpty()) put("膝关节(°)", kneeAngles)
            if (elbowAngles.isNotEmpty()) put("肘关节(°)", elbowAngles)
            if (hipAngles.isNotEmpty()) put("髋关节(°)", hipAngles)
        }
    }

    private fun navigateToReview(sessionIdA: String, sessionIdB: String?) {
        try {
            val bundle = if (sessionIdB != null)
                bundleOf("sessionIdA" to sessionIdA, "sessionIdB" to sessionIdB)
            else bundleOf("sessionIdA" to sessionIdA)
            findNavController().navigate(R.id.review_fragment, bundle)
        } catch (e: Exception) {
            Toast.makeText(requireContext(), "打开复盘失败：${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    override fun onResume() {
        super.onResume()
        if (::adapter.isInitialized) { adapter.clearSelection(); updateActionButtons(0) }
    }

    override fun onDestroyView() {
        repository?.cleanup(); repository = null
        _binding = null
        super.onDestroyView()
    }

    private fun updateActionButtons(selectedCount: Int) {
        val b = _binding ?: return
        b.btnCompare.isEnabled = selectedCount == 2
        b.btnCompare.alpha = if (selectedCount == 2) 1f else 0.4f
        b.btnDeleteSelected.isEnabled = selectedCount > 0
        b.btnDeleteSelected.alpha = if (selectedCount > 0) 1f else 0.4f
        b.btnDeleteSelected.text = if (selectedCount > 0) "删除选中($selectedCount)" else "删除选中"
        val allSelected = adapter.isAllSelected()
        b.btnSelectAll.text = if (allSelected) "取消全选" else "全选"
    }

    private fun showDeleteDialog(session: TrainingSessionEntity) {
        AlertDialog.Builder(requireContext())
            .setTitle("删除记录")
            .setMessage("确定删除「${session.actionDisplayName}」？此操作不可恢复。")
            .setPositiveButton("删除") { _, _ ->
                lifecycleScope.launch {
                    try {
                        repository?.deleteSession(session.sessionId)
                        adapter.removeItem(session.sessionId)
                    } catch (e: Exception) {
                        Toast.makeText(requireContext(), "删除失败：${e.message}", Toast.LENGTH_SHORT).show()
                    }
                }
            }
            .setNegativeButton("取消", null).show()
    }

    // ==================== 折线图 View ====================

    class JointAngleChartView(context: Context, private val angleData: Map<String, List<Float>>) : View(context) {
        private val lineColors = intArrayOf(Color.RED, Color.YELLOW, Color.CYAN, Color.GREEN)
        private val linePaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 3f; isAntiAlias = true }
        private val textPaint = Paint().apply { textSize = 28f; isAntiAlias = true }
        private val axisPaint = Paint().apply { color = Color.GRAY; strokeWidth = 1f }
        private val path = Path()

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec).coerceAtLeast(600), 500)
        }

        override fun onDraw(canvas: Canvas) {
            val w = width.toFloat(); val h = height.toFloat()
            val padL = 60f; val padR = 20f; val padT = 30f; val padB = 60f
            val chartW = w - padL - padR; val chartH = h - padT - padB
            canvas.drawColor(Color.parseColor("#1A1A2E"))
            canvas.drawLine(padL, padT, padL, h - padB, axisPaint)
            canvas.drawLine(padL, h - padB, w - padR, h - padB, axisPaint)
            textPaint.color = Color.GRAY; textPaint.textSize = 24f
            for (deg in intArrayOf(0, 45, 90, 135, 180)) {
                val y = h - padB - (deg / 180f) * chartH
                canvas.drawLine(padL - 8f, y, padL, y, axisPaint)
                canvas.drawText("$deg°", 4f, y + 8f, textPaint)
            }
            var colorIdx = 0
            angleData.entries.forEach { (name, angles) ->
                if (angles.isEmpty()) return@forEach
                linePaint.color = lineColors[colorIdx % lineColors.size]
                path.reset()
                angles.forEachIndexed { i, angle ->
                    val x = padL + (i.toFloat() / (angles.size - 1).coerceAtLeast(1)) * chartW
                    val y = h - padB - (angle / 180f).coerceIn(0f, 1f) * chartH
                    if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
                }
                canvas.drawPath(path, linePaint)
                val legendY = padT + colorIdx * 36f + 20f
                textPaint.color = lineColors[colorIdx % lineColors.size]; textPaint.textSize = 26f
                canvas.drawText("— $name", padL + 10f + colorIdx * 150f, legendY, textPaint)
                colorIdx++
            }
        }
    }

    // ==================== Adapter ====================

    class SessionAdapter(
        private val onOpen: (TrainingSessionEntity) -> Unit,
        private val onSelectionChanged: (selectedCount: Int) -> Unit,
        private val onDelete: (TrainingSessionEntity) -> Unit
    ) : RecyclerView.Adapter<SessionAdapter.VH>() {

        private val items = mutableListOf<TrainingSessionEntity>()
        private val selectedIds = mutableSetOf<String>()

        fun submitList(list: List<TrainingSessionEntity>) {
            val existingIds = list.map { it.sessionId }.toSet()
            selectedIds.removeAll(selectedIds.filter { it !in existingIds }.toSet())
            items.clear(); items.addAll(list)
            notifyDataSetChanged()
            onSelectionChanged(selectedIds.size)
        }

        fun clearSelection() {
            selectedIds.clear(); notifyDataSetChanged()
        }

        fun getSelectedIds(): List<String> = selectedIds.toList()

        fun selectAll() {
            selectedIds.clear()
            items.forEach { selectedIds.add(it.sessionId) }
            notifyDataSetChanged()
            onSelectionChanged(selectedIds.size)
        }

        fun isAllSelected(): Boolean = items.isNotEmpty() && selectedIds.size == items.size

        fun removeItem(sessionId: String) {
            selectedIds.remove(sessionId)
            val idx = items.indexOfFirst { it.sessionId == sessionId }
            if (idx >= 0) { items.removeAt(idx); notifyItemRemoved(idx) }
            onSelectionChanged(selectedIds.size)
        }

        class VH(val binding: ItemSessionBinding) : RecyclerView.ViewHolder(binding.root)

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH =
            VH(ItemSessionBinding.inflate(LayoutInflater.from(parent.context), parent, false))

        override fun onBindViewHolder(holder: VH, position: Int) {
            val item = items[position]
            val fmt = SimpleDateFormat("MM-dd HH:mm", Locale.getDefault())
            val titlePrefix = if (item.isReference) "⭐ [标准] " else ""
            holder.binding.tvSessionTitle.text =
                "$titlePrefix${item.actionDisplayName}  ${fmt.format(Date(item.createdAt))}"
            holder.binding.tvSessionDetail.text =
                "时长: ${item.durationMs / 1000}s | 帧数: ${item.totalFrames} | ${item.modelVersion}" +
                        if (item.isReference) " | 标准动作" else ""

            holder.binding.cbSelect.setOnCheckedChangeListener(null)
            holder.binding.cbSelect.isChecked = selectedIds.contains(item.sessionId)

            holder.binding.cbSelect.setOnCheckedChangeListener { _, checked ->
                if (checked) {
                    selectedIds.add(item.sessionId)
                } else {
                    selectedIds.remove(item.sessionId)
                }
                onSelectionChanged(selectedIds.size)
            }

            holder.binding.btnOpen.setOnClickListener { onOpen(item) }
            holder.binding.btnDelete.setOnClickListener { onDelete(item) }
            holder.itemView.setOnLongClickListener { onDelete(item); true }
        }

        override fun getItemCount() = items.size
    }
}