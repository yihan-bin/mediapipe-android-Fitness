package com.google.mediapipe.examples.poselandmarker.data.db

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "training_sessions")
data class TrainingSessionEntity(
    @PrimaryKey val sessionId: String,
    val actionName: String,
    val actionDisplayName: String,
    val durationMs: Long,
    val totalFrames: Int,
    val modelVersion: String,
    val createdAt: Long,
    val hipCenterX: Float,
    val hipCenterY: Float,
    val hipCenterZ: Float,
    val bodyScale: Float,
    val pbFilePath: String,
    val integrityChecksum: Long,
    val isComplete: Boolean = false,
    // 问题24/28：标准动作标记
    // true = 由图库推理保存的标准动作，可在复盘时作为对比基准
    val isReference: Boolean = false,
    // 用户自定义标准动作名称（isReference=true时有效）
    val referenceName: String = ""
)