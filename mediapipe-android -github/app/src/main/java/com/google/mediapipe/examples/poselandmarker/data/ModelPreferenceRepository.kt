package com.google.mediapipe.examples.poselandmarker.data

import android.content.Context
import kotlinx.coroutines.flow.Flow

/**
 * 精简后的模型偏好仓库
 * 移除了 validateModelAgainstDevice / recommendedModel 等"替用户做选择"的逻辑
 * 用户通过 SettingsFragment 自主选择模型和delegate，本类仅做持久化读写
 */
class ModelPreferenceRepository(context: Context) {
    private val prefs = AppPreferences(context)

    val selectedModel: Flow<Int> = prefs.selectedModel
    val selectedDelegate: Flow<Int> = prefs.selectedDelegate

    suspend fun persistModel(model: Int) = prefs.setModel(model)
    suspend fun persistDelegate(delegate: Int) = prefs.setDelegate(delegate)
}