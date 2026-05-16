package com.google.mediapipe.examples.poselandmarker.data

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/data/AppPreferences.kt
//
// 【关键调整】
// firstLaunchCompleted 默认 true：完全用户自主选择，不再首次启动自动覆盖
// 默认值（用户首次启动时使用）：
//   - 模型: Lite（最快）
//   - delegate: CPU+XNNPACK（最稳定）
//   - 分辨率: 720P（平衡）
// 用户随时可在 Settings 中调整

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.*
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

private val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "fitness_prefs")

class AppPreferences(private val context: Context) {

    companion object {
        val KEY_MODEL = intPreferencesKey("selected_model")
        val KEY_DELEGATE = intPreferencesKey("selected_delegate")
        val KEY_DETECTION_CONF = floatPreferencesKey("detection_confidence")
        val KEY_TRACKING_CONF = floatPreferencesKey("tracking_confidence")
        val KEY_PRESENCE_CONF = floatPreferencesKey("presence_confidence")
        val KEY_DISCLAIMER_SHOWN = booleanPreferencesKey("disclaimer_shown")
        val KEY_BODY_HEIGHT = floatPreferencesKey("body_height")
        val KEY_LEG_LENGTH = floatPreferencesKey("leg_length")
        val KEY_TORSO_LENGTH = floatPreferencesKey("torso_length")
        val KEY_INPUT_RESOLUTION = intPreferencesKey("input_resolution")
        val KEY_FIRST_LAUNCH_COMPLETED = booleanPreferencesKey("first_launch_completed")
    }

    // 默认 Lite + CPU + 720P，用户可在 Settings 中调整
    val selectedModel: Flow<Int> = context.dataStore.data.map { it[KEY_MODEL] ?: 1 }      // 1=Lite
    val selectedDelegate: Flow<Int> = context.dataStore.data.map { it[KEY_DELEGATE] ?: 0 } // 0=CPU
    val detectionConf: Flow<Float> = context.dataStore.data.map { it[KEY_DETECTION_CONF] ?: 0.5f }
    val trackingConf: Flow<Float> = context.dataStore.data.map { it[KEY_TRACKING_CONF] ?: 0.5f }
    val presenceConf: Flow<Float> = context.dataStore.data.map { it[KEY_PRESENCE_CONF] ?: 0.5f }
    val disclaimerShown: Flow<Boolean> = context.dataStore.data.map { it[KEY_DISCLAIMER_SHOWN] ?: false }
    val bodyHeight: Flow<Float> = context.dataStore.data.map { it[KEY_BODY_HEIGHT] ?: 178f }
    val legLength: Flow<Float> = context.dataStore.data.map { it[KEY_LEG_LENGTH] ?: 0f }
    val torsoLength: Flow<Float> = context.dataStore.data.map { it[KEY_TORSO_LENGTH] ?: 0f }
    val inputResolution: Flow<Int> = context.dataStore.data.map { it[KEY_INPUT_RESOLUTION] ?: 1 } // 1=720P
    // 默认 true：不再做自动配置
    val firstLaunchCompleted: Flow<Boolean> = context.dataStore.data.map { it[KEY_FIRST_LAUNCH_COMPLETED] ?: true }

    suspend fun setModel(model: Int) { context.dataStore.edit { it[KEY_MODEL] = model } }
    suspend fun setDelegate(delegate: Int) { context.dataStore.edit { it[KEY_DELEGATE] = delegate } }
    suspend fun setDetectionConf(v: Float) { context.dataStore.edit { it[KEY_DETECTION_CONF] = v } }
    suspend fun setTrackingConf(v: Float) { context.dataStore.edit { it[KEY_TRACKING_CONF] = v } }
    suspend fun setPresenceConf(v: Float) { context.dataStore.edit { it[KEY_PRESENCE_CONF] = v } }
    suspend fun setDisclaimerShown(shown: Boolean) { context.dataStore.edit { it[KEY_DISCLAIMER_SHOWN] = shown } }
    suspend fun setBodyHeight(cm: Float) { context.dataStore.edit { it[KEY_BODY_HEIGHT] = cm } }
    suspend fun setLegLength(cm: Float) { context.dataStore.edit { it[KEY_LEG_LENGTH] = cm } }
    suspend fun setTorsoLength(cm: Float) { context.dataStore.edit { it[KEY_TORSO_LENGTH] = cm } }
    suspend fun setInputResolution(res: Int) { context.dataStore.edit { it[KEY_INPUT_RESOLUTION] = res } }
    suspend fun setFirstLaunchCompleted(done: Boolean) {
        context.dataStore.edit { it[KEY_FIRST_LAUNCH_COMPLETED] = done }
    }

    /**
     * 已废弃：保留 API 兼容，但不再自动调用。
     * 用户应通过 SettingsFragment 自主选择。
     */
    suspend fun applyRecommendedConfig(model: Int, delegate: Int, inputResolution: Int) {
        context.dataStore.edit { prefs ->
            prefs[KEY_MODEL] = model
            prefs[KEY_DELEGATE] = delegate
            prefs[KEY_INPUT_RESOLUTION] = inputResolution
            prefs[KEY_FIRST_LAUNCH_COMPLETED] = true
        }
    }

    suspend fun getSnapshot(): Snapshot {
        val prefs = context.dataStore.data.first()
        return Snapshot(
            model = prefs[KEY_MODEL] ?: 1,
            delegate = prefs[KEY_DELEGATE] ?: 0,
            detectionConf = prefs[KEY_DETECTION_CONF] ?: 0.5f,
            trackingConf = prefs[KEY_TRACKING_CONF] ?: 0.5f,
            presenceConf = prefs[KEY_PRESENCE_CONF] ?: 0.5f,
            inputResolution = prefs[KEY_INPUT_RESOLUTION] ?: 1,
            firstLaunchCompleted = prefs[KEY_FIRST_LAUNCH_COMPLETED] ?: true
        )
    }

    data class Snapshot(
        val model: Int,
        val delegate: Int,
        val detectionConf: Float,
        val trackingConf: Float,
        val presenceConf: Float,
        val inputResolution: Int,
        val firstLaunchCompleted: Boolean
    )
}