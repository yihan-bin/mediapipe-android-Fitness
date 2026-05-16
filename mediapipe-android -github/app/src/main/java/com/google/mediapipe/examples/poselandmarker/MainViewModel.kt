package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/MainViewModel.kt
//
// 【P1 同步修复】适配 AppPreferences.Snapshot 新增 firstLaunchCompleted 字段
// 不影响主流程，仅为字段一致性

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.google.mediapipe.examples.poselandmarker.data.AppPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val appPrefs = AppPreferences(application)

    var currentModel: Int = PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_FULL
        private set
    var currentDelegate: Int = PoseLandmarkerHelper.DELEGATE_CPU
        private set
    var currentMinPoseDetectionConfidence: Float = 0.5f
        private set
    var currentMinPoseTrackingConfidence: Float = 0.5f
        private set
    var currentMinPosePresenceConfidence: Float = 0.5f
        private set
    var currentInputResolution: Int = 0
        private set

    private val _snapshotLoaded = MutableStateFlow(false)
    val snapshotLoaded: StateFlow<Boolean> = _snapshotLoaded

    private val _actionFeedback = MutableStateFlow("")
    val actionFeedback: StateFlow<String> = _actionFeedback

    private val _inferenceTime = MutableStateFlow(0L)
    val inferenceTime: StateFlow<Long> = _inferenceTime

    init {
        viewModelScope.launch {
            val snapshot = appPrefs.getSnapshot()
            currentModel = snapshot.model
            currentDelegate = snapshot.delegate
            currentMinPoseDetectionConfidence = snapshot.detectionConf
            currentMinPoseTrackingConfidence = snapshot.trackingConf
            currentMinPosePresenceConfidence = snapshot.presenceConf
            currentInputResolution = snapshot.inputResolution
            _snapshotLoaded.value = true
        }

        viewModelScope.launch { appPrefs.selectedModel.collect { currentModel = it } }
        viewModelScope.launch { appPrefs.selectedDelegate.collect { currentDelegate = it } }
        viewModelScope.launch { appPrefs.detectionConf.collect { currentMinPoseDetectionConfidence = it } }
        viewModelScope.launch { appPrefs.trackingConf.collect { currentMinPoseTrackingConfidence = it } }
        viewModelScope.launch { appPrefs.presenceConf.collect { currentMinPosePresenceConfidence = it } }
        viewModelScope.launch { appPrefs.inputResolution.collect { currentInputResolution = it } }
    }

    fun setModel(model: Int) {
        currentModel = model
        viewModelScope.launch { appPrefs.setModel(model) }
    }
    fun setDelegate(delegate: Int) {
        currentDelegate = delegate
        viewModelScope.launch { appPrefs.setDelegate(delegate) }
    }
    fun setMinPoseDetectionConfidence(c: Float) {
        currentMinPoseDetectionConfidence = c
        viewModelScope.launch { appPrefs.setDetectionConf(c) }
    }
    fun setMinPoseTrackingConfidence(c: Float) {
        currentMinPoseTrackingConfidence = c
        viewModelScope.launch { appPrefs.setTrackingConf(c) }
    }
    fun setMinPosePresenceConfidence(c: Float) {
        currentMinPosePresenceConfidence = c
        viewModelScope.launch { appPrefs.setPresenceConf(c) }
    }
    fun setInputResolution(res: Int) {
        currentInputResolution = res
        viewModelScope.launch { appPrefs.setInputResolution(res) }
    }
    fun setFeedback(msg: String) { _actionFeedback.value = msg }
    fun setInferenceTime(ms: Long) { _inferenceTime.value = ms }
}