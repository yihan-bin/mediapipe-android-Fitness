package com.google.mediapipe.examples.poselandmarker.training

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.google.mediapipe.examples.poselandmarker.PoseLandmarkerHelper
import com.google.mediapipe.examples.poselandmarker.data.AppPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class TrainingViewModel(application: Application) : AndroidViewModel(application) {

    private val appPreferences = AppPreferences(application)

    private val _uiState = MutableStateFlow(TrainingUiState())
    val uiState: StateFlow<TrainingUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            appPreferences.selectedModel.collect { model ->
                _uiState.value = _uiState.value.copy(model = model)
            }
        }
        viewModelScope.launch {
            appPreferences.selectedDelegate.collect { delegate ->
                _uiState.value = _uiState.value.copy(delegate = delegate)
            }
        }
        viewModelScope.launch {
            appPreferences.disclaimerShown.collect { shown ->
                _uiState.value = _uiState.value.copy(disclaimerAccepted = shown)
            }
        }
    }

    fun updatePermission(granted: Boolean) {
        _uiState.value = _uiState.value.copy(hasCameraPermission = granted)
    }

    fun updateFeedback(message: String) {
        _uiState.value = _uiState.value.copy(feedbackMessage = message)
    }

    fun updateInferenceTime(ms: Long) {
        _uiState.value = _uiState.value.copy(inferenceTimeMs = ms)
    }

    fun updateCycleState(phase: Int, count: Int, progress: Float) {
        _uiState.value = _uiState.value.copy(
            phase = phase, cycleCount = count, phaseProgress = progress
        )
    }

    fun updateRunning(running: Boolean) {
        _uiState.value = _uiState.value.copy(isRunning = running)
    }

    fun setActionName(action: String) {
        _uiState.value = _uiState.value.copy(actionName = action)
    }

    fun setModel(model: Int) {
        viewModelScope.launch { appPreferences.setModel(model) }
    }

    fun setDelegate(delegate: Int) {
        viewModelScope.launch { appPreferences.setDelegate(delegate) }
    }

    fun acceptDisclaimer() {
        viewModelScope.launch {
            appPreferences.setDisclaimerShown(true)
            _uiState.value = _uiState.value.copy(disclaimerAccepted = true)
        }
    }

    fun modelName(model: Int): String = when (model) {
        PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_LITE -> "pose_landmarker_lite.task"
        PoseLandmarkerHelper.MODEL_POSE_LANDMARKER_HEAVY -> "pose_landmarker_heavy.task"
        else -> "pose_landmarker_full.task"
    }
}