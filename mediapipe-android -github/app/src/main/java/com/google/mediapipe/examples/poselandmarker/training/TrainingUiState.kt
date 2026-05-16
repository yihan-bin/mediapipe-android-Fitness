package com.google.mediapipe.examples.poselandmarker.training

data class TrainingUiState(
    val hasCameraPermission: Boolean = false,
    val isRunning: Boolean = false,
    val actionName: String = "squat",
    val model: Int = 0,
    val delegate: Int = 0,
    val feedbackMessage: String = "",
    val disclaimerAccepted: Boolean = false,
    val cycleCount: Int = 0,
    val phase: Int = 0,
    val phaseProgress: Float = 0f,
    val inferenceTimeMs: Long = 0L
)