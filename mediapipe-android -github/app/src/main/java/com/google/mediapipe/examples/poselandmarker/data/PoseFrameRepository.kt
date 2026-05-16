package com.google.mediapipe.examples.poselandmarker.data

import android.content.Context
import android.util.Log
import com.google.mediapipe.examples.poselandmarker.data.db.FitnessDatabase
import com.google.mediapipe.examples.poselandmarker.data.db.TrainingSessionEntity
import com.google.mediapipe.examples.poselandmarker.proto.PoseFrameProto
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.CRC32

private const val TAG = "PoseFrameRepo"

class PoseFrameRepository(private val context: Context) {

    private val db = FitnessDatabase.getInstance(context)
    private val dao = db.trainingSessionDao()

    private val memoryFrames = java.util.Collections.synchronizedList(mutableListOf<PoseFrameProto.PoseFrame>())

    private var currentSessionId: String? = null
    private var currentPbFile: File? = null
    private var sessionStartMs = 0L
    private val crc32 = CRC32()
    private val running = AtomicBoolean(false)

    suspend fun startSession(actionName: String, modelVersion: String): String =
        withContext(Dispatchers.IO) {
            val sessionId = UUID.randomUUID().toString()
            currentSessionId = sessionId
            sessionStartMs = System.currentTimeMillis()
            crc32.reset()
            memoryFrames.clear()
            running.set(true)

            val dir = File(context.filesDir, "sessions")
            dir.mkdirs()
            currentPbFile = File(dir, "$sessionId.pb")

            dao.insertSession(
                TrainingSessionEntity(
                    sessionId = sessionId,
                    actionName = actionName,
                    actionDisplayName = actionName,
                    durationMs = 0L,
                    totalFrames = 0,
                    modelVersion = modelVersion,
                    createdAt = sessionStartMs,
                    hipCenterX = 0f,
                    hipCenterY = 0f,
                    hipCenterZ = 0f,
                    bodyScale = 1f,
                    pbFilePath = currentPbFile!!.absolutePath,
                    integrityChecksum = 0L,
                    isComplete = false,
                    isReference = false,
                    referenceName = ""
                )
            )

            Log.i(TAG, "startSession: id=$sessionId, action=$actionName, model=$modelVersion")
            sessionId
        }

    fun appendFrame(frame: PoseFrameProto.PoseFrame) {
        if (running.get()) {
            memoryFrames.add(frame)
        }
    }

    suspend fun endSession(
        calibHipX: Float,
        calibHipY: Float,
        calibHipZ: Float,
        bodyScale: Float
    ) = withContext(Dispatchers.IO) {
        running.set(false)

        val sessionId = currentSessionId
        if (sessionId == null) {
            Log.w(TAG, "endSession: no current session id, skip")
            return@withContext
        }

        val durationMs = System.currentTimeMillis() - sessionStartMs

        // 关键修复：synchronized 访问 synchronizedList 的迭代操作
        val framesToSave: List<PoseFrameProto.PoseFrame> = synchronized(memoryFrames) {
            memoryFrames.toList()
        }

        val file = currentPbFile
        if (file == null) {
            Log.w(TAG, "endSession: no PB file path, skip")
            return@withContext
        }

        Log.i(TAG, "endSession: sessionId=$sessionId, frames=${framesToSave.size}, durationMs=$durationMs, file=${file.absolutePath}")

        try {
            val batch = PoseFrameProto.PoseFrameBatch.newBuilder()
                .addAllFrames(framesToSave)
                .build()
            val bytes = batch.toByteArray()
            FileOutputStream(file, false).use { it.write(bytes) }
            crc32.reset()
            crc32.update(bytes)

            Log.i(TAG, "endSession: PB file written, ${bytes.size} bytes, crc=${crc32.value}")

            val existingSession = dao.getSessionById(sessionId)
            if (existingSession == null) {
                Log.e(TAG, "endSession: session not found in DB: $sessionId")
                return@withContext
            }

            dao.updateSession(
                existingSession.copy(
                    durationMs = durationMs,
                    totalFrames = framesToSave.size,
                    hipCenterX = calibHipX,
                    hipCenterY = calibHipY,
                    hipCenterZ = calibHipZ,
                    bodyScale = bodyScale,
                    integrityChecksum = crc32.value,
                    isComplete = true
                )
            )

            Log.i(TAG, "endSession: DB updated, totalFrames=${framesToSave.size}, isComplete=true")
        } catch (e: Exception) {
            Log.e(TAG, "endSession failed: ${e.message}", e)
        } finally {
            memoryFrames.clear()
        }
    }

    suspend fun markSessionInterrupted(
        calibHipX: Float = 0f,
        calibHipY: Float = 0f,
        calibHipZ: Float = 0f,
        bodyScale: Float = 1f
    ) {
        try {
            endSession(calibHipX, calibHipY, calibHipZ, bodyScale)
        } catch (e: Exception) {
            Log.e(TAG, "markSessionInterrupted failed: ${e.message}")
        }
    }

    suspend fun saveAsReferenceSession(
        sourceSessionId: String,
        referenceName: String,
        actionName: String,
        modelVersion: String
    ): String? = withContext(Dispatchers.IO) {
        try {
            val sourceSession = dao.getSessionById(sourceSessionId)
                ?: return@withContext null
            val sourceFile = File(sourceSession.pbFilePath)
            if (!sourceFile.exists()) return@withContext null

            val refDir = File(context.filesDir, "references")
            refDir.mkdirs()
            val refId = UUID.randomUUID().toString()
            val refFile = File(refDir, "$refId.pb")
            sourceFile.copyTo(refFile, overwrite = true)

            val refSession = TrainingSessionEntity(
                sessionId = refId,
                actionName = actionName,
                actionDisplayName = referenceName,
                durationMs = sourceSession.durationMs,
                totalFrames = sourceSession.totalFrames,
                modelVersion = modelVersion,
                createdAt = System.currentTimeMillis(),
                hipCenterX = sourceSession.hipCenterX,
                hipCenterY = sourceSession.hipCenterY,
                hipCenterZ = sourceSession.hipCenterZ,
                bodyScale = sourceSession.bodyScale,
                pbFilePath = refFile.absolutePath,
                integrityChecksum = sourceSession.integrityChecksum,
                isComplete = true,
                isReference = true,
                referenceName = referenceName
            )
            dao.insertSession(refSession)
            refId
        } catch (e: Exception) {
            Log.e(TAG, "saveAsReferenceSession failed: ${e.message}")
            null
        }
    }

    suspend fun loadFrames(sessionId: String): List<PoseFrameProto.PoseFrame>? =
        withContext(Dispatchers.IO) {
            try {
                val session = dao.getSessionById(sessionId) ?: run {
                    Log.w(TAG, "loadFrames: session not found: $sessionId")
                    return@withContext null
                }
                val file = File(session.pbFilePath)
                if (!file.exists() || file.length() == 0L) {
                    Log.w(TAG, "loadFrames: PB file not found or empty: ${session.pbFilePath}")
                    return@withContext null
                }
                val bytes = file.readBytes()
                if (bytes.isEmpty()) return@withContext null
                val batch = PoseFrameProto.PoseFrameBatch.parseFrom(bytes)
                Log.i(TAG, "loadFrames: loaded ${batch.framesCount} frames for $sessionId")
                batch.framesList.takeIf { it.isNotEmpty() }
            } catch (e: Exception) {
                Log.e(TAG, "loadFrames failed for $sessionId: ${e.message}")
                null
            }
        }

    fun getAllSessions(): Flow<List<TrainingSessionEntity>> =
        dao.getAllSessions().catch { e ->
            Log.e(TAG, "getAllSessions flow error: ${e.message}")
            emit(emptyList())
        }

    fun getReferenceSessions(): Flow<List<TrainingSessionEntity>> =
        dao.getReferenceSessions().catch { e ->
            Log.e(TAG, "getReferenceSessions flow error: ${e.message}")
            emit(emptyList())
        }

    suspend fun getSessionById(sessionId: String): TrainingSessionEntity? =
        withContext(Dispatchers.IO) {
            try { dao.getSessionById(sessionId) }
            catch (e: Exception) { Log.e(TAG, "getSessionById failed: ${e.message}"); null }
        }

    suspend fun getSessionsByAction(action: String): List<TrainingSessionEntity> =
        withContext(Dispatchers.IO) {
            try { dao.getSessionsByAction(action) }
            catch (e: Exception) { Log.e(TAG, "getSessionsByAction failed: ${e.message}"); emptyList() }
        }

    suspend fun deleteSession(sessionId: String) = withContext(Dispatchers.IO) {
        try {
            val session = dao.getSessionById(sessionId)
            session?.pbFilePath?.let {
                try { File(it).delete() } catch (_: Exception) {}
            }
            dao.deleteSession(sessionId)
        } catch (e: Exception) {
            Log.e(TAG, "deleteSession failed: ${e.message}")
        }
    }

    fun cleanup() {
        running.set(false)
        memoryFrames.clear()
    }
}