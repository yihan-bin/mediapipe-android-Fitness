package com.google.mediapipe.examples.poselandmarker.data.db

import androidx.room.*
import kotlinx.coroutines.flow.Flow

@Dao
interface TrainingSessionDao {

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertSession(session: TrainingSessionEntity)

    @Update
    suspend fun updateSession(session: TrainingSessionEntity)

    @Query("SELECT * FROM training_sessions ORDER BY createdAt DESC")
    fun getAllSessions(): Flow<List<TrainingSessionEntity>>

    @Query("SELECT * FROM training_sessions WHERE sessionId = :id")
    suspend fun getSessionById(id: String): TrainingSessionEntity?

    @Query("DELETE FROM training_sessions WHERE sessionId = :id")
    suspend fun deleteSession(id: String)

    @Query("SELECT * FROM training_sessions WHERE actionName = :action ORDER BY createdAt DESC")
    suspend fun getSessionsByAction(action: String): List<TrainingSessionEntity>

    @Query("DELETE FROM training_sessions WHERE isComplete = 0 AND createdAt < :threshold")
    suspend fun cleanupIncomplete(threshold: Long)

    // 问题24/28：查询标准动作（isReference=true）
    @Query("SELECT * FROM training_sessions WHERE isReference = 1 ORDER BY createdAt DESC")
    fun getReferenceSessions(): Flow<List<TrainingSessionEntity>>

    // 查询指定动作的标准动作
    @Query("SELECT * FROM training_sessions WHERE isReference = 1 AND actionName = :action ORDER BY createdAt DESC")
    suspend fun getReferenceSessionsByAction(action: String): List<TrainingSessionEntity>
}