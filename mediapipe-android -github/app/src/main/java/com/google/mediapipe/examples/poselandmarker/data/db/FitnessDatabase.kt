package com.google.mediapipe.examples.poselandmarker.data.db

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase

@Database(
    entities = [TrainingSessionEntity::class],
    version = 2,
    exportSchema = false
)
abstract class FitnessDatabase : RoomDatabase() {

    abstract fun trainingSessionDao(): TrainingSessionDao

    companion object {
        @Volatile private var INSTANCE: FitnessDatabase? = null

        /**
         * Migration 1→2：新增 isReference（INTEGER DEFAULT 0）和 referenceName（TEXT DEFAULT ''）
         * fallbackToDestructiveMigration 作为最终兜底，但优先尝试迁移
         */
        val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(database: SupportSQLiteDatabase) {
                database.execSQL(
                    "ALTER TABLE training_sessions ADD COLUMN isReference INTEGER NOT NULL DEFAULT 0"
                )
                database.execSQL(
                    "ALTER TABLE training_sessions ADD COLUMN referenceName TEXT NOT NULL DEFAULT ''"
                )
            }
        }

        fun getInstance(context: Context): FitnessDatabase =
            INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    FitnessDatabase::class.java,
                    "fitness_db"
                )
                    .addMigrations(MIGRATION_1_2)
                    .fallbackToDestructiveMigration()
                    .build()
                    .also { INSTANCE = it }
            }
    }
}