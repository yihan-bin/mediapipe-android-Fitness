package com.google.mediapipe.examples.poselandmarker

// 路径: app/src/main/java/com/google/mediapipe/examples/poselandmarker/MainActivity.kt
//
// 问题4修复：
//   menu_bottom_nav.xml 中的 training_fragment 菜单项在 nav_graph.xml 中没有对应 fragment 节点
//   因此 navController.navigate(R.id.training_fragment) 会抛出 IllegalArgumentException 导致崩溃
//   修复：training_fragment 点击时通过 startActivity(Intent) 跳转，不走 NavController
//   其余三个菜单项（settings/gallery/history）走 NavController，nav_graph 中有对应节点
//
//   menu_bottom_nav.xml 本身可被用户点击到（通过底部导航栏），不是隐藏界面，保留。
//   info_bottom_sheet.xml 无任何布局引用，用户不可达，应删除（操作说明见文末）。

import android.content.Intent
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.navigation.fragment.NavHostFragment
import androidx.navigation.ui.setupWithNavController
import com.google.mediapipe.examples.poselandmarker.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val navHostFragment =
            supportFragmentManager.findFragmentById(R.id.fragment_container) as NavHostFragment
        val navController = navHostFragment.navController

        // setupWithNavController 负责 selected state 高亮同步
        binding.navigation.setupWithNavController(navController)

        binding.navigation.setOnItemSelectedListener { item ->
            when (item.itemId) {
                R.id.training_fragment -> {
                    // 问题4：training 通过独立 Activity 承载，不走 NavController
                    // 否则 nav_graph 中无此 destination 会崩溃
                    startActivity(Intent(this, TrainingActivity::class.java))
                    false  // 返回 false 不更新 bottom nav selected state（停留在当前tab）
                }
                R.id.settings_fragment,
                R.id.gallery_fragment,
                R.id.history_fragment -> {
                    try {
                        navController.navigate(item.itemId)
                    } catch (e: Exception) {
                        // 防止重复点击同一页面抛出的 IllegalArgumentException
                    }
                    true
                }
                else -> false
            }
        }
    }
}