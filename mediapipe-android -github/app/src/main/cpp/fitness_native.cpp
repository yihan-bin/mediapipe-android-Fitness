// app/src/main/cpp/fitness_native.cpp
// 库入口文件：仅加载 fitness_engine.cpp 中的 JNI 实现
// 不包含带 namespace 的头文件，避免符号冲突

// 所有 JNI 导出函数实现位于 fitness_engine.cpp
// 此文件作为编译入口占位符，保持编译单元非空

static void _fitness_native_init() {}