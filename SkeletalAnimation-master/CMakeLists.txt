cmake_minimum_required(VERSION 3.10)
project(main)

set(LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/lib")

add_executable(main src/main.cpp src/nuklear_impl.c)
set_property(TARGET main PROPERTY CXX_STANDARD 11)

# Nuklear: the small GUI panel (header-only, ships in GLFW's deps folder)
target_include_directories(main PRIVATE "${LIB_DIR}/glfw/deps")

# The model whose skeleton is shown (absolute path, so it works from any folder)
target_compile_definitions(main PRIVATE MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/res/aj/aj.dae"
                                         RES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/res/aj"
                                         FEMALE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/res/female/female.glb"
                                         MALE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/res/male/male.glb")

# OpenGL (the system library: old-style glBegin/glEnd, no shaders needed)
find_package(OpenGL REQUIRED)
target_link_libraries(main OpenGL::GL)

# GLFW: window + keyboard
set(GLFW_BUILD_EXAMPLES OFF CACHE INTERNAL "")
set(GLFW_BUILD_TESTS OFF CACHE INTERNAL "")
set(GLFW_BUILD_DOCS OFF CACHE INTERNAL "")
set(GLFW_INSTALL OFF CACHE INTERNAL "")
add_subdirectory("${LIB_DIR}/glfw")
target_link_libraries(main glfw)

# GLM: math (header only)
target_include_directories(main PRIVATE "${LIB_DIR}/glm")

# Assimp: loads the model file
set(ASSIMP_BUILD_TESTS OFF CACHE INTERNAL "")
set(ASSIMP_BUILD_ASSIMP_TOOLS OFF CACHE INTERNAL "")
set(ASSIMP_NO_EXPORT ON CACHE INTERNAL "")
add_subdirectory("${LIB_DIR}/assimp")
target_link_libraries(main assimp)
