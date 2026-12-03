cmake_minimum_required(VERSION 3.10)
project(ProbCollision CXX)

# Linux/macOS build of the ICRA 2012 probability-of-collision code
# (Patil, van den Berg, Alterovitz). The original Visual Studio projects
# (*.vcxproj, *.sln) are kept for reference but are no longer maintained.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wno-sign-compare -Wno-unused-variable -Wno-unused-but-set-variable)

# 2D car-like robot (paper Sec. V-A)
add_executable(lqgmp2d LQGMP/probcol.cpp LQGMP/bsp2D.cpp)
target_include_directories(lqgmp2d PRIVATE include LQGMP)

# 3D bevel-tip steerable needle (paper Sec. V-B)
add_executable(lqgmp3d LQGMP3D/probcol.cpp)
target_include_directories(lqgmp3d PRIVATE include LQGMP3D)
