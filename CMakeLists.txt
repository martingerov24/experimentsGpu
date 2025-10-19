cmake_minimum_required(VERSION 3.20)
project (computer-vision LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS} -D_CRT_SECURE_NO_WARNINGS=1 -D_UNICODE -DUNICODE")
set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS} -D_CRT_SECURE_NO_WARNINGS=1 -D_UNICODE -DUNICODE")

include(FetchContent)
set(SPDLOG_BUILD_SHARED OFF)
set(SPDLOG_BUILD_STATIC ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
FetchContent_Declare(fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt.git
    GIT_TAG "9.1.0"
)
FetchContent_MakeAvailable(fmt)

FetchContent_Declare(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG "v1.11.0"
)
FetchContent_MakeAvailable(spdlog)

find_package(OpenMP REQUIRED)
find_package(CUDA REQUIRED)

file(GLOB SRCS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
set(PLUGIN_SOURCES ${PLUGIN_SOURCES} ${SRCS})
set(PLUGIN_INCLUDES ${PLUGIN_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR}/src/)

add_subdirectory(src/common)
add_subdirectory(src/device_kernels)
add_subdirectory(src/image)
add_subdirectory(src/third_party)

message(STATUS "Plugin Sources: ${PLUGIN_SOURCES}")
set(SOURCES
    ${PLUGIN_SOURCES}
    src/main.cpp
)
add_executable(${PROJECT_NAME} ${SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE
    ${PLUGIN_INCLUDES}
    ${CUDA_INCLUDE_DIRS}
)

target_link_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_BINARY_DIR}
)

target_link_libraries(${PROJECT_NAME} PUBLIC
    ${CUDA_LIBS}
    fmt::fmt
    spdlog
    cuda
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
)