set(CMAKE_CUDA_ARCHITECTURES 80)
#@CONFIGURATION
set(kernel_folder ${CMAKE_CURRENT_SOURCE_DIR}/kernels)
set(kernel_names "letterbox" "base64enc" "disparity_to_depth" "extract_z_channel" "to_grayscale" "normalize" "apply_threshold")
#~@CONFIGURATION

if(DEFINED kernel_folder AND NOT kernel_folder STREQUAL "")
    if(DEFINED kernel_names AND NOT kernel_names STREQUAL "")
        if (WIN32)
            set(NVCC "${CUDA_PATH}/bin/nvcc.exe")
        else()
            set(NVCC "${CUDA_PATH}/bin/nvcc")
        endif()

        set(NVCC_FLAGS
            -m64
            --use_fast_math
            -cudart static
            --std=c++17
            --expt-relaxed-constexpr
            --gpu-architecture=compute_${CMAKE_CUDA_ARCHITECTURES}
            --gpu-code=sm_${CMAKE_CUDA_ARCHITECTURES},compute_${CMAKE_CUDA_ARCHITECTURES}
            -O3
        )
        foreach(kernel IN LISTS kernel_names)
            set(SOURCE_FILE ${kernel_folder}/${kernel}.cu)
            set(OUTPUT_FILE ${CMAKE_BINARY_DIR}/${kernel}.ptx)

            set(EXECUTE_COMMAND
                ${NVCC}
                ${NVCC_FLAGS}
                -ccbin ${CMAKE_CXX_COMPILER}
                ${GPU_INCLUDES}
                -ptx -o ${OUTPUT_FILE} ${SOURCE_FILE}
            )
            add_custom_target(${kernel} ALL DEPENDS ${OUTPUT_FILE})

            add_custom_command(
                COMMAND    ${EXECUTE_COMMAND}
                DEPENDS    ${SOURCE_FILE}
                OUTPUT     ${OUTPUT_FILE}
            )
            install(FILES ${OUTPUT_FILE} DESTINATION ${CMAKE_BINARY_DIR})
        endforeach()
    endif()
endif()

file(GLOB SRCS *.cpp)
set(PLUGIN_SOURCES ${PLUGIN_SOURCES} ${SRCS} PARENT_SCOPE)
set(PLUGIN_INCLUDES ${PLUGIN_INCLUDES} ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)