#pragma once

#ifdef MTR_ENABLED
    #include "minitrace.h"
    inline bool ___prof_init(const char* fileName, const char* processName, const char* threadName) {
        mtr_init(fileName);
        MTR_META_PROCESS_NAME(processName);
        MTR_META_THREAD_NAME(threadName);
        return true;
    }
    #define CPUPROF_BEGIN(a, b) MTR_BEGIN(a,b)
    #define CPUPROF_END(a, b)   MTR_END(a,b)
    #define CPUPROF_SCOPE(x, y) MTR_SCOPE(x,y)
    #define CPUPROF_INIT(a, b, c)  ___prof_init(a, b, c);
    #define CPUPROF_DEINIT()       \
    {                              \
        mtr_flush();               \
        mtr_shutdown();            \
    }
#elif NVTX_ENABLED
    #include "nvtx3/nvToolsExt.h"

    #define CONCATENATE_DETAIL(x, y) x##y
    #define CONCATENATE(x, y) CONCATENATE_DETAIL(x, y)

    // Macro to generate a unique name using __LINE__
    #define UNIQUE_NAME_LINE(base) CONCATENATE(base, __LINE__)

    // Macro to generate a unique name using __COUNTER__
    #define UNIQUE_NAME_COUNTER CONCATENATE(myscope_, __COUNTER__)
    class Tracer {
    public:
        Tracer(const char* name) {
            nvtxRangePushA(name);
        }
        ~Tracer() {
            nvtxRangePop();
        }
    };
    inline bool ___prof_init(const char*, const char*, const char*) {
        return false;
    }
    #define CPUPROF_BEGIN(a, b) nvtxRangePushA(b)
    #define CPUPROF_END(a, b)   nvtxRangePop()
    #define CPUPROF_SCOPE(x, y) Tracer UNIQUE_NAME_COUNTER(y)
    #define CPUPROF_INIT(a, b, c)  ___prof_init(a, b, c);
    #define CPUPROF_DEINIT() void(0)
#else
    inline bool ___prof_init(const char*, const char*, const char*) {
        return false;
    }

    #define CPUPROF_SCOPE(x, y) void(0)
    #define CPUPROF_BEGIN(a, b) void(0)
    #define CPUPROF_END(a, b)   void(0)
    #define CPUPROF_INIT(a, b, c) ___prof_init(a, b, c);
    #define CPUPROF_DEINIT() void(0)
#endif

