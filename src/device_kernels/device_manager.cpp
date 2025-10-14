#include "device_manager.h"
#include "error_checking.h"
#include <cassert>
#include <fstream>
#include "spdlog/spdlog.h"

using namespace supreme;
using namespace supreme::cuda;

CUstream supreme::cuda::createCudaStreamOrExit() {
    CUstream stream;
    CUresult cudaError = cuStreamCreate(&stream, 0);
    if (cudaError != CUDA_SUCCESS) {
        spdlog::error("Could not create CUDA stream createCudaStreamHelper");
        exit (-1);
    }
    return stream;
}

// Using Rai class to map the resourcess, because if the previous resource is not unmapped(in case of an error, for example), all the following maps will
// throw an error. (CUDA_ERROR_INVALID_VALUE)
EglCudaInteropRaii::~EglCudaInteropRaii() { freeMem(); }
int EglCudaInteropRaii::init(const void* eglImage) {
    int result = freeMem();
    SUPREME_CHECK(SupremeErrorType::DEFAULT, result, "Could not free memory");
    Device& device = supreme::cuda::getDevice(0);
    result = device.makeCurrent();
    SUPREME_CHECK(SupremeErrorType::DEFAULT, result, "Could not make current in EglCudaInteropRaii");
    CUresult cudaStatus = cuGraphicsEGLRegisterImage(&pResource, (EGLImageKHR)eglImage, CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "cuGraphicsEGLRegisterImage");

    cudaStatus = cuGraphicsResourceGetMappedEglFrame(&eglFrame, pResource, 0, 0);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "cuGraphicsResourceGetMappedEglFrame");

    pitch = eglFrame.pitch;
    size_t size;
    cudaStatus = cuGraphicsResourceGetMappedPointer(&devicePtr, &size, pResource);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "cuGraphicsResourceGetMappedPointer");
    return SUPREME_SUCCESS;
}

int EglCudaInteropRaii::freeMem() {
    if (pResource == nullptr) {
        return SUPREME_SUCCESS;
    }
    CUresult cudaStatus = cuGraphicsUnregisterResource(pResource);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "cuGraphicsUnregisterResource");
    pResource = nullptr;
    return SUPREME_SUCCESS;
}

DeviceManager::DeviceManager() : initialized(0), numDevices(0) {}
DeviceManager::~DeviceManager() { deinit(); }

DeviceManager& DeviceManager::getInstance(int emulation) {
    static DeviceManager instance;
    instance.init(emulation);
    return instance;
}

Device& supreme::cuda::getDevice(int device) {
    DeviceManager &devman = DeviceManager::getInstance();
    if (devman.getDeviceCount() == 0) {
        throw std::runtime_error("No cuda devices");
    }
    return devman.getDevice(device);
}

int DeviceManager::init(int emulation) {
    //Nothing to do if already initialized.
    if (initialized) {
        return SUPREME_SUCCESS;
    }
    std::lock_guard<std::mutex> lck (mtx);
    if (initialized) {
        return SUPREME_SUCCESS;
    }

    CUresult err = cuInit(0);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuInit");

    err = cuDeviceGetCount(&numDevices);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetCount");

    devices.reserve(numDevices);
    for (int i = 0; i < numDevices; i++) {
        Device device;
        devices.emplace_back(std::move(device));
        Device& devInfo = devices[i];
        int defError = getDeviceInfo(i, devInfo);
        SUPREME_CHECK(SupremeErrorType::DEFAULT, defError, "getDeviceInfo failed");
    }
    initialized = 1;
    return SUPREME_SUCCESS;
}

int DeviceManager::getDeviceInfo(int deviceIndex, Device &devInfo) {
    CUresult err = CUDA_SUCCESS;

    devInfo.params.devId = deviceIndex;
    CUdevice device = 0;
    err = cuDeviceGet(&device, deviceIndex);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGet");
    devInfo.handle = device;

    char pciBusId[256];
    err = cuDeviceGetPCIBusId(pciBusId, 256, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetPCIBusId");

    devInfo.params.pciBusId = std::string(pciBusId);

    char name[256];
    err = cuDeviceGetName(name, 256, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetName");
    devInfo.params.name = std::string(name);

    CUdevprop prop;
    err = cuDeviceGetProperties(&prop, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetProperties");

    devInfo.params.maxThreadsPerBlock = prop.maxThreadsPerBlock;
    devInfo.params.sharedMemPerBlock = prop.sharedMemPerBlock;
    devInfo.params.warpSize = prop.SIMDWidth;
    devInfo.params.clockRate = prop.clockRate;

    int value;
    CUdevice_attribute attrib;

    attrib = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR;
    err = cuDeviceGetAttribute(&value, attrib, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetAttribute #1");
    devInfo.params.ccmajor = value;

    attrib = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR;
    err = cuDeviceGetAttribute(&value, attrib, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetAttribute #2");

    devInfo.params.ccminor = value;

    attrib = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR;
    err = cuDeviceGetAttribute(&value, attrib, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetAttribute #3");

    devInfo.params.maxThreadsPerMP = value;

    attrib = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
    err = cuDeviceGetAttribute(&value, attrib, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetAttribute #4");

    devInfo.params.multiProcessorCount = value;

    attrib = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID;
    err = cuDeviceGetAttribute(&value, attrib, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetAttribute #5");

    devInfo.params.busId = value;

    attrib = CUdevice_attribute::CU_DEVICE_ATTRIBUTE_TCC_DRIVER;
    err = cuDeviceGetAttribute(&value, attrib, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceGetAttribute #6");
    devInfo.params.tccMode = value;

    size_t bytes;
    err = cuDeviceTotalMem(&bytes, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDeviceTotalMem");

    devInfo.params.memory = bytes;

    CUcontext ctx = nullptr;
    err = cuDevicePrimaryCtxRetain(&ctx, device);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDevicePrimaryCtxRetain");

    devInfo.context = ctx;
    return SUPREME_SUCCESS;
}

Device& DeviceManager::getDevice(int index) {
    return devices[index];
}

int DeviceManager::deinit() {
    devices.clear();
    initialized = 0;
    numDevices = 0;
    return SUPREME_SUCCESS;
}

int Device::makeCurrent() {
    CUcontext currentCtx = nullptr;
    if (context == nullptr) {
        CUresult err = cuDevicePrimaryCtxRetain(&context, handle);
        SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuDevicePrimaryCtxRetain");
    }

    CUresult err = cuCtxGetCurrent(&currentCtx);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuCtxGetCurrent");

    if (currentCtx == context) {
        return SUPREME_SUCCESS;
    }

    err = cuCtxSetCurrent(context);
    SUPREME_CHECK(SupremeErrorType::CUDA, err, "cuCtxSetCurrent");
    return SUPREME_SUCCESS;
}

bool fileExists(const std::string& filename) {
	std::fstream file(filename);
	if (!file.is_open()) {
		return false;
	}
	return true;
}

int DeviceProgram::init(
    Device& device,
    const char* filename,
    const char* funcitonName
) {
    int result = device.makeCurrent();
    SUPREME_CHECK(SupremeErrorType::DEFAULT, result, "could not make current in device init");
    return setFunction(filename, funcitonName);
}

int DeviceProgram::setFunction(
    const char* filename,
    const char* funcitonName
) {
    if(filename == nullptr) {
        spdlog::error("ptx filename is nullptr");
        return CUDA_ERROR_INVALID_PTX;
    }
    if (!fileExists(filename)) {
        spdlog::error("ptx file {} does not exist", filename);
        return CUDA_ERROR_INVALID_PTX;
    }
    CUresult cudaStatus = cuModuleLoad(&getProgram(), filename);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "cuModuleLoad");

    cudaStatus = cuModuleGetFunction(&getFunction(), getProgram(), funcitonName);
    SUPREME_CHECK(SupremeErrorType::CUDA, cudaStatus, "cuModuleGetFunction");
	return cudaStatus;
}

const std::string Device::getInfo() const {
    std::string message = "";

    const float totalMemory = float(params.memory) / float(1024 * 1024 * 1024);
    const float sharedMemory = float(params.sharedMemPerBlock) / float(1024);

    std::string driverMode = "";
    switch(params.tccMode) {
    case 0: driverMode = "WDDM"; break;
    case 1: driverMode = "TCC"; break;
    default:
        driverMode = "Unknown"; break;
    }

    const int buffSize = 1024;
    char buff[buffSize];
    snprintf(buff, buffSize, "Device[%d] is : %s\n\n", params.devId, params.name.c_str()); message += buff;
    snprintf(buff, buffSize, "\tPCI Bus ID                     : %s\n", params.pciBusId.c_str());  message += buff;
    snprintf(buff, buffSize, "\tDriver mode                    : %s\n", driverMode.c_str());  message += buff;
    snprintf(buff, buffSize, "\tClock Rate                     : %dMhz\n", params.clockRate/1000);   message += buff;
    snprintf(buff, buffSize, "\tTotal global memory            : %.1f GB\n", totalMemory);    message += buff;
    snprintf(buff, buffSize, "\tShared memory                  : %.1f KB\n", sharedMemory);   message += buff;
    snprintf(buff, buffSize, "\tCompute Capability             : %d.%d\n", params.ccmajor, params.ccminor);     message += buff;
    snprintf(buff, buffSize, "\tWarp size                      : %d\n", params.warpSize);            message += buff;
    snprintf(buff, buffSize, "\tMax threads per block          : %d\n", params.maxThreadsPerBlock);  message += buff;
    snprintf(buff, buffSize, "\tMax threads per multiprocessor : %d\n", params.maxThreadsPerMP);     message += buff;
    snprintf(buff, buffSize, "\tNumber of multiprocessors      : %d\n", params.multiProcessorCount); message += buff;

    message += "\n";
    return message;
}
int DeviceProgram::freeMem() {
    if (program) {
        // CUresult res = cuModuleUnload(program);
        // SUPREME_CHECK(SupremeErrorType::CUDA, res, "cuModuleUnload");
        // program = nullptr;
    }
    return SUPREME_SUCCESS;
}

void Device::freeMem() {
    // if(context) {
    //     CUresult result = cuDevicePrimaryCtxRelease(handle);
    //     CHECK_CUDA_STATUS_M_NO_RET(result, "Could not release context");
    // }
}
