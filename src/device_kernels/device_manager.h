#pragma once
#include <cuda.h>
#include <string>
#include <vector>
#include <mutex>
#include <cudaEGL.h>

namespace cuda {
    CUstream createCudaStreamOrExit();
    //Parameters
    struct Params {
        std::string name;         //< Name of the device as returned by the CUDA API
        std::string pciBusId;     //< Identifier of the PCI lane on which this device resides
        size_t memory;            //< Total memory in bytes
        size_t sharedMemPerBlock; //< Total shared memory per block in bytes
        int ccmajor;              //< CUDA Compute Capability major version number
        int ccminor;              //< CUDA Compute Capability minor version number
        int warpSize;             //< Number of threads in a warp. Most probably 32
        int multiProcessorCount;  //< Number of SMs in the GPU
        int maxThreadsPerBlock;   //< Maximum number of threads that can work concurrently in a block
        int maxThreadsPerMP;      //< Maximum number of threads that can work concurrently in a SM
        int devId;                //< The index of this device
        int busId;                //< Index of the PCI bus on which the device is mounted
        int tccMode;              //< True if device is running in Tesla Compute Cluster mode
        int clockRate;            //< Device clock rate in MHz
        unsigned nvLink;          //< A bitmask, the position of every high bit marks the device index from which we can read memory

        Params() :
            name("Unknown"),
            pciBusId(""),
            memory(0),
            sharedMemPerBlock(0),
            ccmajor(-1),
            ccminor(-1),
            warpSize(-1),
            multiProcessorCount(-1),
            maxThreadsPerBlock(-1),
            maxThreadsPerMP(-1),
            devId(-1),
            busId(-1),
            tccMode(-1),
            clockRate(-1),
            nvLink(0)
        {}
    };
    struct Device;
    struct ThreadData;

    struct CompileOptions {
        int maxThreads;
    };

    enum class ArrayViewType {
        NONE,
        SURFACE,
        TEXTURE
    };

    struct NvmmArrayView {
        CUarray arrayObj = nullptr;
        CUsurfObject surfObj = 0;
        CUtexObject texObj = 0;
    };

    struct NvmmEglResourceRaii {
    public:
        NvmmEglResourceRaii() = default;
        [[nodiscard]] int init(
            void* eglImage,
            ArrayViewType type = ArrayViewType::TEXTURE
        );
        [[nodiscard]] int freeMem();
        ~NvmmEglResourceRaii();
    public:
        CUgraphicsResource res = nullptr;
        NvmmArrayView arrayView;
        CUeglFrame egl{};
        ArrayViewType type = ArrayViewType::NONE;
        int planes = 0;
    };

    struct EglCudaInteropRaii {
    public:
        EglCudaInteropRaii() = default;
        [[nodiscard]] int init(const void* eglImage);
        [[nodiscard]] int freeMem();
        ~EglCudaInteropRaii();
    public:
        CUgraphicsResource pResource = nullptr;
        CUdeviceptr devicePtr;
        CUeglFrame eglFrame;
        int pitch;
    };

    struct DeviceProgram {
    private:
        int setFunction(const char* filename, const char* funcitonName);
    public:
        DeviceProgram():
            program(nullptr),
            function(nullptr)
        {}
        DeviceProgram(const DeviceProgram& device) = delete;
        DeviceProgram operator=(const DeviceProgram& device) = delete;
        DeviceProgram(DeviceProgram&& device) noexcept = default;
        DeviceProgram& operator=(DeviceProgram&& device) noexcept = default;

        //get the program associated with the device
        CUmodule& getProgram() { return program; }
        //get the function param, can be nullptr
        CUfunction& getFunction() { return function; }
        //set CUfunction
        ///@param filename is the ptx associated with the function you want to run
        ///@param funcitonName is the function to invoke form the file
        [[nodiscard]] int init(Device& device, const char* filename, const char* funcitonName);
        //Delete the CUmodule
        [[nodiscard]] int freeMem();
        ~DeviceProgram() { freeMem(); }
    private:
        CUmodule program;  //< Handle to the compiled DeviceProgram
        CUfunction function;
    };

    // A containter for CUDA device information
    struct Device {
        friend struct DeviceManager;
        //Methods
        Device(const Device& device) = delete;
        Device operator=(const Device& device) = delete;
        Device(Device&& device) noexcept = default;
        Device& operator=(Device&& device) noexcept = default;
        //Constructs the device and inits all params with nullptr
        Device():
            handle(-1),
            context(nullptr),
            maxThreads(1024)
        {}
        //Free Mem currently does not do anything. Cannot release the contect, because VPI is using it.
        void freeMem();
        //freemem
        ~Device() {
            freeMem();
        }
        //geting information from the gpu, can be print
        const std::string getInfo() const; // Produce a string out of the contained device info and return it
        // Get the device context
        CUcontext getContext() const { return context; }
        //get handle of CUdevice as const
        const CUdevice& getHandle() const { return handle; }
        //handle of CUdevice as non const
        CUdevice& getHandle() { return handle; }
        //make the context current, or create a new one
        [[nodiscard]] int makeCurrent();
        //returns the max threads that can be ran on device
        int getMaxThreads() const { return maxThreads; }
    private:
        Params params;
        CUdevice handle;   //< Handle to the CUDA device
        CUcontext context = nullptr; //< Handle to the CUDA context associated with this device
        int maxThreads; //< Maximum number of threads allowed per block
    };

    enum class DeviceError {
        DEVICE_SUCCESS,
        NoDevicesFound,
        PtxSourceNotFound,
        InvalidPtx,
    };
    /**
     * Retrieves the device specified by the index or the default device if no index is specified.
     * @param device Index of the desired device.
     * @return Reference to the requested Device.
     * @throw std::runtime_error if no CUDA devices are available.
     */
    cuda::Device& getDevice(int device = 0);
    // Main GPU management class. A singleton class. You cannot create it explicitly
    // In order to obtain an instance of it you need to call the getInstance() method
    // It is responsible for initializing, deinitializing the GPU devices.
    // Can be asked to provide information for a particular device
    // The process method would start the processing on the GPU
    struct DeviceManager {
        // The only way to obtain an instance of an object is through this method
        static DeviceManager& getInstance(int emulation=0);
        // Frees all resources held by the instance
        [[nodiscard]] int deinit();
        // Destructor. Should call deinit();
        ~DeviceManager();
        // Return a const reference to the device with given index. Caller MUST ensure that the index is less than numDevices!
        Device& getDevice(int index);
        int getDeviceCount() const { return numDevices; }

    private:
        // Ask for information about a particular device
        // @param deviceIndex The index of the device that we are querying
        // @param devInfo A container where the device data will be populated
        // @returns 0 on success
        int getDeviceInfo(int deviceIndex, cuda::Device &devInfo);
        // Queries the system for GPU devices, sets the numDevices member accordingly, populates the devices list
        // @returns 0 on success
        [[nodiscard]] int init(int emulation);
        // Check whether the GPU manager has successfully been initialized.
        // returns 1 if the init() method has already been called
        int isInitialized() const { return initialized; }
        int initialized;                 //< A flag to tell us whether the class methods are safe to be called.
        int numDevices;                  //< The number of devices in the system. Populated by init()
        std::vector<cuda::Device> devices;     //< An array containing per-device information
        DeviceManager();                               //< Private constructor. We don't want anyone to create objects of this type.
        DeviceManager(DeviceManager const&) = delete;  //< Remove copy constructor. We don't want anyone to copy objects of this type.
        void operator=(DeviceManager const&) = delete; //< Remove operator=. We don't want anyone to copy objects of this type.
        std::mutex mtx;
    };
} // namespace cuda

