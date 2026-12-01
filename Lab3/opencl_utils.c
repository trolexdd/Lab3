#include "opencl_utils.h"

#include <stdio.h>
#include <CL/cl.h>

int opencl_print_devices(void)
{
    cl_uint platform_count = 0;

    cl_int error = clGetPlatformIDs(
        0,
        NULL,
        &platform_count
    );

    if (error != CL_SUCCESS)
    {
        printf("clGetPlatformIDs failed: %d\n", error);
        return 0;
    }

    printf("OpenCL platforms found: %u\n", platform_count);

    cl_platform_id platform;

    error = clGetPlatformIDs(
        1,
        &platform,
        NULL
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to get OpenCL platform: %d\n", error);
        return 0;
    }

    char platform_name[256];

    error = clGetPlatformInfo(
        platform,
        CL_PLATFORM_NAME,
        sizeof(platform_name),
        platform_name,
        NULL
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to get platform name: %d\n", error);
        return 0;
    }

    printf("Platform: %s\n", platform_name);

    cl_device_id device;

    error = clGetDeviceIDs(
        platform,
        CL_DEVICE_TYPE_GPU,
        1,
        &device,
        NULL
    );

    if (error != CL_SUCCESS)
    {
        printf("GPU device not found: %d\n", error);
        return 0;
    }

    char device_name[256];

    error = clGetDeviceInfo(
        device,
        CL_DEVICE_NAME,
        sizeof(device_name),
        device_name,
        NULL
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to get device name: %d\n", error);
        return 0;
    }

    printf("GPU device: %s\n", device_name);

    return 1;
}