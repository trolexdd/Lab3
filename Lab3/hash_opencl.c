#include "hash_opencl.h"
#include "hash_bruteforce.h"

#include <stdio.h>
#include <stdlib.h>
#include <CL/cl.h>

static char* load_kernel_source(const char* filename) {
    FILE* file = fopen(filename, "rb");

    if (file == NULL) {
        printf("Failed to open kernel file: %s\n", filename);
        return NULL;
    }

    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    rewind(file);

    char* source = malloc((size_t)size + 1);

    if (source == NULL) {
        fclose(file);
        return NULL;
    }

    size_t bytes_read = fread(source, 1, (size_t)size, file);
    source[bytes_read] = '\0';

    fclose(file);

    return source;
}

int hash_search_gpu(const unsigned char target_digest[16],int password_length,
    char* found_password, double* kernel_ms, double* total_ms) {
    int return_code = -1;

    cl_platform_id platform = NULL;
    cl_device_id device = NULL;
    cl_context context = NULL;
    cl_command_queue queue = NULL;
    cl_mem target_buffer = NULL;
    cl_mem found_flag_buffer = NULL;
    cl_mem found_index_buffer = NULL;
    cl_program program = NULL;
    cl_kernel kernel = NULL;
    char* kernel_source = NULL;

    cl_int error;

    error = clGetPlatformIDs(1, &platform, NULL);

    if (error != CL_SUCCESS) {
        printf("Failed to get OpenCL platform: %d\n", error);
        goto cleanup;
    }

    error = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);

    if (error != CL_SUCCESS) {
        printf("Failed to get GPU device: %d\n", error);
        goto cleanup;
    }

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create OpenCL context: %d\n", error);
        goto cleanup;
    }

    const cl_queue_properties queue_properties[] =
    {
        CL_QUEUE_PROPERTIES,
        CL_QUEUE_PROFILING_ENABLE,
        0
    };

    queue = clCreateCommandQueueWithProperties(context, device, queue_properties, &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create command queue: %d\n", error);
        goto cleanup;
    }

    int initial_flag = 0;
    cl_ulong initial_index = 0;

    target_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 16, 
        (void*)target_digest, &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create target buffer: %d\n", error);
        goto cleanup;
    }

    found_flag_buffer = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int), 
        &initial_flag, &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create found-flag buffer: %d\n", error);
        goto cleanup;
    }

    found_index_buffer = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, 
        sizeof(cl_ulong), &initial_index, &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create found-index buffer: %d\n", error);
        goto cleanup;
    }

    kernel_source = load_kernel_source("hash_kernel.cl");

    if (kernel_source == NULL) {
        goto cleanup;
    }

    program = clCreateProgramWithSource(context, 1, (const char**)&kernel_source, NULL, &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create OpenCL program: %d\n", error);
        goto cleanup;
    }

    error = clBuildProgram(program, 1, &device, NULL, NULL, NULL);

    if (error != CL_SUCCESS) {
        printf("Failed to build OpenCL program: %d\n", error);

        size_t log_size = 0;

        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);

        char* build_log = malloc(log_size + 1);

        if (build_log != NULL) {
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                log_size, build_log, NULL);

            build_log[log_size] = '\0';
            printf("\nOpenCL build log:\n%s\n", build_log);
            free(build_log);
        }

        goto cleanup;
    }

    kernel = clCreateKernel(program, "md4_bruteforce", &error);

    if (error != CL_SUCCESS) {
        printf("Failed to create OpenCL kernel: %d\n", error);
        goto cleanup;
    }

    error = clSetKernelArg(kernel, 0, sizeof(cl_mem), &found_flag_buffer);

    if (error == CL_SUCCESS)
        error = clSetKernelArg(kernel, 1, sizeof(cl_mem), &found_index_buffer);

    if (error == CL_SUCCESS)
        error = clSetKernelArg(kernel, 2, sizeof(cl_mem), &target_buffer);

    if (error == CL_SUCCESS)
        error = clSetKernelArg(kernel, 3, sizeof(int), &password_length);

    if (error != CL_SUCCESS) {
        printf("Failed to set kernel arguments: %d\n", error);
        goto cleanup;
    }

    size_t global_work_size = (size_t)bruteforce_keyspace_size(password_length);

    cl_event kernel_event;
    cl_event read_flag_event;
    cl_event read_index_event;

    error = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_work_size, NULL,
        0, NULL, &kernel_event);

    if (error != CL_SUCCESS) {
        printf("Failed to run OpenCL kernel: %d\n", error);
        goto cleanup;
    }

    int found_flag = 0;
    cl_ulong found_index = 0;

    error = clEnqueueReadBuffer(queue, found_flag_buffer, CL_FALSE, 0, sizeof(int),
        &found_flag, 1, &kernel_event, &read_flag_event);

    if (error == CL_SUCCESS)
        error = clEnqueueReadBuffer(
            queue, found_index_buffer, CL_FALSE, 0, sizeof(cl_ulong),
            &found_index, 1, &kernel_event, &read_index_event);

    if (error != CL_SUCCESS) {
        printf("Failed to read GPU result: %d\n", error);
        goto cleanup;
    }

    clWaitForEvents(1, &read_index_event);

    cl_ulong kernel_start, kernel_end;
    cl_ulong read_end;

    clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_START, 
        sizeof(cl_ulong), &kernel_start, NULL);

    clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_END,
        sizeof(cl_ulong), &kernel_end, NULL);

    clGetEventProfilingInfo(read_index_event, CL_PROFILING_COMMAND_END,
        sizeof(cl_ulong), &read_end, NULL);

    if (kernel_ms != NULL) {
        *kernel_ms = (double)(kernel_end - kernel_start) / 1000000.0;
    }

    if (total_ms != NULL) {
        *total_ms = (double)(read_end - kernel_start) / 1000000.0;
    }

    clReleaseEvent(kernel_event);
    clReleaseEvent(read_flag_event);
    clReleaseEvent(read_index_event);

    if (found_flag) {
        index_to_password((uint64_t)found_index, password_length, found_password);

        return_code = 1;
    }
    else {
        return_code = 0;
    }

cleanup:

    if (kernel != NULL) clReleaseKernel(kernel);
    if (program != NULL) clReleaseProgram(program);
    if (kernel_source != NULL) free(kernel_source);
    if (found_index_buffer != NULL) clReleaseMemObject(found_index_buffer);
    if (found_flag_buffer != NULL) clReleaseMemObject(found_flag_buffer);
    if (target_buffer != NULL) clReleaseMemObject(target_buffer);
    if (queue != NULL) clReleaseCommandQueue(queue);
    if (context != NULL) clReleaseContext(context);

    return return_code;
}
