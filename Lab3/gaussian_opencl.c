#include "gaussian_opencl.h"

#include <stdio.h>
#include <stdlib.h>
#include <CL/cl.h>

#define GPU_BENCHMARK_RUNS 10

static char* load_kernel_source(const char* filename)
{
    FILE* file = fopen(filename, "rb");

    if (file == NULL)
    {
        printf("Failed to open kernel file: %s\n", filename);
        return NULL;
    }

    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    rewind(file);

    char* source = malloc((size_t)size + 1);

    if (source == NULL)
    {
        fclose(file);
        return NULL;
    }

    size_t bytes_read = fread(source, 1, (size_t)size, file);
    source[bytes_read] = '\0';

    fclose(file);

    return source;
}

int gaussian_blur_gpu(
    const Image* input,
    Image* output,
    double* average_gpu_ms,
    double* average_total_ms)
{
    cl_int error;
    cl_platform_id platform;
    cl_device_id device;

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

    error = clGetDeviceIDs(
        platform,
        CL_DEVICE_TYPE_GPU,
        1,
        &device,
        NULL
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to get GPU device: %d\n", error);
        return 0;
    }

    cl_context context = clCreateContext(
        NULL,
        1,
        &device,
        NULL,
        NULL,
        &error
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to create OpenCL context: %d\n", error);
        return 0;
    }

    const cl_queue_properties queue_properties[] =
    {
        CL_QUEUE_PROPERTIES,
        CL_QUEUE_PROFILING_ENABLE,
        0
    };

    cl_command_queue queue =
        clCreateCommandQueueWithProperties(
            context,
            device,
            queue_properties,
            &error
        );

    if (error != CL_SUCCESS)
    {
        printf("Failed to create command queue: %d\n", error);

        clReleaseContext(context);
        return 0;
    }

    size_t data_size =
        (size_t)input->width *
        input->height *
        3;

    cl_mem input_buffer = clCreateBuffer(
        context,
        CL_MEM_READ_ONLY,
        data_size,
        NULL,
        &error
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to create input buffer: %d\n", error);

        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    cl_mem output_buffer = clCreateBuffer(
        context,
        CL_MEM_WRITE_ONLY,
        data_size,
        NULL,
        &error
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to create output buffer: %d\n", error);

        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    char* kernel_source =
        load_kernel_source("gaussian_kernel.cl");

    if (kernel_source == NULL)
    {
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    cl_program program = clCreateProgramWithSource(
        context,
        1,
        (const char**)&kernel_source,
        NULL,
        &error
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to create OpenCL program: %d\n", error);

        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    error = clBuildProgram(
        program,
        1,
        &device,
        NULL,
        NULL,
        NULL
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to build OpenCL program: %d\n", error);

        size_t log_size = 0;

        clGetProgramBuildInfo(
            program,
            device,
            CL_PROGRAM_BUILD_LOG,
            0,
            NULL,
            &log_size
        );

        char* build_log = malloc(log_size + 1);

        if (build_log != NULL)
        {
            clGetProgramBuildInfo(
                program,
                device,
                CL_PROGRAM_BUILD_LOG,
                log_size,
                build_log,
                NULL
            );

            build_log[log_size] = '\0';

            printf(
                "\nOpenCL build log:\n%s\n",
                build_log
            );

            free(build_log);
        }

        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    cl_kernel kernel = clCreateKernel(
        program,
        "gaussian_blur",
        &error
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to create OpenCL kernel: %d\n", error);

        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    error = clSetKernelArg(
        kernel,
        0,
        sizeof(cl_mem),
        &input_buffer
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to set kernel argument 0: %d\n", error);

        clReleaseKernel(kernel);
        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    error = clSetKernelArg(
        kernel,
        1,
        sizeof(cl_mem),
        &output_buffer
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to set kernel argument 1: %d\n", error);

        clReleaseKernel(kernel);
        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    error = clSetKernelArg(
        kernel,
        2,
        sizeof(int),
        &input->width
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to set kernel argument 2: %d\n", error);

        clReleaseKernel(kernel);
        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    error = clSetKernelArg(
        kernel,
        3,
        sizeof(int),
        &input->height
    );

    if (error != CL_SUCCESS)
    {
        printf("Failed to set kernel argument 3: %d\n", error);

        clReleaseKernel(kernel);
        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    size_t local_work_size[2] =
    {
        16,
        16
    };

    size_t global_work_size[2] =
    {
        ((size_t)input->width +
            local_work_size[0] - 1)
            / local_work_size[0]
            * local_work_size[0],

        ((size_t)input->height +
            local_work_size[1] - 1)
            / local_work_size[1]
            * local_work_size[1]
    };

    output->width = input->width;
    output->height = input->height;

    output->data = malloc(data_size);

    if (output->data == NULL)
    {
        printf("Failed to allocate output image\n");

        clReleaseKernel(kernel);
        clReleaseProgram(program);
        free(kernel_source);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);

        return 0;
    }

    double total_gpu_ms = 0.0;
    double total_operation_ms = 0.0;

    for (int run = 0;
        run < GPU_BENCHMARK_RUNS;
        run++)
    {
        cl_event write_event;
        cl_event kernel_event;
        cl_event read_event;

        error = clEnqueueWriteBuffer(
            queue,
            input_buffer,
            CL_FALSE,
            0,
            data_size,
            input->data,
            0,
            NULL,
            &write_event
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to copy image to GPU: %d\n", error);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        error = clEnqueueNDRangeKernel(
            queue,
            kernel,
            2,
            NULL,
            global_work_size,
            local_work_size,
            0,
            NULL,
            &kernel_event
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to run OpenCL kernel: %d\n", error);

            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        error = clEnqueueReadBuffer(
            queue,
            output_buffer,
            CL_FALSE,
            0,
            data_size,
            output->data,
            0,
            NULL,
            &read_event
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to read GPU result: %d\n", error);

            clReleaseEvent(kernel_event);
            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        error = clWaitForEvents(
            1,
            &read_event
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to wait for GPU result: %d\n", error);

            clReleaseEvent(read_event);
            clReleaseEvent(kernel_event);
            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        cl_ulong write_start;
        cl_ulong kernel_start;
        cl_ulong kernel_end;
        cl_ulong read_end;

        error = clGetEventProfilingInfo(
            write_event,
            CL_PROFILING_COMMAND_START,
            sizeof(cl_ulong),
            &write_start,
            NULL
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to get write start time: %d\n", error);

            clReleaseEvent(read_event);
            clReleaseEvent(kernel_event);
            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        error = clGetEventProfilingInfo(
            kernel_event,
            CL_PROFILING_COMMAND_START,
            sizeof(cl_ulong),
            &kernel_start,
            NULL
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to get kernel start time: %d\n", error);

            clReleaseEvent(read_event);
            clReleaseEvent(kernel_event);
            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        error = clGetEventProfilingInfo(
            kernel_event,
            CL_PROFILING_COMMAND_END,
            sizeof(cl_ulong),
            &kernel_end,
            NULL
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to get kernel end time: %d\n", error);

            clReleaseEvent(read_event);
            clReleaseEvent(kernel_event);
            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        error = clGetEventProfilingInfo(
            read_event,
            CL_PROFILING_COMMAND_END,
            sizeof(cl_ulong),
            &read_end,
            NULL
        );

        if (error != CL_SUCCESS)
        {
            printf("Failed to get read end time: %d\n", error);

            clReleaseEvent(read_event);
            clReleaseEvent(kernel_event);
            clReleaseEvent(write_event);

            free(output->data);
            output->data = NULL;

            clReleaseKernel(kernel);
            clReleaseProgram(program);
            free(kernel_source);
            clReleaseMemObject(output_buffer);
            clReleaseMemObject(input_buffer);
            clReleaseCommandQueue(queue);
            clReleaseContext(context);

            return 0;
        }

        double gpu_ms =
            (double)(kernel_end - kernel_start)
            / 1000000.0;

        double operation_ms =
            (double)(read_end - write_start)
            / 1000000.0;

        total_gpu_ms += gpu_ms;
        total_operation_ms += operation_ms;

        clReleaseEvent(read_event);
        clReleaseEvent(kernel_event);
        clReleaseEvent(write_event);
    }

    double gpu_average =
        total_gpu_ms / GPU_BENCHMARK_RUNS;

    double total_average =
        total_operation_ms / GPU_BENCHMARK_RUNS;

    if (average_gpu_ms != NULL)
    {
        *average_gpu_ms = gpu_average;
    }

    if (average_total_ms != NULL)
    {
        *average_total_ms = total_average;
    }

    clReleaseKernel(kernel);
    clReleaseProgram(program);

    free(kernel_source);

    clReleaseMemObject(output_buffer);
    clReleaseMemObject(input_buffer);

    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 1;
}