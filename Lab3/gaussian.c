#define _CRT_SECURE_NO_WARNINGS

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <Windows.h>
#include <CL/cl.h>
#include "md4.h"
#include "hash_bruteforce.h"
#include "hash_opencl.h"

#define KERNEL_SIZE 15
#define RADIUS 7
#define KERNEL_SUM 268435456LL
#define BENCHMARK_RUNS 10
#define LOCAL_SIZE 16

typedef struct {
    int width;
    int height;
    unsigned char* data;
} Image;

#pragma pack(push, 1)
typedef struct {
    uint16_t type;
    uint32_t size;
    uint16_t reserved1;
    uint16_t reserved2;
    uint32_t offset;
} BmpFileHeader;

typedef struct {
    uint32_t size;
    int32_t width;
    int32_t height;
    uint16_t planes;
    uint16_t bits_per_pixel;
    uint32_t compression;
    uint32_t image_size;
    int32_t x_pixels_per_meter;
    int32_t y_pixels_per_meter;
    uint32_t colors_used;
    uint32_t colors_important;
} BmpInfoHeader;
#pragma pack(pop)

static const int weights[KERNEL_SIZE] = {
    1, 14, 91, 364, 1001, 2002, 3003, 3432,
    3003, 2002, 1001, 364, 91, 14, 1
};

static const char* kernel_file = "gaussian_kernel.cl";

static void image_free(Image* image)
{
    free(image->data);
    image->data = NULL;
    image->width = 0;
    image->height = 0;
}

static int image_load_bmp(const char* filename, Image* image) {
    FILE* file = fopen(filename, "rb");
    if (!file) {
        printf("Cannot open file: %s\n", filename);
        return 0;
    }

    BmpFileHeader fh;
    BmpInfoHeader ih;

    if (fread(&fh, sizeof(fh), 1, file) != 1 ||
        fread(&ih, sizeof(ih), 1, file) != 1 ||
        fh.type != 0x4D42 || ih.bits_per_pixel != 24 ||
        ih.compression != 0 || ih.width <= 0 || ih.height <= 0) {
        printf("Unsupported or invalid BMP file\n");
        fclose(file);
        return 0;
    }

    int row_size = ih.width * 3;
    int padding = (4 - row_size % 4) % 4;
    size_t data_size = (size_t)row_size * ih.height;

    image->data = (unsigned char*)malloc(data_size);
    if (!image->data) {
        fclose(file);
        return 0;
    }

    image->width = ih.width;
    image->height = ih.height;

    if (fseek(file, (long)fh.offset, SEEK_SET) != 0) {
        image_free(image);
        fclose(file);
        return 0;
    }

    for (int y = 0; y < image->height; y++) {
        unsigned char* row =
            image->data + (size_t)(image->height - 1 - y) * row_size;

        if (fread(row, 1, row_size, file) != (size_t)row_size) {
            image_free(image);
            fclose(file);
            return 0;
        }
        fseek(file, padding, SEEK_CUR);
    }

    fclose(file);
    return 1;
}

static int image_save_bmp(const char* filename, const Image* image) {
    FILE* file = fopen(filename, "wb");
    if (!file) {
        printf("Cannot create file: %s\n", filename);
        return 0;
    }

    int row_size = image->width * 3;
    int padding = (4 - row_size % 4) % 4;
    int padded_row_size = row_size + padding;

    BmpFileHeader fh = { 0 };
    BmpInfoHeader ih = { 0 };

    fh.type = 0x4D42;
    fh.offset = sizeof(fh) + sizeof(ih);
    fh.size = fh.offset + (uint32_t)padded_row_size * image->height;

    ih.size = sizeof(ih);
    ih.width = image->width;
    ih.height = image->height;
    ih.planes = 1;
    ih.bits_per_pixel = 24;
    ih.image_size = (uint32_t)padded_row_size * image->height;

    unsigned char zero_padding[3] = { 0, 0, 0 };

    int ok = fwrite(&fh, sizeof(fh), 1, file) == 1 &&
             fwrite(&ih, sizeof(ih), 1, file) == 1;

    for (int y = image->height - 1; ok && y >= 0; y--) {
        const unsigned char* row =
            image->data + (size_t)y * row_size;

        ok = fwrite(row, 1, row_size, file) == (size_t)row_size;
        if (ok && padding)
            ok = fwrite(zero_padding, 1, padding, file) == (size_t)padding;
    }

    fclose(file);
    return ok;
}

static int gaussian_blur_cpu(const Image* input, Image* output) {
    size_t data_size = (size_t)input->width * input->height * 3;

    output->width = input->width;
    output->height = input->height;
    output->data = (unsigned char*)malloc(data_size);

    if (!output->data)
        return 0;

    memcpy(output->data, input->data, data_size);

    for (int y = RADIUS; y < input->height - RADIUS; y++) {
        for (int x = RADIUS; x < input->width - RADIUS; x++) {
            for (int c = 0; c < 3; c++) {
                long long sum = 0;

                for (int ky = 0; ky < KERNEL_SIZE; ky++) {
                    for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                        int px = x + kx - RADIUS;
                        int py = y + ky - RADIUS;
                        size_t index = ((size_t)py * input->width + px) * 3 + c;
                        int weight = weights[ky] * weights[kx];

                        sum += (long long)input->data[index] * weight;
                    }
                }

                size_t out_index = ((size_t)y * output->width + x) * 3 + c;
                output->data[out_index] = (unsigned char)(sum / KERNEL_SUM);
            }
        }
    }

    return 1;
}

static char* read_kernel_file(const char* filename) {
    FILE* file = fopen(filename, "rb");
    if (!file) {
        printf("Cannot open OpenCL kernel: %s\n", filename);
        return NULL;
    }

    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    rewind(file);

    if (size <= 0) {
        fclose(file);
        return NULL;
    }

    char* source = (char*)malloc((size_t)size + 1);
    if (!source) {
        fclose(file);
        return NULL;
    }

    size_t read_size = fread(source, 1, (size_t)size, file);
    source[read_size] = '\0';
    fclose(file);

    if (read_size != (size_t)size) {
        free(source);
        return NULL;
    }
    return source;
}

static int opencl_print_devices(void) {
    cl_platform_id platform;
    cl_device_id device;
    cl_uint count = 0;
    char name[256];

    if (clGetPlatformIDs(1, &platform, &count) != CL_SUCCESS || count == 0) {
        printf("OpenCL platform not found\n");
        return 0;
    }

    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL) != CL_SUCCESS) {
        printf("OpenCL GPU not found\n");
        return 0;
    }

    if (clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL) == CL_SUCCESS)
        printf("GPU device: %s\n", name);

    return 1;
}

static int gaussian_blur_gpu(const Image* input, Image* output, double* average_kernel_ms, double* average_total_ms) {
    cl_int err = CL_SUCCESS;
    cl_platform_id platform = NULL;
    cl_device_id device = NULL;
    cl_context context = NULL;
    cl_command_queue queue = NULL;
    cl_program program = NULL;
    cl_kernel kernel = NULL;
    cl_mem input_buffer = NULL;
    cl_mem output_buffer = NULL;
    char* source = NULL;
    int success = 0;

    size_t data_size = (size_t)input->width * input->height * 3;
    output->width = input->width;
    output->height = input->height;
    output->data = (unsigned char*)malloc(data_size);
    if (!output->data)
        return 0;

    source = read_kernel_file(kernel_file);
    if (!source)
        goto cleanup;

    if (clGetPlatformIDs(1, &platform, NULL) != CL_SUCCESS ||
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL) != CL_SUCCESS)
        goto cleanup;

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (!context || err != CL_SUCCESS)
        goto cleanup;

    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
    };
    queue = clCreateCommandQueueWithProperties(context, device, queue_properties, &err);
    if (!queue || err != CL_SUCCESS)
        goto cleanup;

    input_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY, data_size, NULL, &err);
    if (!input_buffer || err != CL_SUCCESS)
        goto cleanup;

    output_buffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY, data_size, NULL, &err);
    if (!output_buffer || err != CL_SUCCESS)
        goto cleanup;

    program = clCreateProgramWithSource(context, 1, (const char**)&source, NULL, &err);
    if (!program || err != CL_SUCCESS)
        goto cleanup;

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char* log = (char*)malloc(log_size + 1);
        if (log) {
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                  log_size, log, NULL);
            log[log_size] = '\0';
            printf("OpenCL build error:\n%s\n", log);
            free(log);
        }
        goto cleanup;
    }

    kernel = clCreateKernel(program, "gaussian_blur", &err);
    if (!kernel || err != CL_SUCCESS)
        goto cleanup;

    int width = input->width;
    int height = input->height;

    if (clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer) != CL_SUCCESS ||
        clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer) != CL_SUCCESS ||
        clSetKernelArg(kernel, 2, sizeof(width), &width) != CL_SUCCESS ||
        clSetKernelArg(kernel, 3, sizeof(height), &height) != CL_SUCCESS)
        goto cleanup;

    size_t local[2] = { LOCAL_SIZE, LOCAL_SIZE };
    size_t global[2] = {
        ((size_t)width + LOCAL_SIZE - 1) / LOCAL_SIZE * LOCAL_SIZE,
        ((size_t)height + LOCAL_SIZE - 1) / LOCAL_SIZE * LOCAL_SIZE
    };

    double kernel_total = 0.0;
    double operation_total = 0.0;

    for (int run = 0; run < BENCHMARK_RUNS; run++) {
        cl_event write_event = NULL, kernel_event = NULL, read_event = NULL;
        cl_ulong write_start, kernel_start, kernel_end, read_end;

        err = clEnqueueWriteBuffer(queue, input_buffer, CL_FALSE, 0,
                                   data_size, input->data, 0, NULL, &write_event);
        if (err != CL_SUCCESS)
            goto run_failed;

        err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, local,
                                     0, NULL, &kernel_event);
        if (err != CL_SUCCESS)
            goto run_failed;

        err = clEnqueueReadBuffer(queue, output_buffer, CL_FALSE, 0,
                                  data_size, output->data, 0, NULL, &read_event);
        if (err != CL_SUCCESS)
            goto run_failed;

        err = clWaitForEvents(1, &read_event);
        if (err != CL_SUCCESS)
            goto run_failed;

        if (clGetEventProfilingInfo(write_event, CL_PROFILING_COMMAND_START,
                                    sizeof(write_start), &write_start, NULL) != CL_SUCCESS ||
            clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_START,
                                    sizeof(kernel_start), &kernel_start, NULL) != CL_SUCCESS ||
            clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_END,
                                    sizeof(kernel_end), &kernel_end, NULL) != CL_SUCCESS ||
            clGetEventProfilingInfo(read_event, CL_PROFILING_COMMAND_END,
                                    sizeof(read_end), &read_end, NULL) != CL_SUCCESS)
            goto run_failed;

        kernel_total += (double)(kernel_end - kernel_start) / 1000000.0;
        operation_total += (double)(read_end - write_start) / 1000000.0;

        clReleaseEvent(write_event);
        clReleaseEvent(kernel_event);
        clReleaseEvent(read_event);
        continue;

run_failed:
        if (write_event) clReleaseEvent(write_event);
        if (kernel_event) clReleaseEvent(kernel_event);
        if (read_event) clReleaseEvent(read_event);
        goto cleanup;
    }

    if (average_kernel_ms)
        *average_kernel_ms = kernel_total / BENCHMARK_RUNS;
    if (average_total_ms)
        *average_total_ms = operation_total / BENCHMARK_RUNS;

    success = 1;

cleanup:
    free(source);
    if (output_buffer) clReleaseMemObject(output_buffer);
    if (input_buffer) clReleaseMemObject(input_buffer);
    if (kernel) clReleaseKernel(kernel);
    if (program) clReleaseProgram(program);
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);

    if (!success)
        image_free(output);

    return success;
}


static int create_test_image(const Image* source, Image* result, int width, int height) {
    size_t size = (size_t)width * height * 3;
    result->data = (unsigned char*)malloc(size);
    if (!result->data)
        return 0;

    result->width = width;
    result->height = height;

    for (int y = 0; y < height; y++) {
        int source_y = y * source->height / height;
        for (int x = 0; x < width; x++) {
            int source_x = x * source->width / width;
            size_t src = ((size_t)source_y * source->width + source_x) * 3;
            size_t dst = ((size_t)y * width + x) * 3;

            result->data[dst] = source->data[src];
            result->data[dst + 1] = source->data[src + 1];
            result->data[dst + 2] = source->data[src + 2];
        }
    }
    return 1;
}

static size_t compare_images(const Image* a, const Image* b, int* max_difference) {
    size_t count = (size_t)a->width * a->height * 3;
    size_t mismatches = 0;
    *max_difference = 0;

    for (size_t i = 0; i < count; i++) {
        int difference = abs((int)a->data[i] - (int)b->data[i]);
        if (difference) {
            mismatches++;
            if (difference > *max_difference)
                *max_difference = difference;
        }
    }
    return mismatches;
}

int main(void)
{
    Image input = { 0 }, cpu_output = { 0 }, gpu_output = { 0 };

    if (!opencl_print_devices() || !image_load_bmp("input.bmp", &input))
        return 1;

    printf("Image: %d x %d\n", input.width, input.height);

    if (!gaussian_blur_cpu(&input, &cpu_output)) {
        image_free(&input);
        return 1;
    }

    double gpu_kernel_ms = 0.0, gpu_total_ms = 0.0;
    if (!gaussian_blur_gpu(&input, &gpu_output, &gpu_kernel_ms, &gpu_total_ms)) {
        image_free(&cpu_output);
        image_free(&input);
        printf("GPU Gaussian Blur failed\n");
        return 1;
    }

    int max_difference;
    size_t mismatches = compare_images(&cpu_output, &gpu_output, &max_difference);
    printf("CPU/GPU comparison: %zu different bytes, max difference: %d\n",
           mismatches, max_difference);

    image_save_bmp("output_cpu.bmp", &cpu_output);
    image_save_bmp("output_gpu.bmp", &gpu_output);

    image_free(&cpu_output);
    image_free(&gpu_output);

    LARGE_INTEGER frequency, start, end;
    QueryPerformanceFrequency(&frequency);

    const int sizes[][2] = {
        { 256, 256 }, { 512, 512 }, { 1024, 1024 },
        { 1920, 1080 }, { 3000, 2000 }
    };
    const int size_count = (int)(sizeof(sizes) / sizeof(sizes[0]));

    printf("\n%-12s %-12s %-12s %-12s %-10s %-10s\n",
           "Image", "CPU ms", "GPU kernel", "GPU total", "Speedup", "Check");

    for (int i = 0; i < size_count; i++) {
        Image test = { 0 }, cpu = { 0 }, gpu = { 0 };
        int width = sizes[i][0], height = sizes[i][1];

        if (!create_test_image(&input, &test, width, height)) {
            printf("Cannot create test image\n");
            continue;
        }

        double cpu_total = 0.0;
        int ok = 1;

        for (int run = 0; run < BENCHMARK_RUNS; run++) {
            QueryPerformanceCounter(&start);
            ok = gaussian_blur_cpu(&test, &cpu);
            QueryPerformanceCounter(&end);

            if (!ok)
                break;

            cpu_total += (double)(end.QuadPart - start.QuadPart) *
                         1000.0 / frequency.QuadPart;
            image_free(&cpu);
        }

        if (!ok || !gaussian_blur_cpu(&test, &cpu)) {
            printf("CPU blur failed for %dx%d\n", width, height);
            image_free(&test);
            break;
        }

        double gpu_kernel = 0.0, gpu_total = 0.0;
        if (!gaussian_blur_gpu(&test, &gpu, &gpu_kernel, &gpu_total)) {
            printf("GPU blur failed for %dx%d\n", width, height);
            image_free(&cpu);
            image_free(&test);
            break;
        }

        int max_diff;
        size_t differences = compare_images(&cpu, &gpu, &max_diff);
        double cpu_average = cpu_total / BENCHMARK_RUNS;
        double speedup = gpu_kernel > 0.0 ? cpu_average / gpu_kernel : 0.0;

        printf("%4d x %-6d %-12.3f %-12.3f %-12.3f %-10.2f %-10s\n",
               width, height, cpu_average, gpu_kernel, gpu_total, speedup,
               differences == 0 ? "OK" : "MISMATCH");

        image_free(&cpu);
        image_free(&gpu);
        image_free(&test);
    }

    image_free(&input);

    /* MD4 BRUTE FORCE */

    const int hash_lengths[] = { 3, 4, 5, 6 };

    const int hash_length_count = sizeof(hash_lengths) / sizeof(hash_lengths[0]);

    LARGE_INTEGER hash_frequency;
    LARGE_INTEGER hash_start;
    LARGE_INTEGER hash_end;

    QueryPerformanceFrequency(&hash_frequency);

    printf(
        "\nMD4 brute force benchmark:\n\n"
    );

    printf(
        "%-10s %-14s %-10s %-12s %-12s %-10s %-10s\n",
        "Length",
        "Keyspace",
        "CPU ms",
        "GPU kernel",
        "GPU total",
        "Speedup",
        "Result"
    );

    printf(
        "--------------------------------------------------------------------------\n"
    );

    for (int test = 0; test < hash_length_count; test++) {
        int length = hash_lengths[test];

        char secret[16];
        uint64_t last_index = bruteforce_keyspace_size(length) - 1;

        index_to_password(last_index, length, secret);

        unsigned char target_digest[16];

        md4_hash((const unsigned char*)secret, (size_t)length, target_digest);

        char cpu_found[16] = { 0 };

        QueryPerformanceCounter(&hash_start);

        int cpu_ok = hash_search_cpu(target_digest, length, cpu_found);

        QueryPerformanceCounter(&hash_end);

        double cpu_ms =
            (double)(hash_end.QuadPart - hash_start.QuadPart) * 1000.0 / hash_frequency.QuadPart;

        char gpu_found[16] = { 0 };
        double gpu_kernel_ms = 0.0;
        double gpu_total_ms = 0.0;

        int gpu_ok = hash_search_gpu(target_digest, length, gpu_found, &gpu_kernel_ms, &gpu_total_ms);

        int result_ok =
            cpu_ok == 1 &&
            gpu_ok == 1 &&
            strcmp(cpu_found, secret) == 0 &&
            strcmp(gpu_found, secret) == 0;

        double speedup = cpu_ms / gpu_kernel_ms;

        char keyspace_text[16];

        sprintf(keyspace_text, "%llu", (unsigned long long)(last_index + 1));

        printf(
            "%-10d %-14s %-10.3f %-12.3f %-12.3f %-10.2f %-10s\n",
            length,
            keyspace_text,
            cpu_ms,
            gpu_kernel_ms,
            gpu_total_ms,
            speedup,
            result_ok ? "OK" : "MISMATCH"
        );
    }

    return 0;
}
