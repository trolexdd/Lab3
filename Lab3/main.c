#include <stdio.h>
#include <stdlib.h>
#include <Windows.h>

#include "image.h"
#include "gaussian.h"
#include "gaussian_opencl.h"
#include "opencl_utils.h"

#define BENCHMARK_RUNS 10

int create_test_image(
    const Image* source,
    Image* result,
    int width,
    int height)
{
    result->width = width;
    result->height = height;

    size_t data_size =
        (size_t)width * height * 3;

    result->data = malloc(data_size);

    if (result->data == NULL)
    {
        return 0;
    }

    for (int y = 0; y < height; y++)
    {
        int source_y =
            y * source->height / height;

        for (int x = 0; x < width; x++)
        {
            int source_x =
                x * source->width / width;

            int source_index =
                (source_y * source->width + source_x) * 3;

            int result_index =
                (y * width + x) * 3;

            result->data[result_index] =
                source->data[source_index];

            result->data[result_index + 1] =
                source->data[source_index + 1];

            result->data[result_index + 2] =
                source->data[source_index + 2];
        }
    }

    return 1;
}

int main(void)
{
    Image input = { 0 };
    Image output = { 0 };
    Image gpu_output = { 0 };

    if (!opencl_print_devices())
    {
        return 1;
    }

    if (!image_load_bmp("input.bmp", &input))
    {
        return 1;
    }

    printf("\nImage loaded successfully\n");
    printf("Width:  %d\n", input.width);
    printf("Height: %d\n", input.height);

    if (!gaussian_blur_cpu(&input, &output))
    {
        printf("CPU Gaussian Blur failed\n");

        image_free(&input);
        return 1;
    }

    double gpu_check_ms = 0.0;
    double gpu_check_total_ms = 0.0;

    if (!gaussian_blur_gpu(
        &input,
        &gpu_output,
        &gpu_check_ms,
        &gpu_check_total_ms))
    {
        printf("GPU Gaussian Blur failed\n");

        image_free(&output);
        image_free(&input);

        return 1;
    }

    size_t data_size =
        (size_t)input.width *
        input.height *
        3;

    size_t mismatch_count = 0;
    int max_difference = 0;

    for (size_t i = 0; i < data_size; i++)
    {
        int difference =
            (int)output.data[i] -
            (int)gpu_output.data[i];

        if (difference < 0)
        {
            difference = -difference;
        }

        if (difference != 0)
        {
            mismatch_count++;

            if (difference > max_difference)
            {
                max_difference = difference;
            }
        }
    }

    printf("\nCPU/GPU comparison:\n");
    printf("Different bytes: %zu\n", mismatch_count);
    printf("Maximum difference: %d\n", max_difference);

    if (!image_save_bmp(
        "output_cpu.bmp",
        &output))
    {
        printf("Failed to save output_cpu.bmp\n");
    }
    else
    {
        printf("output_cpu.bmp saved successfully\n");
    }

    if (!image_save_bmp(
        "output_gpu.bmp",
        &gpu_output))
    {
        printf("Failed to save output_gpu.bmp\n");
    }
    else
    {
        printf("output_gpu.bmp saved successfully\n");
    }

    image_free(&output);
    image_free(&gpu_output);

    LARGE_INTEGER frequency;
    LARGE_INTEGER start;
    LARGE_INTEGER end;

    QueryPerformanceFrequency(&frequency);

    const int test_sizes[][2] =
    {
        { 256, 256 },
        { 512, 512 },
        { 1024, 1024 },
        { 1920, 1080 },
        { 3000, 2000 }
    };

    const int test_count =
        sizeof(test_sizes) /
        sizeof(test_sizes[0]);

    printf(
        "\nBenchmark for different image sizes:\n\n"
    );

    printf(
        "%-12s %-10s %-12s %-12s %-10s %-10s\n",
        "Size",
        "CPU ms",
        "GPU kernel",
        "GPU total",
        "Speedup",
        "Result"
    );

    printf(
        "--------------------------------------------------------------------\n"
    );

    for (int test = 0;
        test < test_count;
        test++)
    {
        int width =
            test_sizes[test][0];

        int height =
            test_sizes[test][1];

        Image test_image = { 0 };
        Image test_cpu_output = { 0 };
        Image test_gpu_output = { 0 };

        if (!create_test_image(
            &input,
            &test_image,
            width,
            height))
        {
            printf("Failed to create test image\n");
            continue;
        }

        double cpu_total_ms = 0.0;

        for (int run = 0;
            run < BENCHMARK_RUNS;
            run++)
        {
            QueryPerformanceCounter(&start);

            int result =
                gaussian_blur_cpu(
                    &test_image,
                    &test_cpu_output
                );

            QueryPerformanceCounter(&end);

            if (!result)
            {
                printf("CPU blur failed\n");

                image_free(&test_image);
                image_free(&input);

                return 1;
            }

            double elapsed_ms =
                (double)(
                    end.QuadPart -
                    start.QuadPart
                    )
                * 1000.0
                / frequency.QuadPart;

            cpu_total_ms += elapsed_ms;

            image_free(&test_cpu_output);
        }

        double cpu_average_ms =
            cpu_total_ms /
            BENCHMARK_RUNS;

        double gpu_average_ms = 0.0;
        double gpu_total_ms = 0.0;

        if (!gaussian_blur_gpu(
            &test_image,
            &test_gpu_output,
            &gpu_average_ms,
            &gpu_total_ms))
        {
            printf("GPU blur failed\n");

            image_free(&test_image);
            image_free(&input);

            return 1;
        }

        if (!gaussian_blur_cpu(
            &test_image,
            &test_cpu_output))
        {
            printf("CPU blur failed\n");

            image_free(&test_gpu_output);
            image_free(&test_image);
            image_free(&input);

            return 1;
        }

        size_t test_data_size =
            (size_t)width *
            height *
            3;

        size_t test_mismatch_count = 0;

        for (size_t i = 0;
            i < test_data_size;
            i++)
        {
            if (test_cpu_output.data[i] !=
                test_gpu_output.data[i])
            {
                test_mismatch_count++;
            }
        }

        double speedup =
            cpu_average_ms /
            gpu_average_ms;

        printf(
            "%4d x %-5d %-10.3f %-12.3f %-12.3f %-10.2f %-10s\n",
            width,
            height,
            cpu_average_ms,
            gpu_average_ms,
            gpu_total_ms,
            speedup,
            test_mismatch_count == 0
            ? "OK"
            : "MISMATCH"
        );

        image_free(&test_cpu_output);
        image_free(&test_gpu_output);
        image_free(&test_image);
    }

    image_free(&input);

    return 0;
}