#include "gaussian.h"
#include <stdlib.h>

#define KERNEL_SIZE 15
#define KERNEL_RADIUS 7
#define KERNEL_SUM 268435456

static const int weights[15] =
{
    1,
    14,
    91,
    364,
    1001,
    2002,
    3003,
    3432,
    3003,
    2002,
    1001,
    364,
    91,
    14,
    1
};

int gaussian_blur_cpu(const Image* input, Image* output)
{
    output->width = input->width;
    output->height = input->height;

    size_t data_size =
        (size_t)input->width *
        input->height *
        3;

    output->data = malloc(data_size);

    if (output->data == NULL)
    {
        return 0;
    }

    for (size_t i = 0; i < data_size; i++)
    {
        output->data[i] = input->data[i];
    }

    for (int y = KERNEL_RADIUS;
        y < input->height - KERNEL_RADIUS;
        y++)
    {
        for (int x = KERNEL_RADIUS;
            x < input->width - KERNEL_RADIUS;
            x++)
        {
            for (int channel = 0;
                channel < 3;
                channel++)
            {
                long long sum = 0;

                for (int ky = 0;
                    ky < KERNEL_SIZE;
                    ky++)
                {
                    for (int kx = 0;
                        kx < KERNEL_SIZE;
                        kx++)
                    {
                        int pixel_x =
                            x + kx - KERNEL_RADIUS;

                        int pixel_y =
                            y + ky - KERNEL_RADIUS;

                        int index =
                            (pixel_y * input->width +
                                pixel_x) * 3 +
                            channel;

                        int weight =
                            weights[ky] *
                            weights[kx];

                        sum +=
                            (long long)input->data[index] *
                            weight;
                    }
                }

                int output_index =
                    (y * output->width + x) * 3 +
                    channel;

                output->data[output_index] =
                    (unsigned char)(
                        sum / KERNEL_SUM
                        );
            }
        }
    }

    return 1;
}