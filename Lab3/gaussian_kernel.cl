__kernel void gaussian_blur(
    __global const uchar* input,
    __global uchar* output,
    int width,
    int height
)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x >= width || y >= height)
    {
        return;
    }

    if (x < 7 || x >= width - 7 ||
        y < 7 || y >= height - 7)
    {
        int index =
            (y * width + x) * 3;

        output[index] =
            input[index];

        output[index + 1] =
            input[index + 1];

        output[index + 2] =
            input[index + 2];

        return;
    }

    const int weights[15] =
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

    for (int channel = 0;
        channel < 3;
        channel++)
    {
        long sum = 0;

        for (int ky = 0;-
            ky < 15;
            ky++)
        {
            for (int kx = 0;
                kx < 15;
                kx++)
            {
                int pixel_x =
                    x + kx - 7;

                int pixel_y =
                    y + ky - 7;

                int index =
                    (pixel_y * width +
                        pixel_x) * 3 +
                    channel;

                int weight =
                    weights[ky] *
                    weights[kx];

                sum +=
                    (long)input[index] *
                    weight;
            }
        }

        int output_index =
            (y * width + x) * 3 +
            channel;

        output[output_index] =
            (uchar)(
                sum / 268435456L
            );
    }
}