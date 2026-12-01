#ifndef GAUSSIAN_OPENCL_H
#define GAUSSIAN_OPENCL_H

#include "image.h"

int gaussian_blur_gpu(const Image* input, Image* output, double* average_gpu_ms, double* average_total_ms);

#endif