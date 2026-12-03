#ifndef HASH_OPENCL_H
#define HASH_OPENCL_H

#include <stdint.h>

int hash_search_gpu(const unsigned char target_digest[16], int password_length, 
    char* found_password, double* kernel_ms, double* total_ms);

#endif
