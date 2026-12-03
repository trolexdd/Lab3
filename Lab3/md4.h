#ifndef MD4_H
#define MD4_H

#include <stddef.h>

void md4_hash(const unsigned char* data, size_t length, unsigned char digest[16]);

#endif
