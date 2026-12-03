#ifndef HASH_BRUTEFORCE_H
#define HASH_BRUTEFORCE_H

#include <stdint.h>

#define BRUTEFORCE_CHARSET "abcdefghijklmnopqrstuvwxyz"
#define BRUTEFORCE_CHARSET_SIZE 26

void index_to_password(uint64_t index, int length, char* out);

uint64_t bruteforce_keyspace_size(int length);

int hash_search_cpu(const unsigned char target_digest[16],int password_length, char* found_password);

#endif
