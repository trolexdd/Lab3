#include "hash_bruteforce.h"
#include "md4.h"

#include <string.h>

void index_to_password(uint64_t index, int length, char* out) {
    for (int i = length - 1; i >= 0; i--) {
        out[i] = BRUTEFORCE_CHARSET[index % BRUTEFORCE_CHARSET_SIZE];

        index /= BRUTEFORCE_CHARSET_SIZE;
    }

    out[length] = '\0';
}

uint64_t bruteforce_keyspace_size(int length) {
    uint64_t total = 1;

    for (int i = 0; i < length; i++)
        total *= BRUTEFORCE_CHARSET_SIZE;

    return total;
}

int hash_search_cpu(const unsigned char target_digest[16], int password_length, char* found_password) {
    uint64_t total = bruteforce_keyspace_size(password_length);

    char candidate[32];
    unsigned char digest[16];

    for (uint64_t index = 0; index < total; index++) {
        index_to_password(index, password_length, candidate);

        md4_hash((const unsigned char*)candidate, (size_t)password_length, digest);

        if (memcmp(digest, target_digest, 16) == 0) {
            memcpy(found_password, candidate, password_length + 1);

            return 1;
        }
    }

    return 0;
}
