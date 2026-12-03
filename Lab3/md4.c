#include "md4.h"

#include <string.h>

#define MD4_ROTL(x, c) \
    (((x) << (c)) | ((x) >> (32 - (c))))

static unsigned int md4_f(unsigned int x, unsigned int y, unsigned int z) {
    return (x & y) | (~x & z);
}

static unsigned int md4_g(unsigned int x, unsigned int y, unsigned int z) {
    return (x & y) | (x & z) | (y & z);
}

static unsigned int md4_h(unsigned int x, unsigned int y, unsigned int z) {
    return x ^ y ^ z;
}

void md4_hash(const unsigned char* data, size_t length, unsigned char digest[16]) {
    unsigned char block[64];

    memset(block, 0, sizeof(block));
    memcpy(block, data, length);

    block[length] = 0x80;

    unsigned long long bit_length = (unsigned long long)length * 8;

    for (int i = 0; i < 8; i++) {
        block[56 + i] = (unsigned char)(bit_length >> (8 * i));
    }

    unsigned int x[16];

    for (int i = 0; i < 16; i++) {
        x[i] =
            (unsigned int)block[i * 4] |
            ((unsigned int)block[i * 4 + 1] << 8) |
            ((unsigned int)block[i * 4 + 2] << 16) |
            ((unsigned int)block[i * 4 + 3] << 24);
    }

    unsigned int a = 0x67452301;
    unsigned int b = 0xefcdab89;
    unsigned int c = 0x98badcfe;
    unsigned int d = 0x10325476;

    unsigned int aa = a;
    unsigned int bb = b;
    unsigned int cc = c;
    unsigned int dd = d;

    static const int round1_shift[4] = {3, 7, 11, 19};

    for (int i = 0; i < 16; i++) {
        unsigned int f = md4_f(b, c, d);
        unsigned int temp = d;

        d = c;
        c = b;

        b = MD4_ROTL(a + f + x[i], round1_shift[i % 4]);

        a = temp;
    }

    static const int round2_order[16] =
    {
        0, 4, 8, 12,
        1, 5, 9, 13,
        2, 6, 10, 14,
        3, 7, 11, 15
    };

    static const int round2_shift[4] = {3, 5, 9, 13};

    for (int i = 0; i < 16; i++) {
        unsigned int f = md4_g(b, c, d) + 0x5A827999u;

        unsigned int temp = d;

        d = c;
        c = b;

        b = MD4_ROTL(a + f + x[round2_order[i]], round2_shift[i % 4]);

        a = temp;
    }

    static const int round3_order[16] =
    {
        0, 8, 4, 12,
        2, 10, 6, 14,
        1, 9, 5, 13,
        3, 11, 7, 15
    };

    static const int round3_shift[4] = {3, 9, 11, 15};

    for (int i = 0; i < 16; i++) {
        unsigned int f = md4_h(b, c, d) + 0x6ED9EBA1u;

        unsigned int temp = d;

        d = c;
        c = b;

        b = MD4_ROTL(a + f + x[round3_order[i]], round3_shift[i % 4]);

        a = temp;
    }

    a += aa;
    b += bb;
    c += cc;
    d += dd;

    unsigned int words[4] = {a, b, c, d};

    for (int i = 0; i < 4; i++) {
        digest[i * 4] = (unsigned char)(words[i]);

        digest[i * 4 + 1] = (unsigned char)(words[i] >> 8);

        digest[i * 4 + 2] = (unsigned char)(words[i] >> 16);

        digest[i * 4 + 3] = (unsigned char)(words[i] >> 24);
    }
}