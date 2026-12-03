#define CHARSET_SIZE 26

constant uchar charset[CHARSET_SIZE] =
{
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z'
};

constant int round1_shift[4] = {3, 7, 11, 19};

constant int round2_order[16] =
{
    0, 4, 8, 12,
    1, 5, 9, 13,
    2, 6, 10, 14,
    3, 7, 11, 15
};

constant int round2_shift[4] = {3, 5, 9, 13};

constant int round3_order[16] =
{
    0, 8, 4, 12,
    2, 10, 6, 14,
    1, 9, 5, 13,
    3, 11, 7, 15
};

constant int round3_shift[4] = {3, 9, 11, 15};

#define ROTL(x, c) \
    (((x) << (c)) | ((x) >> (32 - (c))))

inline uint md4_f(uint x, uint y, uint z) {
    return (x & y) | (~x & z);
}

inline uint md4_g(uint x, uint y, uint z) {
    return (x & y) | (x & z) | (y & z);
}

inline uint md4_h(uint x, uint y, uint z) {
    return x ^ y ^ z;
}

inline void md4_hash_device(const uchar* data, int length, uchar digest[16]) {
    uchar block[64];

    for (int i = 0; i < 64; i++) {
        block[i] = 0;
    }

    for (int i = 0; i < length; i++) {
        block[i] = data[i];
    }

    block[length] = 0x80;

    ulong bit_length = (ulong)length * 8;

    for (int i = 0; i < 8; i++) {
        block[56 + i] = (uchar)(bit_length >> (8 * i));
    }

    uint x[16];

    for (int i = 0; i < 16; i++) {
        x[i] =
            (uint)block[i * 4] |
            ((uint)block[i * 4 + 1] << 8) |
            ((uint)block[i * 4 + 2] << 16) |
            ((uint)block[i * 4 + 3] << 24);
    }

    uint a = 0x67452301;
    uint b = 0xefcdab89;
    uint c = 0x98badcfe;
    uint d = 0x10325476;

    uint aa = a;
    uint bb = b;
    uint cc = c;
    uint dd = d;

    for (int i = 0; i < 16; i++) {
        uint f = md4_f(b, c, d);
        uint temp = d;

        d = c;
        c = b;

        b = ROTL(a + f + x[i], round1_shift[i % 4]);
        a = temp;
    }

    for (int i = 0; i < 16; i++) {
        uint f = md4_g(b, c, d) + 0x5A827999u;
        uint temp = d;

        d = c;
        c = b;

        b = ROTL(a + f + x[round2_order[i]], round2_shift[i % 4]);

        a = temp;
    }

    for (int i = 0; i < 16; i++) {
        uint f = md4_h(b, c, d) + 0x6ED9EBA1u;
        uint temp = d;

        d = c;
        c = b;

        b = ROTL(a + f + x[round3_order[i]], round3_shift[i % 4]);

        a = temp;
    }

    a += aa;
    b += bb;
    c += cc;
    d += dd;

    uint words[4] = {a, b, c, d};

    for (int i = 0; i < 4; i++) {
        digest[i * 4] = (uchar)(words[i]);
        digest[i * 4 + 1] = (uchar)(words[i] >> 8);
        digest[i * 4 + 2] = (uchar)(words[i] >> 16);
        digest[i * 4 + 3] = (uchar)(words[i] >> 24);
    }
}

__kernel void md4_bruteforce(
    __global volatile int* found_flag,
    __global ulong* found_index,
    __global const uchar* target_digest,
    int password_length) {

    ulong index = get_global_id(0);

    uchar password[16];
    ulong temp = index;

    for (int i = password_length - 1; i >= 0; i--) {
        password[i] = charset[temp % CHARSET_SIZE];
        temp /= CHARSET_SIZE;
    }

    uchar digest[16];

    md4_hash_device(password, password_length, digest);

    bool match = true;

    for (int i = 0; i < 16; i++) {
        if (digest[i] != target_digest[i]) {
            match = false;
            break;
        }
    }

    if (match) {
        int old = atomic_cmpxchg(found_flag, 0, 1);

        if (old == 0) {
            *found_index = index;
        }
    }
}
