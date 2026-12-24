/* Which of the ready-made libraries this processor can run (_cbuild.prebuilt):
 * 1 any of its kind, 3 also AVX2 and what comes with it (x86-64-v3), 4 also
 * AVX-512 (x86-64-v4). The system has to save the wide registers too, which
 * xgetbv tells. */
#if defined(__x86_64__)
#include <cpuid.h>
static unsigned long long saved(void) {
    unsigned a, d;
    __asm__ volatile (".byte 0x0f, 0x01, 0xd0" : "=a"(a), "=d"(d) : "c"(0));
    return (unsigned long long)d << 32 | a;
}
int vertsix_cpu_level(void) {
    unsigned a, b, c, d, b7, c7, d7, a8, b8, c8, d8;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 1;
    const unsigned need1 = bit_SSE3 | bit_SSSE3 | bit_FMA | bit_SSE4_1 | bit_SSE4_2
                         | bit_MOVBE | bit_POPCNT | bit_OSXSAVE | bit_AVX | bit_F16C;
    if ((c & need1) != need1) return 1;
    const unsigned long long x = saved();
    if ((x & 6) != 6) return 1;
    if (!__get_cpuid_count(7, 0, &a, &b7, &c7, &d7)) return 1;
    const unsigned need7 = bit_BMI | bit_AVX2 | bit_BMI2;
    if ((b7 & need7) != need7) return 1;
    if (!__get_cpuid(0x80000001u, &a8, &b8, &c8, &d8) || !(c8 & (1u << 5))) return 1;
    const unsigned need512 = 1u << 16 | 1u << 17 | 1u << 28 | 1u << 30 | 1u << 31;
    if ((b7 & need512) != need512 || (x & 0xe6) != 0xe6) return 3;
    return 4;
}
#else
int vertsix_cpu_level(void) { return 1; }
#endif
