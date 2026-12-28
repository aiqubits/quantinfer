// Linux x86-64 optional acceleration. The baseline entry point never executes
// tile instructions. Request XTILEDATA permission before entering the kernel.
#define _GNU_SOURCE
#include <cpuid.h>
#include <immintrin.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>

int qi_amx_int8_available(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    const unsigned features = (1u << 24) | (1u << 25); // AMX-TILE and AMX-INT8
    if ((d & features) != features) return 0;
    // ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA. Linux denies unsupported
    // XSAVE states and refuses to grow an insufficient signal stack.
    return syscall(SYS_arch_prctl, 0x1023, 18ul) == 0;
}

struct tile_config {
    uint8_t palette, start, reserved[14];
    uint16_t bytes[16];
    uint8_t rows[16];
};
_Static_assert(sizeof(struct tile_config) == 64, "tile palette layout");

// D[16,16] = signed A[16,32] times unsigned B[32,16] in 4-byte dot order.
__attribute__((target("amx-tile,amx-int8")))
void qi_amx_dots(const int8_t *a, const uint8_t *b, int32_t *out, size_t count) {
    static const struct tile_config config __attribute__((aligned(64))) = {
        .palette = 1, .bytes = {64,32,64}, .rows = {16,16,8},
    };
    _tile_loadconfig(&config);
    // Each K block has its own scales. Keep separate integer outputs
    // under one palette and let the caller scale them in input order.
    for (size_t i = 0; i < count; ++i) {
        _tile_zero(0);
        _tile_loadd(1, a + i * 512, 32);
        _tile_loadd(2, b + i * 512, 64);
        _tile_dpbsud(0, 1, 2);
        _tile_stored(0, out + i * 256, 64);
    }
    _tile_release();
}
