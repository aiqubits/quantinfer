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

static const struct tile_config config __attribute__((aligned(64))) = {
    .palette = 1, .bytes = {64,32,64}, .rows = {16,16,8},
};

// D[16,16] = signed A[16,32] times unsigned B[32,16] in 4-byte dot order.
__attribute__((target("amx-tile,amx-int8")))
void qi_amx_dots(const int8_t *a, const uint8_t *b, int32_t *out, size_t count) {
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

// Match the two #[repr(C)] panel types. Activations are staged once for
// every output channel. A 32-block window (1024 inputs) fits in L1 along
// with the current Q4 column, expanded nibbles and integer tile.
struct activation_q8 {
    int8_t bytes[32];
    int32_t correction;
    float scale;
};
struct q4_panel {
    uint8_t groups[4][64];
    float scales[16];
};
_Static_assert(sizeof(struct activation_q8) == 40, "ActivationQ8 layout");
_Static_assert(sizeof(struct q4_panel) == 320, "Q4Panel layout");

// The integer tile has a distinct scale per K block. Keep the two
// multiplies and unfused add in the same order as the VNNI implementation.
__attribute__((always_inline, target("avx512f")))
static inline void accumulate_block(__m512 sum[16], const int32_t dots[16][16],
                                    const float scale[16], const struct q4_panel *w) {
    const __m512 ws = _mm512_loadu_ps(w->scales);
    #pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) {
        const __m512i value = _mm512_load_si512(dots[r]);
        const __m512 s = _mm512_mul_ps(ws, _mm512_set1_ps(scale[r]));
        sum[r] = _mm512_add_ps(sum[r], _mm512_mul_ps(_mm512_cvtepi32_ps(value), s));
    }
}

__attribute__((target("amx-tile,amx-int8,avx512f,avx512bw")))
void qi_amx_output(const struct activation_q8 *restrict a,
                   const struct q4_panel *restrict b, float *restrict out,
                   size_t blocks, size_t columns) {
    enum { window = 32 };
    _Alignas(64) int8_t left[window][16][32];
    _Alignas(64) float scale[window][16];
    _Alignas(64) int8_t right[8][64];
    _Alignas(64) int32_t dots[16][16];
    const __m512i mask = _mm512_set1_epi32(0x0f0f0f0f);
    const __m512i zero_point = _mm512_set1_epi8(8);
    _tile_loadconfig(&config);
    for (size_t start = 0; start < blocks; start += window) {
        const size_t len = blocks - start < window ? blocks - start : window;
        for (int r = 0; r < 16; ++r) {
            for (size_t k = 0; k < len; ++k) {
                const struct activation_q8 *x = &a[r * blocks + start + k];
                __builtin_memcpy(left[k][r], x->bytes, 32);
                scale[k][r] = x->scale;
            }
        }
        for (size_t col = 0; col < columns; col += 16) {
            __m512 sum[16];
            #pragma GCC unroll 16
            for (int r = 0; r < 16; ++r)
                sum[r] = start ? _mm512_loadu_ps(out + r * columns + col) : _mm512_setzero_ps();
            const struct q4_panel *panels = &b[(col / 16) * blocks + start];
            for (size_t k = 0; k < len; ++k) {
                const struct q4_panel *w = &panels[k];
                _tile_zero(0);
                // GCC's tile load intrinsic only names the pointer in its
                // inline assembly. Keep staging writes visible to both loads.
                __asm__ volatile ("" :: "m"(left[k]));
                _tile_loadd(1, left[k], 32);
                #pragma GCC unroll 4
                for (int g = 0; g < 4; ++g) {
                    const __m512i src = _mm512_loadu_si512(w->groups[g]);
                    // Recenter once per packed vector instead of subtracting
                    // a row correction from every dot product after the tile.
                    const __m512i lo = _mm512_and_si512(src, mask);
                    const __m512i hi = _mm512_and_si512(_mm512_srli_epi32(src, 4), mask);
                    _mm512_store_si512(right[g], _mm512_sub_epi8(lo, zero_point));
                    _mm512_store_si512(right[4 + g], _mm512_sub_epi8(hi, zero_point));
                }
                __asm__ volatile ("" :: "m"(right));
                _tile_loadd(2, right, 64);
                _tile_dpbssd(0, 1, 2);
                // Keep the current product in tmm0 while AVX-512 consumes
                // the previous tile. This decouples each tile store from its
                // first vector load without allocating another output buffer.
                if (k != 0)
                    accumulate_block(sum, dots, scale[k - 1], &panels[k - 1]);
                _tile_stored(0, dots, 64);
            }
            // Each window is nonempty, including a single-block tail.
            accumulate_block(sum, dots, scale[len - 1], &panels[len - 1]);
            #pragma GCC unroll 16
            for (int r = 0; r < 16; ++r)
                _mm512_storeu_ps(out + r * columns + col, sum[r]);
        }
    }
    _tile_release();
}
