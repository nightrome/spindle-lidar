// Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.
//
// The core of spindle-fast: x, y, z, intensity and laser of a sweep of one lidar, in one pass over the points in the
// order of the file. See fast.py and docs/FORMAT.md.
// - The sensor model comes from the configuration (the elevation, the azimuth offset and the height of every laser)
//   plus two numbers per sweep (the azimuth of firing 0 and the step between firings). No fit per sweep.
// - Every point gets its firing and is written in the frame of the direction of its laser at that firing: the range
//   along it and two offsets across it, each quantized with a fixed step. The three axes are orthonormal, so the error
//   of a point is at most sqrt((dr/2)^2 + 2 (s/2)^2) < tol, with a margin for the rounding of the decoded point to
//   float32. Points farther than FAR_SUM are checked with the arithmetic of the decoder.
// - The firing comes from the azimuth of the point (files stored laser by laser, mode 0) or from the order of the
//   lasers (files stored firing by firing, mode 1: a new firing starts where a laser repeats).
// - The integers are predicted from the previous point of the same laser, mapped to symbols plus raw bits, and coded
//   with a static rANS coder (two interleaved states, reciprocals instead of divisions) whose tables are counted on the
//   sweep and stored in the payload.
// - The points stay in the order of the file and keep their laser index. Placeholders (nuScenes: missing returns at
//   the origin of the laser) are a flag.
// - The sweep is cut into chunks of consecutive points (their number is chosen by the caller from the number of
//   points), which the threads code and decode side by side.
// - The decoder checks every count and index it reads, so a damaged payload gives an error, not a crash.

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef near
#undef far
#endif

// What differs between the compilers.
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifdef _MSC_VER
#define SF_API __declspec(dllexport)
#define SF_RESTRICT __restrict
#define UNLIKELY(x) (x)
#define RINT(x) rint(x)
#define RINTF(x) rintf(x)
#define SF_SIMD         // The OpenMP 2.0 of MSVC has no simd, and wants the loop variable of a parallel for declared before.
static inline int clz64(uint64_t u) { unsigned long i; _BitScanReverse64(&i, u); return 63 - (int)i; }
#else
#define SF_API __attribute__((visibility("default")))
#define SF_RESTRICT __restrict__
#define UNLIKELY(x) __builtin_expect((x), 0)
#define RINT(x) __builtin_rint(x)
#define RINTF(x) __builtin_rintf(x)
#define SF_SIMD _Pragma("omp simd")
static inline int clz64(uint64_t u) { return __builtin_clzll(u); }
#endif

#define ALPHABET 96
#define SCALE_BITS 12
#define M (1u << SCALE_BITS)
#define RANS_L (1ull << 31)
#define MAX_LASERS 256
#define MAX_CHUNKS 64
#define MIN_STEP 2e-4          // The smallest step between firings (radians): at most 31416 firings per turn.
#define ANGLE_RES 1e-5          // The unit of the elevation corrections (radians), as the laser tables of Spindle.

// The contexts of the fields of a point.
#define CTX_LASER 0      // 2: whether the previous laser followed its usual successor.
#define CTX_EMPTY 2      // 2: whether the previous point of the laser was a placeholder.
#define CTX_JUMP 4       // 3: the first point of the laser, a previous jump of one firing, another.
#define CTX_RANGE 7      // 8: the size of the previous range residual of the laser.
#define CTX_A 15         // 6
#define CTX_B 21         // 6
#define CTX_INT 27       // 64: the class of the previous level of the laser (16) times the class of the previous level
                         // of the file (mode 1) or of the range (mode 0) (4).
#define CTX_HEAD 91      // 8: the head of a point (whether the laser is the usual successor, the offsets a and b are
                         // zero), in the context of the same for the previous point of the expected laser.
#define NUM_CTX 99

static inline uint64_t zigzag(int64_t v) { return v >= 0 ? (uint64_t)v << 1 : ((uint64_t)(-v) << 1) - 1; }
static inline int64_t unzigzag(uint64_t u) { return (u & 1) ? -(int64_t)((u + 1) >> 1) : (int64_t)(u >> 1); }
static inline int bitlen(uint64_t u) { return u ? 64 - clz64(u) : 0; }

// A value as a symbol (0..95) and raw bits: below 16 the value itself, else the bit length and the bit below the top.
static inline int sym_of(uint64_t u, int *nbits, uint64_t *bits) {
    int big = u >= 16, nb = bitlen(u | 1);
    int raw = big ? nb - 2 : 0;
    *nbits = raw;
    *bits = u & ((1ull << raw) - 1);
    return big ? 16 + (nb - 5) * 2 + (int)((u >> (nb - 2)) & 1) : (int)u;
}
static inline uint64_t value_of(int sym, uint64_t bits) {
    if (sym < 16) return (uint64_t)sym;
    int nb = (sym - 16) / 2 + 5, top = (sym - 16) & 1;
    return ((uint64_t)(2 | top) << (nb - 2)) | bits;
}
static inline int extra_bits(int sym) { return sym < 16 ? 0 : (sym - 16) / 2 + 3; }
static inline int64_t rnd(double x) { return (int64_t)RINT(x); }
static inline int clsc(int64_t v, int cap) { int c = bitlen(zigzag(v)); return c < cap ? c : cap; }

static inline double wrap(double a) { return a - 2 * M_PI * RINT(a * (0.5 / M_PI)); }     // To [-pi, pi].

// atan2 within about 1e-5 rad: only the encoder uses it, to find the firing of a point.
static inline double fast_atan2(double y, double x) {
    double ax = fabs(x), ay = fabs(y);
    double mn = ax < ay ? ax : ay, mx = ax < ay ? ay : ax;
    double a = mn / (mx > 0 ? mx : 1.0), s = a * a;
    double r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a;
    r = ay > ax ? 1.5707963267948966 - r : r;
    r = x < 0 ? 3.141592653589793 - r : r;
    return y < 0 ? -r : r;
}

static double now_ms(void) {
#ifdef _MSC_VER
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f);
    return 1e3 * (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Raw bits.
// ---------------------------------------------------------------------------------------------------------------------
typedef struct { uint32_t *buf; int64_t pos; uint64_t acc; int n; } BitW;     // pos: in words.
// At most 32 bits at once (sf_encode() refuses coordinates that would need more), without a branch.
static inline void bw_put(BitW *w, uint64_t v, int n) {
    w->acc |= v << w->n;
    w->n += n;
    int full = w->n >= 32;
    w->buf[w->pos] = (uint32_t)w->acc;
    w->pos += full;
    w->acc >>= 32 * full;
    w->n -= 32 * full;
}
static inline void bw_flush(BitW *w) { if (w->n > 0) w->buf[w->pos++] = (uint32_t)w->acc; w->acc = 0; w->n = 0; }
typedef struct { const uint8_t *buf; int64_t pos, len; uint64_t acc; int n; } BitR;
static inline uint64_t br_get(BitR *r, int n) {      // At most 32 bits at once.
    if (r->n < n) {
        uint32_t w = 0; int64_t k = r->len - r->pos; if (k > 4) k = 4;
        if (k > 0) { memcpy(&w, r->buf + r->pos, (size_t)k); r->pos += k; }
        r->acc |= (uint64_t)w << r->n; r->n += 32;
    }
    uint64_t out = r->acc & ((1ull << n) - 1);
    r->acc >>= n; r->n -= n;
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The sensor model.
// ---------------------------------------------------------------------------------------------------------------------
typedef struct {
    int L;
    double ce[MAX_LASERS], se[MAX_LASERS], co[MAX_LASERS], so[MAX_LASERS], off[MAX_LASERS];
    double ox[MAX_LASERS], oy[MAX_LASERS], oz[MAX_LASERS];
    float fx[MAX_LASERS], fy[MAX_LASERS], fz[MAX_LASERS];
    double w[MAX_LASERS][4];             // The elevation wave (KITTI): over cos A, sin A, cos 2A, sin 2A.
    double w0[MAX_LASERS], w1[MAX_LASERS], w2[MAX_LASERS], w3[MAX_LASERS];     // The same, one array each (gathers).
    int wave;
    int nb[2][MAX_LASERS];               // The lasers below and above in elevation (-1: none).
    int64_t shift[2][MAX_LASERS];        // The firing of the neighbour at the same azimuth is f + shift.
} Lasers;

// The state of every laser: what its next point is predicted from.
typedef struct { int64_t f, qr, qa, qb, jump, rr, ra, rb; double inv; int lev, seen, empty; } LaserState;     // inv: 1 / qr.

// The neighbours of every laser in elevation (from the configuration) and the firing shifts to them (from the step).
static void lasers_neighbours(Lasers *ls, const int32_t *nb, double step) {
    for (int j = 0; j < ls->L; j++)
        for (int k = 0; k < 2; k++) {
            int m = nb ? nb[2 * j + k] : -1;
            ls->nb[k][j] = (m >= 0 && m < ls->L) ? m : -1;
            ls->shift[k][j] = (ls->nb[k][j] >= 0 && step > 0) ? rnd((ls->off[j] - ls->off[ls->nb[k][j]]) / step) : 0;
        }
}

// The range image of a chunk: the last range of every laser at every firing of the turn (0: none), for the
// prediction of the range from the neighbours in elevation.
typedef struct { uint16_t *q; int64_t mask; } RangeImage;
static void image_init(RangeImage *im, int L, double step, int64_t min_w) {
    int64_t w = 1;
    while (w < (int64_t)ceil(2 * M_PI / step) + 4 || w < min_w) w <<= 1;
    im->mask = w - 1;
    im->q = (uint16_t *)calloc((size_t)L * (size_t)w, sizeof(uint16_t));
}
static inline uint16_t image_at(const RangeImage *im, int j, int64_t f) { return im->q[(size_t)j * (im->mask + 1) + (f & im->mask)]; }
static inline void image_put(RangeImage *im, int j, int64_t f, int64_t qr) {
    im->q[(size_t)j * (im->mask + 1) + (f & im->mask)] = (uint16_t)(qr < 1 ? 1 : (qr > 65535 ? 65535 : qr));
}

// The prediction of the range of laser j at firing f: the median edge detector of LOCO-I on the range image, with the
// previous point of the laser (left), the neighbour at the same azimuth (up) and the neighbour at the azimuth of the
// left point (up-left). Without a neighbour, the left point. Also the context: the size of the gradient up-left to up.
static inline int64_t predict_range(const Lasers *ls, const RangeImage *im, int j, int64_t f, const LaserState *sj,
                                    int *ctx, int image) {
    int64_t a = sj->qr;
    if (!image) { *ctx = clsc(sj->rr, 7); return a; }
    for (int k = 0; k < 2; k++) {
        int m = ls->nb[k][j];
        if (m < 0 || !sj->seen) continue;
        int64_t b = image_at(im, m, f + ls->shift[k][j]), c = image_at(im, m, sj->f + ls->shift[k][j]);
        if (!b || !c) continue;
        int64_t g = b - c;
        *ctx = clsc(g, 6);
        int64_t mx = a > b ? a : b, mn = a > b ? b : a;
        return c >= mx ? mn : (c <= mn ? mx : a + b - c);
    }
    *ctx = 7;
    return a;
}

// The lasers: the elevation of the table plus the correction of the sweep (delta, in units of ANGLE_RES).
static void lasers_of(Lasers *ls, int L, const double *elev, const int16_t *delta, const double *offset,
                      const double *origin, const double *wave) {
    ls->L = L; ls->wave = 0;
    for (int j = 0; j < L; j++) {
        double e = elev[j] + (delta ? delta[j] * ANGLE_RES : 0.0);
        ls->ce[j] = cos(e); ls->se[j] = sin(e);
        for (int k = 0; k < 4; k++) { ls->w[j][k] = wave ? wave[4 * j + k] : 0.0; ls->wave |= ls->w[j][k] != 0; }
        ls->w0[j] = ls->w[j][0]; ls->w1[j] = ls->w[j][1]; ls->w2[j] = ls->w[j][2]; ls->w3[j] = ls->w[j][3];
        ls->co[j] = cos(offset[j]); ls->so[j] = sin(offset[j]); ls->off[j] = offset[j];
        ls->ox[j] = origin[3 * j]; ls->oy[j] = origin[3 * j + 1]; ls->oz[j] = origin[3 * j + 2];
        ls->fx[j] = (float)ls->ox[j]; ls->fy[j] = (float)ls->oy[j]; ls->fz[j] = (float)ls->oz[j];
    }
}

// The cosine and sine of the azimuth of every firing of a turn: by rotation, exact again every 256 firings.
typedef struct { int64_t lo, hi; double *c, *s; } FiringLut;
static void lut_build(FiringLut *t, double az0, double step) {
    int64_t half = (int64_t)ceil(M_PI / step) + 2;
    t->lo = -half; t->hi = half;
    t->c = (double *)malloc(sizeof(double) * (size_t)(2 * half + 1));
    t->s = (double *)malloc(sizeof(double) * (size_t)(2 * half + 1));
    double cs = cos(step), ss = sin(step), c = 0, s = 0;
    for (int64_t f = -half; f <= half; f++) {
        if (((f + half) & 255) == 0) { double a = az0 + (double)f * step; c = cos(a); s = sin(a); }
        else { double c2 = c * cs - s * ss; s = s * cs + c * ss; c = c2; }
        t->c[f + half] = c; t->s[f + half] = s;
    }
}
static void lut_free(FiringLut *t) { free(t->c); free(t->s); }

// u: the direction, ta: the tangent along the turn, tb: the tangent along the elevation (orthonormal).
static inline void basis_cs(const Lasers *ls, int j, double cf, double sf, double *u, double *ta, double *tb) {
    double ca = cf * ls->co[j] - sf * ls->so[j], sa = sf * ls->co[j] + cf * ls->so[j];
    double ce = ls->ce[j], se = ls->se[j];
    if (ls->wave) {           // The elevation plus the wave at this azimuth, by a second order expansion.
        const double *w = ls->w[j];
        double d = w[0] * ca + w[1] * sa + w[2] * (ca * ca - sa * sa) + w[3] * 2 * ca * sa, h = 1 - 0.5 * d * d;
        double ce2 = ce * h - se * d, se2 = se * h + ce * d;
        ce = ce2; se = se2;
    }
    u[0] = ce * ca; u[1] = ce * sa; u[2] = se;
    ta[0] = -sa; ta[1] = ca; ta[2] = 0.0;
    tb[0] = -se * ca; tb[1] = -se * sa; tb[2] = ce;
}
static inline void basis(const Lasers *ls, const FiringLut *t, int j, int64_t f, double *u, double *ta, double *tb) {
    int64_t i = f < t->lo ? 0 : (f > t->hi ? t->hi - t->lo : f - t->lo);
    basis_cs(ls, j, t->c[i], t->s[i], u, ta, tb);
}

// Mode 1 (the lasers of a firing together in the file): a firing starts where a laser repeats, so the firing of a point
// costs nothing. The azimuth of every firing is coded once, in units of ANGLE_RES, predicted from the two before.
typedef struct { uint64_t set[4]; int64_t count, q, d, res; double c, s; } Firing;
static inline int firing_has(const Firing *fr, int j) { return (fr->set[j >> 6] >> (j & 63)) & 1; }
static inline int firing_ctx(const Firing *fr) { return CTX_JUMP + (fr->count < 2 ? 2 : (bitlen(zigzag(fr->res)) <= 4 ? 0 : 1)); }
static inline int64_t firing_pred(const Firing *fr) { return fr->count < 1 ? 0 : (fr->count < 2 ? fr->q : fr->q + fr->d); }
static inline void firing_set(Firing *fr, int64_t q) {
    // fr->count is already the index of the new firing.
    fr->res = q - firing_pred(fr);
    fr->d = fr->count >= 1 ? q - fr->q : 0;
    fr->q = q;
    double a = (double)q * ANGLE_RES;
    fr->c = cos(a); fr->s = sin(a);
}


// The firing of a point for the extra channels of the file (fast.py): in mode 0 its firing, in mode 1 the azimuth of
// its firing in steps from the azimuth of firing 0. Integers only, so the encoder and every decoder agree.
static inline int32_t firing_out_of(int mode, int64_t f, int64_t q, int64_t q0, int64_t qs) {
    if (!mode) return (int32_t)f;
    int64_t d = q - q0;
    return (int32_t)(d >= 0 ? d / qs : -((-d + qs - 1) / qs));
}
// The class of a level for a context: the level shifted, at most top.
static inline int lclass(int lev, int shift, int top) { int c = lev >> shift; return c < top ? c : top; }
static inline int jump_ctx(const LaserState *s) { return CTX_JUMP + (!s->seen ? 2 : (s->jump == 1 ? 0 : 1)); }

// The prediction of an offset across the ray: the angle of the previous point at the new range (ratio: qr / qr_prev).
static inline int64_t predict_t(int64_t q_prev, double ratio) { return ratio > 0 ? rnd((double)q_prev * ratio) : q_prev; }
// The ratio is qr times the stored inverse of the previous range, so no division waits on the previous point.
static inline double ratio_of(const LaserState *sj, int64_t qr) {
    return (sj->qr > 0 && qr > 0) ? (double)qr * sj->inv : 0.0;
}

// The point in meters, as the decoder writes it.
static inline void point_of(const Lasers *ls, int j, const double *u, const double *ta, const double *tb, int64_t qr,
                            int64_t qa, int64_t qb, double dr, double s, float *p) {
    double r = (double)qr * dr, a = (double)qa * s, b = (double)qb * s;
    p[0] = (float)(r * u[0] + a * ta[0] + b * tb[0] + ls->ox[j]);
    p[1] = (float)(r * u[1] + a * ta[1] + b * tb[1] + ls->oy[j]);
    p[2] = (float)(r * u[2] + b * tb[2] + ls->oz[j]);
}

// ---------------------------------------------------------------------------------------------------------------------
// rANS (after rans64.h of Fabian Giesen, public domain): 64-bit states, 32-bit words, reciprocal multiplication.
// ---------------------------------------------------------------------------------------------------------------------
typedef struct { uint64_t x_max, rcp_freq; uint32_t bias, cmpl_freq, rcp_shift, pad; } EncSym;
static void enc_sym_init(EncSym *e, uint32_t start, uint32_t freq) {
    e->x_max = ((RANS_L >> SCALE_BITS) << 32) * freq;
    e->cmpl_freq = M - freq;
    if (freq < 2) {
        e->rcp_freq = ~0ull; e->rcp_shift = 0; e->bias = start + M - 1;
    } else {
        uint32_t shift = 0;
        while (freq > (1u << shift)) shift++;
        uint64_t x0 = freq - 1, x1 = 1ull << (shift + 31);
        uint64_t t1 = x1 / freq;
        x0 += (x1 % freq) << 32;
        uint64_t t0 = x0 / freq;
        e->rcp_freq = t0 + (t1 << 32); e->rcp_shift = shift - 1; e->bias = start;
    }
}
#if defined(_MSC_VER) && defined(_M_X64)
static inline uint64_t mulhi(uint64_t a, uint64_t b) { return __umulh(a, b); }
#elif defined(_MSC_VER)
static inline uint64_t mulhi(uint64_t a, uint64_t b) {
    uint64_t al = (uint32_t)a, ah = a >> 32, bl = (uint32_t)b, bh = b >> 32;
    uint64_t t = ah * bl + ((al * bl) >> 32), u = al * bh + (uint32_t)t;
    return ah * bh + (t >> 32) + (u >> 32);
}
#else
static inline uint64_t mulhi(uint64_t a, uint64_t b) { return (uint64_t)(((unsigned __int128)a * b) >> 64); }
#endif

static void normalize(const uint32_t *count, uint16_t *freq) {
    uint64_t total = 0;
    for (int s = 0; s < ALPHABET; s++) total += count[s];
    memset(freq, 0, sizeof(uint16_t) * ALPHABET);
    if (total == 0) return;
    int64_t sum = 0; int best = -1;
    for (int s = 0; s < ALPHABET; s++) {
        if (!count[s]) continue;
        uint64_t f = (uint64_t)count[s] * M / total;
        if (f == 0) f = 1;
        freq[s] = (uint16_t)f; sum += (int64_t)f;
        if (best < 0 || count[s] > count[best]) best = s;
    }
    int64_t diff = (int64_t)M - sum;
    if ((int64_t)freq[best] + diff >= 1) { freq[best] = (uint16_t)(freq[best] + diff); return; }
    while (diff < 0)
        for (int s = 0; s < ALPHABET && diff < 0; s++) if (freq[s] > 1) { freq[s]--; diff++; }
}

typedef uint16_t Code;     // The symbol (low byte) and the context (high byte).

// The header: 'SF1', version 1, n, chunks (int64), tol, step, az0, dr, s (double), mode, options (int64: bit 0 the range
// image predictor, bits 8 and up the intensity quantizer), L, the placeholder flag
// (int32), then the elevation correction of every laser (int16).
#define HEADER (4 + 8 + 8 + 5 * 8 + 2 * 8 + 4 + 4)

// ---------------------------------------------------------------------------------------------------------------------
// Encoder.
// ---------------------------------------------------------------------------------------------------------------------
typedef struct {
    int64_t begin, end;
    Code *codes; int64_t nc;
    uint32_t *bits; int64_t nbits_bytes;
    uint32_t *words; int64_t nw;
    int64_t misses; double worst;
    uint32_t count[NUM_CTX][ALPHABET];
    int64_t raw_bits[8];
} Chunk;

// The field of every context, for the statistics: laser, near, jump, range, a, b, intensity.
static int field_of(int ctx) {
    return ctx >= CTX_HEAD ? 0 : ctx < CTX_EMPTY ? 0 : ctx < CTX_JUMP ? 1 : ctx < CTX_RANGE ? 2 : ctx < CTX_A ? 3 : ctx < CTX_B ? 4 :
           ctx < CTX_INT ? 5 : 6;
}

#define FAR_SUM 500.0        // Points farther than this (sum of the absolute coordinates, in meters) are checked.
#define RULE_RHO 0.98     // The rule of Spindle on the intensity: the smallest rank correlation.
#define NEAR_DIST 1.0         // Points nearer than this (in meters) are coded with their own state (nuScenes placeholders).

#define PUT(field, value, ctx) do { int nb_ = 0; uint64_t b_ = 0; int s_ = sym_of(value, &nb_, &b_); \
        codes[nc++] = (Code)(s_ | ((ctx) << 8)); count[ctx][s_]++; \
        bw_put(&bw, b_, nb_); } while (0)

static void chunk_symbols(Chunk *c, const float *SF_RESTRICT pts, const Lasers *SF_RESTRICT ls,
                          const FiringLut *SF_RESTRICT lut, double az0, double step, double dr, double s, double tol,
                          int lshift, const uint16_t *SF_RESTRICT level_of, int near_flag, int mode, int options,
                          int64_t q0, int64_t qs, int32_t *firing_out) {
    int lshift16 = lshift >> 8; lshift &= 255;        // The two shifts of the level classes, packed by the caller.
    RangeImage im; image_init(&im, ls->L, step, mode ? 8192 : 0);
    Firing fr; memset(&fr, 0, sizeof(fr)); fr.count = -1;
    double fdev = 0;          // Mode 1: the angular deviation along the turn of the previous point of the firing.
    int plev = 0;             // The level of the previous point of the file.
    int64_t r10 = rnd(10 / dr), r20 = rnd(20 / dr), r40 = rnd(40 / dr);
    uint32_t count[NUM_CTX][ALPHABET]; memset(count, 0, sizeof(count));
    BitW bw = {c->bits, 0, 0, 0};
    static const LaserState zero;
    LaserState st[2][MAX_LASERS];
    for (int j = 0; j < MAX_LASERS; j++) { st[0][j] = zero; st[1][j] = zero; }
    int prev_laser = 0, succ[MAX_LASERS], hit = 1, L = ls->L > 0 ? ls->L : 1;
    for (int j = 0; j < MAX_LASERS; j++) succ[j] = (j + 1) % L;
    int near_prev[MAX_LASERS] = {0};
    int64_t nc = 0, misses = 0; double worst = 0;
    double inv = 1.0 / step, inv_dr = 1.0 / dr, inv_s = 1.0 / s, tol2 = tol * tol, tsnap2 = (tol * 0.995) * (tol * 0.995);
    Code *SF_RESTRICT codes = c->codes;
    // The points go in blocks: first the firings (mode 1, in order), then the geometry of every point (independent of
    // the other points, so the compiler can vectorize it), then the coding in order (predictions and symbols only).
    enum { BLK = 256 };
    int32_t J[BLK], FCTX[BLK]; uint8_t NEARV[BLK], FARV[BLK], FNEW[BLK]; uint16_t LEV[BLK];
    double FD[BLK], CF[BLK], SF[BLK], QRD[BLK], VA[BLK], VB[BLK], BUD[BLK]; int64_t FRES[BLK], FQ[BLK];
    const double two_near = NEAR_DIST * NEAR_DIST;
    for (int64_t b0 = c->begin; b0 < c->end; b0 += BLK) {
        int nbk = (int)(c->end - b0 < BLK ? c->end - b0 : BLK);
        const float *SF_RESTRICT blk = pts + 5 * b0;
        for (int k = 0; k < nbk; k++) J[k] = (int)blk[5 * k + 4];
        // 1. The firings (mode 1): a new firing where a laser repeats, its azimuth from its first point farther than
        // NEAR_DIST (looking ahead in the firing).
        if (mode) {
            for (int k = 0; k < nbk; k++) {
                int j = J[k];
                FNEW[k] = 0;
                if (fr.count < 0 || firing_has(&fr, j)) {
                    memset(fr.set, 0, sizeof(fr.set)); fr.count++;
                    uint64_t look[4] = {0, 0, 0, 0}; double am = 0; int found = 0;
                    for (int64_t q = b0 + k; q < c->end; q++) {
                        const float *pq = pts + 5 * q; int jk = (int)pq[4];
                        if ((look[jk >> 6] >> (jk & 63)) & 1) break;
                        look[jk >> 6] |= 1ull << (jk & 63);
                        double qx = (double)pq[0] - ls->ox[jk], qy = (double)pq[1] - ls->oy[jk], qz = (double)pq[2] - ls->oz[jk];
                        if (qx * qx + qy * qy + qz * qz >= two_near) { am = fast_atan2(qy, qx) - ls->off[jk]; found = 1; break; }
                    }
                    int64_t pq = firing_pred(&fr);
                    int64_t q = found ? pq + rnd(wrap(am - (double)pq * ANGLE_RES) / ANGLE_RES) : pq;
                    FNEW[k] = 1; FRES[k] = q - pq; FCTX[k] = firing_ctx(&fr);
                    firing_set(&fr, q);
                }
                fr.set[j >> 6] |= 1ull << (j & 63);
                FD[k] = (double)fr.count; CF[k] = fr.c; SF[k] = fr.s; FQ[k] = fr.q;
            }
        }
        // 2. The geometry (vectorized: the constants of the lasers are gathered by the laser index).
        double X[BLK], Y[BLK], Z[BLK];
        float PX[BLK], PY[BLK], PZ[BLK];
        for (int k = 0; k < nbk; k++) {
            const float *p = blk + 5 * k;
            PX[k] = p[0]; PY[k] = p[1]; PZ[k] = p[2];
            float fv = RINTF(p[3]); fv = fv < 0 ? 0 : (fv > 255 ? 255 : fv);
            LEV[k] = level_of[(int)fv];
        }
        SF_SIMD
        for (int k = 0; k < nbk; k++) {
            int j = J[k];
            double x = (double)PX[k] - ls->ox[j], y = (double)PY[k] - ls->oy[j], z = (double)PZ[k] - ls->oz[j];
            X[k] = x; Y[k] = y; Z[k] = z;
            NEARV[k] = near_flag && x * x + y * y + z * z < two_near;
            FARV[k] = fabsf(PX[k]) + fabsf(PY[k]) + fabsf(PZ[k]) > (float)FAR_SUM;
        }
        if (!mode) {
            const double lo = (double)lut->lo, span = (double)(lut->hi - lut->lo);
            SF_SIMD
            for (int k = 0; k < nbk; k++) {
                int j = J[k];
                double f = RINT(wrap(fast_atan2(Y[k], X[k]) - ls->off[j] - az0) * inv);
                double fi = f - lo;
                fi = fi < 0 ? 0 : (fi > span ? span : fi);
                int idx = (int)fi;
                FD[k] = f; CF[k] = lut->c[idx]; SF[k] = lut->s[idx];
            }
        }
        SF_SIMD
        for (int k = 0; k < nbk; k++) {
            int j = J[k];
            double cf = CF[k], sf = SF[k], co = ls->co[j], so = ls->so[j];
            double ca = cf * co - sf * so, sa = sf * co + cf * so, ce = ls->ce[j], se = ls->se[j];
            // The wave (zero where the lidar has none, which leaves the elevation exactly as it is).
            double d = ls->w0[j] * ca + ls->w1[j] * sa + ls->w2[j] * (ca * ca - sa * sa) + ls->w3[j] * 2 * ca * sa;
            double h = 1 - 0.5 * d * d, ce2 = ce * h - se * d, se2 = se * h + ce * d;
            double x = X[k], y = Y[k], z = Z[k];
            double vr = x * (ce2 * ca) + y * (ce2 * sa) + z * se2;
            double qr = RINT(vr * inv_dr), er = vr - qr * dr;
            QRD[k] = qr; BUD[k] = tsnap2 - er * er;
            VA[k] = x * -sa + y * ca;
            VB[k] = x * (-se2 * ca) + y * (-se2 * sa) + z * ce2;
        }
        // 3. The coding, in order.
        for (int k = 0; k < nbk; k++) {
            // First everything about the point, then its symbols: the head (whether the laser is the usual successor
            // and the offsets are zero), the laser, the placeholder flag, the firing, the range, the offsets that are
            // not zero and the intensity.
            int j = J[k];
            int64_t vl = (int64_t)j - succ[prev_laser];
            const LaserState *se_ = &st[0][succ[prev_laser]];
            int hctx = CTX_HEAD + hit + 2 * (se_->ra != 0) + 4 * (se_->rb != 0);
            int is_near = NEARV[k];
            LaserState *sj = &st[is_near][j];
            int64_t f = (int64_t)FD[k], jump = sj->seen ? f - sj->f : f;
            if (mode && FNEW[k]) fdev = 0;
            // The offsets across the ray take their prediction where the point stays within the bound (a residual of
            // 0, the cheapest symbol), else they are rounded (always within the bound).
            int64_t qr = (int64_t)QRD[k];
            double va = VA[k], vb = VB[k], budget = BUD[k];
            double ratio = ratio_of(sj, qr), inv_qr = qr > 0 ? 1.0 / (double)qr : 0.0;
            int64_t pa = (mode && ratio > 0) ? rnd((double)sj->qa * ratio + fdev * (double)qr) : predict_t(sj->qa, ratio);
            int64_t pb = predict_t(sj->qb, ratio);
            int64_t qa = rnd(va * inv_s), qb = rnd(vb * inv_s);
            double eap = va - (double)pa * s, ebp = vb - (double)pb * s;
            double ear = va - (double)qa * s, ebr = vb - (double)qb * s;
            int c1 = eap * eap + ebp * ebp <= budget, c2 = eap * eap + ebr * ebr <= budget, c3 = ear * ear + ebp * ebp <= budget;
            int take_a = c1 | c2, take_b = c1 | ((!c2) & c3);
            qa = take_a ? pa : qa; qb = take_b ? pb : qb;
            // The bound holds by construction (the steps), up to the rounding of the decoded point to float32, which
            // the margin of the steps covers for points within FAR_SUM meters. Farther points are checked.
            if (UNLIKELY(FARV[k])) {
                const float *p = blk + 5 * k;
                double u[3], ta[3], tb[3];
                float rp[3];
                basis_cs(ls, j, CF[k], SF[k], u, ta, tb);
                point_of(ls, j, u, ta, tb, qr, qa, qb, dr, s, rp);
                double ex = (double)rp[0] - p[0], ey = (double)rp[1] - p[1], ez = (double)rp[2] - p[2];
                double e2 = ex * ex + ey * ey + ez * ez;
                if (e2 > worst) worst = e2;
                misses += e2 > tol2;
            }
            int rctx;
            int64_t rr = qr - (is_near ? sj->qr : predict_range(ls, &im, j, f, sj, &rctx, options & 1));
            if (is_near) rctx = 7;
            int64_t ra = qa - pa, rb = qb - pb;
            PUT(0, (uint64_t)((vl != 0) | (ra != 0) << 1 | (rb != 0) << 2), hctx);
            if (vl) PUT(0, zigzag(vl) - 1, CTX_LASER + hit);
            hit = vl == 0; succ[prev_laser] = j; prev_laser = j;
            if (near_flag) {
                PUT(1, (uint64_t)is_near, CTX_EMPTY + near_prev[j]);
                near_prev[j] = is_near;
            }
            if (mode) {
                if (FNEW[k]) PUT(2, zigzag(FRES[k]), FCTX[k]);
            } else {
                PUT(2, zigzag(jump - sj->jump), jump_ctx(sj));
            }
            PUT(3, zigzag(rr), CTX_RANGE + rctx);
            if (!is_near) image_put(&im, j, f, qr);
            if (ra) PUT(4, zigzag(ra) - 1, CTX_A + clsc(sj->ra, 5));
            if (mode && ratio > 0) fdev = ((double)qa - (double)sj->qa * ratio) * inv_qr;
            if (rb) PUT(5, zigzag(rb) - 1, CTX_B + clsc(sj->rb, 5));
            sj->f = f; sj->qr = qr; sj->qa = qa; sj->qb = qb; sj->jump = jump; sj->inv = inv_qr;
            sj->rr = rr; sj->ra = ra; sj->rb = rb; sj->seen = 1;
            if (firing_out) firing_out[b0 + k] = firing_out_of(mode, f, mode ? FQ[k] : 0, q0, qs);
            int lev = LEV[k];
            LaserState *si = &st[0][j];
            int second = mode ? lclass(plev, lshift, 3) : (is_near ? 0 : (qr < r10 ? 0 : qr < r20 ? 1 : qr < r40 ? 2 : 3));
            PUT(6, (uint64_t)lev, CTX_INT + 4 * lclass(si->lev, lshift16, 15) + second);
            si->lev = lev; plev = lev;
        }
    }
    bw_flush(&bw);
    memcpy(c->count, count, sizeof(count));
    free(im.q);
    c->nc = nc; c->nbits_bytes = 4 * bw.pos; c->misses = misses; c->worst = worst;
}
#undef PUT

static void chunk_rans(Chunk *c, const EncSym (*es)[ALPHABET]) {
    uint32_t *w = c->words; int64_t nw = 0;
    uint64_t x0 = RANS_L, x1 = RANS_L;
    for (int64_t k = c->nc - 1; k >= 0; k--) {
        Code cd = c->codes[k];
        const EncSym *e = &es[cd >> 8][cd & 255];
        uint64_t *xp = (k & 1) ? &x1 : &x0;
        uint64_t x = *xp;
        if (x >= e->x_max) { w[nw++] = (uint32_t)x; x >>= 32; }
        uint64_t q = mulhi(x, e->rcp_freq) >> e->rcp_shift;
        *xp = x + e->bias + q * e->cmpl_freq;
    }
    w[nw++] = (uint32_t)x1; w[nw++] = (uint32_t)(x1 >> 32);
    w[nw++] = (uint32_t)x0; w[nw++] = (uint32_t)(x0 >> 32);
    for (int64_t a = 0, b = nw - 1; a < b; a++, b--) { uint32_t t = w[a]; w[a] = w[b]; w[b] = t; }
    c->nw = nw;
}

// timing: [0] total ms, [1] misses, [2] worst error, [3] table bytes, [4] rANS bytes, [5] raw bytes,
//         [6] model ms, [7] symbols ms, [8] tables ms, [9] rANS ms, [10..16] bits of the fields (symbols and raw):
//         laser, near, firing, range, a, b, intensity.
// The elevation correction of every laser for this sweep: the median difference between the elevation of a sample of
// the points (farther than 2 m) and the model (table plus wave), in units of ANGLE_RES.
static void elevation_deltas(const float *pts, int64_t n, const Lasers *ls, int16_t *delta) {
    enum { PER = 64 };
    double *buf = (double *)malloc(sizeof(double) * MAX_LASERS * PER);
    if (!buf) { memset(delta, 0, 2 * (size_t)ls->L); return; }
    int cnt[MAX_LASERS] = {0};
    int64_t step = n / (PER * (int64_t)ls->L / 2) + 1;
    for (int64_t i = 0; i < n; i += step) {
        const float *p = pts + 5 * i;
        int j = (int)p[4];
        if (cnt[j] >= PER) continue;
        double x = (double)p[0] - ls->ox[j], y = (double)p[1] - ls->oy[j], z = (double)p[2] - ls->oz[j];
        double h = sqrt(x * x + y * y);
        if (h < 2.0) continue;
        double ca = x / h, sa = y / h, e = fast_atan2(z, h) - atan2(ls->se[j], ls->ce[j]);
        if (ls->wave) {
            const double *w = ls->w[j];
            e -= w[0] * ca + w[1] * sa + w[2] * (ca * ca - sa * sa) + w[3] * 2 * ca * sa;
        }
        buf[j * PER + cnt[j]++] = e;
    }
    for (int j = 0; j < ls->L; j++) {
        int m = cnt[j];
        if (m == 0) { delta[j] = 0; continue; }
        double *d = buf + j * PER;
        for (int a = 1; a < m; a++) { double v = d[a]; int b = a - 1; while (b >= 0 && d[b] > v) { d[b + 1] = d[b]; b--; } d[b + 1] = v; }
        double med = d[m / 2] / ANGLE_RES;
        delta[j] = (int16_t)(med > 32767 ? 32767 : (med < -32767 ? -32767 : rnd(med)));
    }
    free(buf);
}

// The rank correlation (Spearman) between the intensity and its level value, from the histogram of the intensity
// (0-255, rounded) and the monotone map to the levels: the ranks of tied values are their mean rank.
static double rank_correlation(const int64_t *hist, const uint16_t *level_of, int levels) {
    double n = 0;
    for (int v = 0; v < 256; v++) n += (double)hist[v];
    if (n < 2) return 1.0;
    double rv[256], cum = 0;
    for (int v = 0; v < 256; v++) { rv[v] = cum + (hist[v] + 1) / 2.0; cum += (double)hist[v]; }
    double lc[256] = {0}, rl[256];
    for (int v = 0; v < 256; v++) lc[level_of[v]] += (double)hist[v];
    cum = 0;
    for (int k = 0; k < levels && k < 256; k++) { rl[k] = cum + (lc[k] + 1) / 2.0; cum += lc[k]; }
    double m = (n + 1) / 2.0, sxy = 0, sxx = 0, syy = 0;
    for (int v = 0; v < 256; v++) {
        if (!hist[v]) continue;
        double x = rv[v] - m, y = rl[level_of[v]] - m;
        sxy += hist[v] * x * y; sxx += hist[v] * x * x; syy += hist[v] * y * y;
    }
    return (sxx > 0 && syy > 0) ? sxy / sqrt(sxx * syy) : 1.0;
}

// The payload of a sweep. Returns its size, or a negative error: -1 bad arguments, -2 the buffer is too small, -3 a
// laser index outside the tables, -4 a coordinate beyond 100 km, -7 a point outside the bound (the caller then codes
// the sweep with Spindle).
SF_API int64_t sf_encode(const float *pts, int64_t n, int32_t L, const double *elev, const double *offset,
                         const double *origin, const double *wave, const int32_t *nb, const uint16_t *level_of_all,
                         const int32_t *levels_all, const int32_t *ctx_levels_all, int32_t num_quant, double tol, double radial_share, int32_t chunks,
                         int32_t threads, int32_t near_flag, int32_t options, int32_t *firing_out, uint8_t *out,
                         int64_t cap, double *timing) {
    // Bit 1 of the options: the caller gives the quantizer of the intensity (bits 8 and up), e.g. the same one for all
    // lidars of a sweep, so that the rule holds for the whole sweep.
    int forced = (options & 2) ? (options >> 8) : -1;
    options &= 1;
    double t0 = now_ms();
    if (L < 1 || L > MAX_LASERS || chunks < 1 || chunks > MAX_CHUNKS || n < 0 || num_quant < 1 || !(tol > 0)
        || !(radial_share > 0 && radial_share < 1)) return -1;
    if (cap < HEADER + 2 * MAX_LASERS + NUM_CTX * (12 + 2 * ALPHABET)) return -2;
    if (threads < 1) threads = 1;
    if (threads > chunks) threads = chunks;
    // The laser index must be a laser of the tables, the coordinates within 100 km (at most 32 raw bits per value).
    for (int64_t i = 0; i < n; i++) {
        const float *p = pts + 5 * i;
        if (!(p[4] >= 0 && p[4] < L) || p[4] != (float)(int)p[4]) return -3;
        if (!(fabs(p[0]) < 1e5 && fabs(p[1]) < 1e5 && fabs(p[2]) < 1e5)) return -4;
    }
    Lasers ls; lasers_of(&ls, L, elev, NULL, offset, origin, wave);
    int16_t delta[MAX_LASERS] = {0};
    elevation_deltas(pts, n, &ls, delta);
    lasers_of(&ls, L, elev, delta, offset, origin, wave);
    // The intensity levels of the sweep: the fewest of the quantizers (8, 16, ... levels) with a rank correlation of at
    // least RULE_RHO (the rule of Spindle), from the histogram of the intensity of the points (without placeholders).
    int64_t hist[256] = {0};
    for (int64_t i = 0; i < n; i++) {
        const float *p = pts + 5 * i;
        int j = (int)p[4];
        if (near_flag) {
            double x = (double)p[0] - ls.ox[j], y = (double)p[1] - ls.oy[j], z = (double)p[2] - ls.oz[j];
            if (x * x + y * y + z * z < NEAR_DIST * NEAR_DIST) continue;
        }
        int iv = (int)RINTF(p[3]); iv = iv < 0 ? 0 : (iv > 255 ? 255 : iv);
        hist[iv]++;
    }
    int quant = num_quant - 1;
    if (forced >= 0 && forced < num_quant) quant = forced;
    else
        for (int t = 0; t < num_quant; t++)
            if (rank_correlation(hist, level_of_all + 256 * t, levels_all[t]) >= RULE_RHO) { quant = t; break; }
    const uint16_t *level_of = level_of_all + 256 * quant;
    options = (options & 255) | (quant << 8);
    // The classes of the levels for the contexts come from the levels below the exact intensity (ctx_levels_all): the
    // exact levels above them share the top class.
    int ctx_levels = ctx_levels_all[quant] < 1 ? 1 : ctx_levels_all[quant];
    int lshift = ctx_levels > 4 ? bitlen((uint64_t)ctx_levels - 1) - 2 : 0;     // A level to its class (0-3).
    int lshift16 = ctx_levels > 16 ? bitlen((uint64_t)ctx_levels - 1) - 4 : 0;  // A level to its class (0-15).
    // The steps: dr along the ray, s across it, with sqrt((dr/2)^2 + 2 (s/2)^2) a little below tol, which leaves room
    // for the rounding to float32 of points within a few hundred meters.
    double t = tol * 0.995;
    double dr = 2 * t * radial_share, s = 2 * t * sqrt((1 - radial_share * radial_share) / 2);

    // The step between firings: the median change of the azimuth between two points of a laser in the first points.
    double last[MAX_LASERS]; int has[MAX_LASERS] = {0};
    int64_t ns = 0, cap_s = n < 4096 ? n : 4096;
    double d[4096];
    for (int64_t i = 0; i < cap_s; i++) {
        const float *p = pts + 5 * i;
        int j = (int)p[4];
        double a = fast_atan2((double)p[1] - ls.oy[j], (double)p[0] - ls.ox[j]);
        if (has[j]) { double x = wrap(a - last[j]); if (fabs(x) < 0.02 && x != 0) d[ns++] = fabs(x); }
        last[j] = a; has[j] = 1;
    }
    double step = 0.003;
    if (ns > 0) {
        int64_t k = ns / 2;
        for (int64_t a = 0, b = ns - 1; a < b;) {
            double pv = d[(a + b) / 2]; int64_t i = a, j = b;
            while (i <= j) { while (d[i] < pv) i++; while (d[j] > pv) j--; if (i <= j) { double x = d[i]; d[i] = d[j]; d[j] = x; i++; j--; } }
            if (k <= j) b = j; else if (k >= i) a = i; else break;
        }
        step = d[k];
    }
    if (step < MIN_STEP) step = MIN_STEP;     // The decoder refuses smaller steps (their tables would be too large).
    // The mode of the firing: 1 where consecutive points of the file are mostly of different lasers.
    int64_t same = 0;
    for (int64_t i = 1; i < cap_s; i++) same += pts[5 * i + 4] == pts[5 * i - 1];
    int mode = 2 * same < cap_s;
    lasers_neighbours(&ls, nb, mode ? 0.0 : step);
    double az0 = 0;
    if (n) { int j = (int)pts[4]; az0 = wrap(fast_atan2((double)pts[1] - ls.oy[j], (double)pts[0] - ls.ox[j]) - ls.off[j]); }
    FiringLut lut; lut_build(&lut, az0, step);
    double t1 = now_ms();

    // The symbols of every chunk.
    Chunk *ch = (Chunk *)malloc(sizeof(Chunk) * (size_t)chunks);
    for (int c = 0; c < chunks; c++) {
        ch[c].begin = n * c / chunks; ch[c].end = n * (c + 1) / chunks;
        int64_t m = ch[c].end - ch[c].begin;
        ch[c].codes = (Code *)malloc(sizeof(Code) * (size_t)(7 * m + 1));
        ch[c].bits = (uint32_t *)malloc((size_t)(8 * 7 * m + 64));
        ch[c].words = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(7 * m + 8));
    }
    int64_t q0 = rnd(az0 / ANGLE_RES), qs = rnd(step / ANGLE_RES);
    if (qs < 1) qs = 1;
    int c;
    #pragma omp parallel for num_threads(threads) schedule(static, 1)
    for (c = 0; c < chunks; c++)
        chunk_symbols(&ch[c], pts, &ls, &lut, az0, step, dr, s, tol, lshift | (lshift16 << 8), level_of, near_flag, mode,
                      options, q0, qs, firing_out);
    lut_free(&lut);
    double t2 = now_ms();

    // The tables, from the counts of all chunks.
    uint32_t count[NUM_CTX][ALPHABET];
    memcpy(count, ch[0].count, sizeof(count));
    for (c = 1; c < chunks; c++)
        for (int k = 0; k < NUM_CTX; k++) for (int sy = 0; sy < ALPHABET; sy++) count[k][sy] += ch[c].count[k][sy];
    uint16_t freq[NUM_CTX][ALPHABET];
    EncSym (*es)[ALPHABET] = malloc(sizeof(EncSym) * NUM_CTX * ALPHABET);
    int64_t pos = HEADER;
    memcpy(out + pos, delta, 2 * (size_t)L); pos += 2 * L;
    for (c = 0; c < NUM_CTX; c++) {
        normalize(count[c], freq[c]);
        uint32_t acc = 0;
        uint8_t mask[12] = {0};
        for (int sy = 0; sy < ALPHABET; sy++) {
            if (freq[c][sy]) { enc_sym_init(&es[c][sy], acc, freq[c][sy]); mask[sy >> 3] |= (uint8_t)(1 << (sy & 7)); }
            acc += freq[c][sy];
        }
        memcpy(out + pos, mask, 12); pos += 12;
        for (int sy = 0; sy < ALPHABET; sy++) if (freq[c][sy]) { memcpy(out + pos, &freq[c][sy], 2); pos += 2; }
    }
    int64_t table_bytes = pos - HEADER;     // With the corrections.
    double t3 = now_ms();

    #pragma omp parallel for num_threads(threads) schedule(static, 1)
    for (c = 0; c < chunks; c++) chunk_rans(&ch[c], (const EncSym (*)[ALPHABET])es);
    double t4 = now_ms();

    // The chunk directory (points, rANS words, raw bytes), then the chunks.
    int64_t rans_bytes = 0, raw_bytes = 0, misses = 0; double worst = 0;
    int64_t need = pos + 24 * chunks;
    for (int c = 0; c < chunks; c++) need += 4 * ch[c].nw + ch[c].nbits_bytes;
    int ok = need <= cap;
    if (ok) {
        for (int c = 0; c < chunks; c++) {
            int64_t d3[3] = {ch[c].end - ch[c].begin, ch[c].nw, ch[c].nbits_bytes};
            memcpy(out + pos, d3, 24); pos += 24;
        }
        for (int c = 0; c < chunks; c++) {
            memcpy(out + pos, ch[c].words, 4 * (size_t)ch[c].nw); pos += 4 * ch[c].nw;
            memcpy(out + pos, ch[c].bits, (size_t)ch[c].nbits_bytes); pos += ch[c].nbits_bytes;
            rans_bytes += 4 * ch[c].nw; raw_bytes += ch[c].nbits_bytes;
        }
    }
    double fbits[7] = {0}; (void)worst;
    for (int c = 0; c < chunks; c++) {
        misses += ch[c].misses; if (ch[c].worst > worst) worst = ch[c].worst;
        free(ch[c].codes); free(ch[c].bits); free(ch[c].words);
    }
    free(ch); free(es);
    if (!ok) return -2;
    if (misses) return -7;
    uint8_t *h = out;
    memcpy(h, "SF1", 3); h[3] = 1; h += 4;
    memcpy(h, &n, 8); h += 8;
    int64_t nch = chunks; memcpy(h, &nch, 8); h += 8;
    double hd[5] = {tol, step, az0, dr, s}; memcpy(h, hd, 40); h += 40;
    int64_t mode64 = mode, opt64 = options; memcpy(h, &mode64, 8); h += 8; memcpy(h, &opt64, 8); h += 8;
    memcpy(h, &L, 4); h += 4;
    memcpy(h, &near_flag, 4);
    double t5 = now_ms();
    if (timing) {
        timing[0] = t5 - t0; timing[1] = (double)misses; timing[2] = sqrt(worst);
        timing[3] = (double)table_bytes; timing[4] = (double)rans_bytes; timing[5] = (double)raw_bytes;
        timing[6] = t1 - t0; timing[7] = t2 - t1; timing[8] = t3 - t2; timing[9] = t4 - t3;
        // The bits of every field: the ideal code length of its symbols under the tables, plus its raw bits.
        for (int c = 0; c < NUM_CTX; c++)
            for (int sy = 0; sy < ALPHABET; sy++)
                if (count[c][sy]) fbits[field_of(c)] += count[c][sy] * (SCALE_BITS - log2((double)freq[c][sy]) +
                                                                       (c >= CTX_EMPTY && c < CTX_JUMP ? 0 : extra_bits(sy)));
        for (int f = 0; f < 7; f++) timing[10 + f] = fbits[f];
    }
    return pos;
}

// ---------------------------------------------------------------------------------------------------------------------
// Decoder.
// ---------------------------------------------------------------------------------------------------------------------
typedef uint32_t Slot;     // The frequency (bits 0-12), the start (bits 13-24) and the symbol (bits 25-31).

// One chunk of points. Returns 0, or -8 where the payload is damaged (a word or a raw bit beyond the chunk, a laser
// outside the tables, an intensity level outside the quantizer).
static int chunk_decode(const uint8_t *data, int64_t nw, int64_t nraw, int64_t begin, int64_t m, const Slot *slot,
                        const Lasers *ls, const FiringLut *lut, double step, double dr, double s, int lshift, int levels,
                        const float *level_value, int near_flag, int mode, int options, int64_t q0, int64_t qs,
                        float *pts, int32_t *firing_out) {
    int bad = 0;
    int lshift16 = lshift >> 8; lshift &= 255;
    RangeImage im; image_init(&im, ls->L, step, mode ? 8192 : 0);
    Firing fr; memset(&fr, 0, sizeof(fr)); fr.count = -1;
    double fdev = 0;          // Mode 1: the angular deviation along the turn of the previous point of the firing.
    int plev = 0;             // The level of the previous point of the file.
    int64_t r10 = rnd(10 / dr), r20 = rnd(20 / dr), r40 = rnd(40 / dr);
    const uint8_t *wp = data;
    uint64_t x0, x1;
    uint32_t w[4]; memcpy(w, wp, 16);
    x0 = ((uint64_t)w[0] << 32) | w[1]; x1 = ((uint64_t)w[2] << 32) | w[3];
    int64_t wi = 4;
    BitR br = {data + 4 * nw, 0, nraw, 0, 0};
    int64_t k = 0;
#define DECODE(ctx, out_sym) do { \
        uint64_t *xp_ = (k & 1) ? &x1 : &x0; uint64_t x_ = *xp_; \
        uint32_t m_ = (uint32_t)(x_ & (M - 1)); Slot sl_ = slot[(size_t)(ctx) * M + m_]; \
        x_ = (sl_ & 0x1fff) * (x_ >> SCALE_BITS) + m_ - ((sl_ >> 13) & 0xfff); \
        if (x_ < RANS_L) { uint32_t nw_ = 0; if (wi < nw) memcpy(&nw_, wp + 4 * wi, 4); else bad = 1; wi++; \
                           x_ = (x_ << 32) | nw_; } \
        *xp_ = x_; k++; out_sym = (int)(sl_ >> 25); } while (0)
#define VALUE(ctx, out_v) do { int s_; DECODE(ctx, s_); int e_ = extra_bits(s_); \
        if (e_ > 32) { bad = 1; e_ = 0; } \
        out_v = value_of(s_, e_ ? br_get(&br, e_) : 0); } while (0)
    static const LaserState zero;
    LaserState st[2][MAX_LASERS];
    for (int j = 0; j < MAX_LASERS; j++) { st[0][j] = zero; st[1][j] = zero; }
    int prev_laser = 0, succ[MAX_LASERS], hit = 1, L = ls->L > 0 ? ls->L : 1;
    for (int j = 0; j < MAX_LASERS; j++) succ[j] = (j + 1) % L;
    int near_prev[MAX_LASERS] = {0};
    enum { BLK = 256 };
    double CF[BLK], SF[BLK];
    for (int64_t b0 = begin; b0 < begin + m && !bad; b0 += BLK) {
        int nbk = (int)(begin + m - b0 < BLK ? begin + m - b0 : BLK);
        float *pb = pts + 5 * b0;
        for (int t = 0; t < nbk; t++) {
            uint64_t v;
            const LaserState *se_ = &st[0][succ[prev_laser]];
            int head;
            DECODE(CTX_HEAD + hit + 2 * (se_->ra != 0) + 4 * (se_->rb != 0), head);
            int64_t vl = 0;
            if (head & 1) { VALUE(CTX_LASER + hit, v); vl = unzigzag(v + 1); }
            int64_t j64 = succ[prev_laser] + vl;
            if (j64 < 0 || j64 >= L || bad) { bad = 1; break; }
            int j = (int)j64;
            hit = vl == 0; succ[prev_laser] = j; prev_laser = j;
            int is_near = 0;
            if (near_flag) { DECODE(CTX_EMPTY + near_prev[j], is_near); near_prev[j] = is_near; }
            LaserState *sj = &st[is_near][j];
            int64_t f, jump;
            if (mode) {
                if (fr.count < 0 || firing_has(&fr, j)) {
                    memset(fr.set, 0, sizeof(fr.set)); fr.count++; fdev = 0;
                    int64_t pq = firing_pred(&fr);
                    VALUE(firing_ctx(&fr), v);
                    firing_set(&fr, pq + unzigzag(v));
                }
                fr.set[j >> 6] |= 1ull << (j & 63);
                f = fr.count;
                jump = sj->seen ? f - sj->f : f;
                CF[t] = fr.c; SF[t] = fr.s;
            } else {
                VALUE(jump_ctx(sj), v);
                jump = unzigzag(v) + sj->jump;
                f = sj->seen ? sj->f + jump : jump;
                int64_t idx = f < lut->lo ? 0 : (f > lut->hi ? lut->hi - lut->lo : f - lut->lo);
                CF[t] = lut->c[idx]; SF[t] = lut->s[idx];
            }
            int rctx;
            int64_t pr = is_near ? sj->qr : predict_range(ls, &im, j, f, sj, &rctx, options & 1);
            if (is_near) rctx = 7;
            VALUE(CTX_RANGE + rctx, v);
            int64_t rr = unzigzag(v), qr = pr + rr;
            if (!is_near) image_put(&im, j, f, qr);
            double ratio = ratio_of(sj, qr), inv_qr = qr > 0 ? 1.0 / (double)qr : 0.0;
            int64_t ra = 0;
            if (head & 2) { VALUE(CTX_A + clsc(sj->ra, 5), v); ra = unzigzag(v + 1); }
            int64_t pa = (mode && ratio > 0) ? rnd((double)sj->qa * ratio + fdev * (double)qr) : predict_t(sj->qa, ratio);
            int64_t qa = ra + pa;
            if (mode && ratio > 0) fdev = ((double)qa - (double)sj->qa * ratio) * inv_qr;
            int64_t rb = 0;
            if (head & 4) { VALUE(CTX_B + clsc(sj->rb, 5), v); rb = unzigzag(v + 1); }
            int64_t qb = rb + predict_t(sj->qb, ratio);
            {
                double u[3], ta[3], tb[3];
                basis_cs(ls, j, CF[t], SF[t], u, ta, tb);
                point_of(ls, j, u, ta, tb, qr, qa, qb, dr, s, pb + 5 * t);
            }
            sj->f = f; sj->qr = qr; sj->qa = qa; sj->qb = qb; sj->jump = jump; sj->inv = inv_qr;
            sj->rr = rr; sj->ra = ra; sj->rb = rb; sj->seen = 1;
            LaserState *si = &st[0][j];
            int second = mode ? lclass(plev, lshift, 3) : (is_near ? 0 : (qr < r10 ? 0 : qr < r20 ? 1 : qr < r40 ? 2 : 3));
            VALUE(CTX_INT + 4 * lclass(si->lev, lshift16, 15) + second, v);
            if (v >= (uint64_t)levels) { bad = 1; break; }
            int lev = (int)v;
            if (firing_out) firing_out[b0 + t] = firing_out_of(mode, f, fr.q, q0, qs);
            plev = lev;
            pb[5 * t + 3] = level_value[lev];
            pb[5 * t + 4] = (float)j;
            si->lev = lev;
        }
    }
#undef VALUE
#undef DECODE
    free(im.q);
    return bad || wi > nw ? -8 : 0;
}

// The number of points of a payload, or -1 if it is not a payload of this coder.
SF_API int64_t sf_count(const uint8_t *in, int64_t len) {
    if (len < HEADER || memcmp(in, "SF1", 3) != 0 || in[3] != 1) return -1;
    int64_t n; memcpy(&n, in + 4, 8);
    return n < 0 ? -1 : n;
}

// Decodes a payload of sf_encode() into pts (<n, 5>: x, y, z, intensity, laser) and, if not NULL, the firing of every
// point into firing_out. Returns n, or a negative error: -1 not a payload of this coder or not of these lasers, -6 an
// intensity quantizer that the configuration does not have, -8 a damaged payload.
SF_API int64_t sf_decode(const uint8_t *in, int64_t len, int32_t L_expected, const double *elev, const double *offset,
                         const double *origin, const double *wave, const int32_t *nb, const float *level_value_all,
                         const int32_t *levels_all, const int32_t *ctx_levels_all, int32_t num_quant, int32_t threads, float *pts,
                         int32_t *firing_out, double *timing) {
    double t0 = now_ms();
    int64_t n = sf_count(in, len);
    if (n < 0) return -1;
    const uint8_t *h = in + 4;
    int64_t chunks; memcpy(&chunks, h + 8, 8); h += 16;
    double hd[5]; memcpy(hd, h, 40); h += 40;
    double step = hd[1], az0 = hd[2], dr = hd[3], s = hd[4];
    int64_t mode, options; memcpy(&mode, h, 8); memcpy(&options, h + 8, 8); h += 16;
    int32_t L, near_flag; memcpy(&L, h, 4); h += 4; memcpy(&near_flag, h, 4);
    if (L != L_expected || L < 1 || L > MAX_LASERS || chunks < 1 || chunks > MAX_CHUNKS || (mode != 0 && mode != 1)
        || (options & 0xfe) || (near_flag != 0 && near_flag != 1) || !(step >= MIN_STEP && step < 1) || !(dr > 0) || !(s > 0)
        || !isfinite(az0) || len < HEADER + 2 * (int64_t)L) return -8;
    int64_t quant = options >> 8;
    if (quant < 0 || quant >= num_quant) return -6;
    const float *level_value = level_value_all;
    for (int t = 0; t < quant; t++) level_value += levels_all[t];
    int levels = levels_all[quant];
    // The classes of the levels for the contexts come from the levels below the exact intensity (ctx_levels_all): the
    // exact levels above them share the top class.
    int ctx_levels = ctx_levels_all[quant] < 1 ? 1 : ctx_levels_all[quant];
    int lshift = ctx_levels > 4 ? bitlen((uint64_t)ctx_levels - 1) - 2 : 0;     // A level to its class (0-3).
    int lshift16 = ctx_levels > 16 ? bitlen((uint64_t)ctx_levels - 1) - 4 : 0;  // A level to its class (0-15).
    int16_t delta[MAX_LASERS];
    memcpy(delta, in + HEADER, 2 * (size_t)L);
    int64_t pos = HEADER + 2 * L;
    // The tables: every context has no symbol or frequencies that sum to M.
    Slot *slot = (Slot *)calloc((size_t)NUM_CTX * M, sizeof(Slot));
    if (!slot) return -2;
    for (int c = 0; c < NUM_CTX; c++) {
        if (pos + 12 > len) { free(slot); return -8; }
        const uint8_t *mask = in + pos; pos += 12;
        uint32_t acc = 0;
        for (int sy = 0; sy < ALPHABET; sy++) {
            if (!(mask[sy >> 3] & (1 << (sy & 7)))) continue;
            if (pos + 2 > len) { free(slot); return -8; }
            uint16_t f; memcpy(&f, in + pos, 2); pos += 2;
            if (f == 0 || acc + f > M) { free(slot); return -8; }
            Slot v = (Slot)f | ((Slot)acc << 13) | ((Slot)sy << 25);
            for (uint32_t q = 0; q < f; q++) slot[(size_t)c * M + acc + q] = v;
            acc += f;
        }
        if (acc != 0 && acc != M) { free(slot); return -8; }
    }
    int64_t dir[MAX_CHUNKS][3], start[MAX_CHUNKS], begin[MAX_CHUNKS];
    if (pos + 24 * chunks > len) { free(slot); return -8; }
    memcpy(dir, in + pos, 24 * (size_t)chunks); pos += 24 * chunks;
    int64_t b = 0;
    for (int c = 0; c < chunks; c++) {
        if (dir[c][0] < 0 || dir[c][1] < 4 || dir[c][2] < 0 || dir[c][1] > len || dir[c][2] > len
            || pos + 4 * dir[c][1] + dir[c][2] > len) { free(slot); return -8; }
        start[c] = pos; begin[c] = b; pos += 4 * dir[c][1] + dir[c][2]; b += dir[c][0];
    }
    if (b != n) { free(slot); return -8; }
    Lasers ls; lasers_of(&ls, L, elev, delta, offset, origin, wave);
    lasers_neighbours(&ls, nb, mode ? 0.0 : step);
    FiringLut lut; lut_build(&lut, az0, step);
    int64_t q0 = rnd(az0 / ANGLE_RES), qs = rnd(step / ANGLE_RES);
    if (qs < 1) qs = 1;
    if (threads < 1) threads = 1;
    int err = 0, c;
    #pragma omp parallel for num_threads(threads) schedule(static, 1) reduction(|:err)
    for (c = 0; c < (int)chunks; c++)
        err |= chunk_decode(in + start[c], dir[c][1], dir[c][2], begin[c], dir[c][0], slot, &ls, &lut, step, dr, s,
                            lshift | (lshift16 << 8), levels, level_value, near_flag, (int)mode, (int)options, q0, qs,
                            pts, firing_out);
    free(slot);
    lut_free(&lut);
    if (timing) timing[0] = now_ms() - t0;
    return err ? -8 : n;
}
