// driver_common.cuh -- shared code of the PP26 HW4 drivers and checker.
//   * case file parser
//   * Philox4x32-10 data generator (bit-reproducible)
//   * FP64 reference kernels and error checks
//   * timing helpers, workspace sampler, output dump I/O
// This file is part of the official driver. Do not modify it; the judge uses its own copy.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <cerrno>
#include <cstdarg>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <unistd.h>
#include "pp_gemm.h"
#include "pp_attn.h"

namespace ppd {

// ============================================================================
// Errors
// ============================================================================
static std::string g_case_name = "?";

[[noreturn]] static void fail_case(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void fail_case(const char *fmt, ...) {
    char buf[1024];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    fprintf(stderr, "invalid case: %s\n", buf);
    printf("RESULT case=%s status=IE reason=\"invalid case: %s\"\n", g_case_name.c_str(), buf);
    fflush(stdout);
    exit(3);
}

// A CUDA error while running the student's code is a runtime error.
[[noreturn]] static void fail_runtime(const char *what, const char *detail) {
    fprintf(stderr, "runtime error: %s: %s\n", what, detail);
    printf("RESULT case=%s status=RE reason=\"%s: %s\"\n", g_case_name.c_str(), what, detail);
    fflush(stdout);
    _exit(2);
}

#define PPD_CK(x)                                                                            \
    do {                                                                                     \
        cudaError_t e_ = (x);                                                                \
        if (e_ != cudaSuccess) ::ppd::fail_runtime(#x, cudaGetErrorString(e_));              \
    } while (0)

// ============================================================================
// Case file
// ============================================================================
struct KV {
    std::map<std::string, std::string> m;
    bool has(const std::string &k) const { return m.count(k) != 0; }
    const std::string &get(const std::string &k) const {
        auto it = m.find(k);
        if (it == m.end()) fail_case("missing key '%s'", k.c_str());
        return it->second;
    }
};

static std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

static KV read_case_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) fail_case("cannot open '%s': %s", path, strerror(errno));
    KV kv;
    char line[4096];
    int lineno = 0;
    while (fgets(line, sizeof line, f)) {
        lineno++;
        std::string s = trim(line);
        if (s.empty() || s[0] == '#') continue;
        size_t eq = s.find('=');
        if (eq == std::string::npos) fail_case("line %d: expected key=value", lineno);
        std::string k = trim(s.substr(0, eq)), v = trim(s.substr(eq + 1));
        if (k.empty() || v.empty()) fail_case("line %d: empty key or value", lineno);
        if (kv.m.count(k)) fail_case("line %d: duplicate key '%s'", lineno, k.c_str());
        kv.m[k] = v;
    }
    fclose(f);
    return kv;
}

static void check_keys(const KV &kv, const std::set<std::string> &allowed) {
    for (auto &p : kv.m)
        if (!allowed.count(p.first)) fail_case("unknown key '%s'", p.first.c_str());
}

static int64_t parse_int(const KV &kv, const std::string &k) {
    const std::string &v = kv.get(k);
    char *end; errno = 0;
    long long x = strtoll(v.c_str(), &end, 10);
    if (errno || *end) fail_case("key '%s': '%s' is not an integer", k.c_str(), v.c_str());
    return x;
}
static double parse_double(const KV &kv, const std::string &k) {
    const std::string &v = kv.get(k);
    char *end; errno = 0;
    double x = strtod(v.c_str(), &end);
    if (errno || *end || !std::isfinite(x)) fail_case("key '%s': '%s' is not a finite number", k.c_str(), v.c_str());
    return x;
}
static uint64_t parse_seed(const KV &kv) {
    const std::string &v = kv.get("seed");
    char *end; errno = 0;
    unsigned long long x = strtoull(v.c_str(), &end, 0);
    if (errno || *end || v[0] == '-') fail_case("seed '%s' is not a non-negative integer", v.c_str());
    return x;
}
static pp_dtype_t parse_dtype(const std::string &v) {
    if (v == "fp16") return PP_FP16;
    if (v == "bf16") return PP_BF16;
    if (v == "fp32") return PP_FP32;
    if (v == "fp64") return PP_FP64;
    fail_case("unknown data type '%s' (fp16, bf16, fp32, fp64)", v.c_str());
}
static const char *dtype_name(pp_dtype_t t) {
    switch (t) { case PP_FP16: return "fp16"; case PP_BF16: return "bf16"; case PP_FP32: return "fp32"; default: return "fp64"; }
}
static size_t dtype_size(pp_dtype_t t) {
    switch (t) { case PP_FP16: case PP_BF16: return 2; case PP_FP32: return 4; default: return 8; }
}
static pp_op_t parse_op(const std::string &v) {
    if (v == "N") return PP_OP_N;
    if (v == "T") return PP_OP_T;
    fail_case("unknown op '%s' (N or T)", v.c_str());
}

// ============================================================================
// Distributions
// ============================================================================
enum { D_NONE = 0, D_UNIFORM, D_NORMAL, D_INT, D_LOGRANGE, D_CONST };
enum { MOD_NONE = 0, MOD_OUTER, MOD_INNER };

struct Dist {
    int kind = D_NONE;
    double p0 = 0, p1 = 0;   // uniform: a, b-a | normal: mu, sigma | int: a, n=b-a+1 | logrange: r | const: v
    double hi = 0;           // int: b (for clamping)
    int mod = MOD_NONE;
    int r = 0;               // outer/inner exponent range
    char text[96] = {0};
    double max_abs() const { // bound on |value| (normal: Box-Muller output is bounded by 8.58 sigma)
        double b = 0;
        switch (kind) {
        case D_UNIFORM: b = std::max(std::fabs(p0), std::fabs(p0 + p1)); break;
        case D_NORMAL:  b = std::fabs(p0) + 8.6 * std::fabs(p1); break;
        case D_INT:     b = std::max(std::fabs(p0), std::fabs(hi)); break;
        case D_LOGRANGE: b = std::exp2(p0); break;
        case D_CONST:   b = std::fabs(p0); break;
        }
        return mod ? std::ldexp(b, r) : b;
    }
};

struct DistParser {
    std::string s; size_t pos = 0;
    [[noreturn]] void err(const char *what) { fail_case("distribution '%s': %s", s.c_str(), what); }
    void expect(char c) { if (pos >= s.size() || s[pos] != c) err("syntax error"); pos++; }
    std::string ident() {
        size_t st = pos;
        while (pos < s.size() && isalpha((unsigned char)s[pos])) pos++;
        if (st == pos) err("expected a name");
        return s.substr(st, pos - st);
    }
    double number() {
        const char *b = s.c_str() + pos; char *e;
        double x = strtod(b, &e);
        if (e == b || !std::isfinite(x)) err("expected a number");
        pos += e - b;
        return x;
    }
    Dist base(const std::string &name) {
        Dist d;
        if (name == "uniform") {
            double a = number(); expect(','); double b = number();
            if (!(a < b)) err("uniform(a,b) needs a < b");
            d.kind = D_UNIFORM; d.p0 = a; d.p1 = b - a;
        } else if (name == "normal") {
            double mu = number(); expect(','); double sg = number();
            if (!(sg > 0)) err("normal(mu,sigma) needs sigma > 0");
            d.kind = D_NORMAL; d.p0 = mu; d.p1 = sg;
        } else if (name == "int") {
            double a = number(); expect(','); double b = number();
            if (a != std::floor(a) || b != std::floor(b) || !(a <= b) || b - a + 1 > 2147483648.0) err("int(a,b) needs integers a <= b");
            d.kind = D_INT; d.p0 = a; d.p1 = b - a + 1; d.hi = b;
        } else if (name == "logrange") {
            double r = number();
            if (!(r > 0 && r <= 1000)) err("logrange(r) needs 0 < r <= 1000");
            d.kind = D_LOGRANGE; d.p0 = r;
        } else if (name == "const") {
            d.kind = D_CONST; d.p0 = number();
        } else err("unknown distribution");
        return d;
    }
    Dist parse() {
        std::string name = ident();
        if (name == "none") return Dist();
        expect('(');
        Dist d;
        if (name == "outer" || name == "inner") {
            std::string bn = ident();
            if (bn == "outer" || bn == "inner" || bn == "none") err("outer/inner need a plain base distribution");
            expect('(');
            d = base(bn);
            expect(')'); expect(',');
            double r = number();
            if (r != std::floor(r) || r < 0 || r > 1000) err("outer/inner range must be an integer in [0, 1000]");
            d.mod = name == "outer" ? MOD_OUTER : MOD_INNER;
            d.r = (int)r;
        } else {
            d = base(name);
        }
        expect(')');
        return d;
    }
};

static Dist parse_dist(const std::string &text) {
    DistParser p;
    for (char c : text) if (!isspace((unsigned char)c)) p.s += c;
    Dist d = p.parse();
    if (p.pos != p.s.size()) p.err("trailing characters");
    snprintf(d.text, sizeof d.text, "%s", text.c_str());
    return d;
}

// ============================================================================
// Philox4x32-10
//   key     = (seed low 32 bits, seed high 32 bits)
//   counter = (index low, index high, stream, set_id)
//   stream  = matrix_id (A=0 B=1 C=2 Q=3 K=4 V=5) for element values,
//             16 + matrix_id for outer() exponents, 32 for inner() exponents
//   index   = linear storage index of the element (values),
//             or the logical row/column/k index (exponents; high word = batch)
// ============================================================================
struct u32x4 { uint32_t x, y, z, w; };

__host__ __device__ inline u32x4 philox4x32_10(u32x4 c, uint32_t k0, uint32_t k1) {
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; r++) {
        if (r) { k0 += W0; k1 += W1; }
        uint64_t p0 = (uint64_t)M0 * c.x, p1 = (uint64_t)M1 * c.z;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c = u32x4{hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0};
    }
    return c;
}

// 53-bit uniform in [0, 1); exact.
__host__ __device__ inline double u01(uint32_t a, uint32_t b) {
    return (double)(((uint64_t)(a >> 5) << 26) | (b >> 6)) * (1.0 / 9007199254740992.0);
}

struct GenKey { uint32_t k0, k1, set; };

// All arithmetic uses explicit round-to-nearest intrinsics so that compiler flags
// (contraction, fast-math) cannot change the generated data.
__device__ inline double dist_base(const Dist &d, uint64_t idx, uint32_t stream, const GenKey &g) {
    switch (d.kind) {
    case D_CONST: return d.p0;
    case D_NONE: return 0.0;
    default: break;
    }
    u32x4 r = philox4x32_10(u32x4{(uint32_t)idx, (uint32_t)(idx >> 32), stream, g.set}, g.k0, g.k1);
    double u = u01(r.x, r.y);
    switch (d.kind) {
    case D_UNIFORM: return __dadd_rn(d.p0, __dmul_rn(d.p1, u));
    case D_NORMAL: {
        double u2 = u01(r.z, r.w);
        double rad = __dsqrt_rn(__dmul_rn(-2.0, log(__dadd_rn(1.0, -u))));
        return __dadd_rn(d.p0, __dmul_rn(d.p1, __dmul_rn(rad, cospi(__dmul_rn(2.0, u2)))));
    }
    case D_INT: return fmin(__dadd_rn(d.p0, floor(__dmul_rn(d.p1, u))), d.hi);
    case D_LOGRANGE: {
        double e = __dadd_rn(-d.p0, __dmul_rn(__dmul_rn(2.0, d.p0), u));
        double v = exp2(e);
        return (r.w & 1u) ? -v : v;
    }
    }
    return 0.0;
}

__device__ inline int dist_exponent(const Dist &d, uint64_t l, uint32_t batch, uint32_t stream, const GenKey &g) {
    u32x4 r = philox4x32_10(u32x4{(uint32_t)l, batch, stream, g.set}, g.k0, g.k1);
    double u = u01(r.x, r.y);
    int e = -d.r + (int)floor(__dmul_rn((double)(2 * d.r + 1), u));
    return e > d.r ? d.r : e;
}

// ---------- storage type helpers ----------
template <class T> __host__ __device__ inline double to_d(T x);
template <> __host__ __device__ inline double to_d<__half>(__half x) { return (double)__half2float(x); }
template <> __host__ __device__ inline double to_d<__nv_bfloat16>(__nv_bfloat16 x) { return (double)__bfloat162float(x); }
template <> __host__ __device__ inline double to_d<float>(float x) { return (double)x; }
template <> __host__ __device__ inline double to_d<double>(double x) { return x; }

template <class T> __device__ inline T from_d(double x);
template <> __device__ inline __half from_d<__half>(double x) { return __double2half(x); }
template <> __device__ inline __nv_bfloat16 from_d<__nv_bfloat16>(double x) { return __double2bfloat16(x); }
template <> __device__ inline float from_d<float>(double x) { return __double2float_rn(x); }
template <> __device__ inline double from_d<double>(double x) { return x; }

// Bit patterns. Padding, guard regions and unwritten outputs hold a NaN with a
// distinctive payload, so that a NaN produced by arithmetic can be told apart.
template <class T> struct Bits;
template <> struct Bits<__half> { typedef uint16_t U; static constexpr U nan = 0x7E5Au, sign = 0x8000u; };
template <> struct Bits<__nv_bfloat16> { typedef uint16_t U; static constexpr U nan = 0x7FD5u, sign = 0x8000u; };
template <> struct Bits<float> { typedef uint32_t U; static constexpr U nan = 0x7FD5A5A5u, sign = 0x80000000u; };
template <> struct Bits<double> { typedef uint64_t U; static constexpr U nan = 0x7FFDA5A5A5A5A5A5ull, sign = 0x8000000000000000ull; };

template <class T> __device__ inline bool is_finite_t(T x) { return isfinite(to_d<T>(x)); }

// ============================================================================
// Matrix geometry. A buffer holds `batch` matrices of rows x cols (row-major,
// leading dimension ld), matrix b starting at b*stride, followed by `guard`
// extra elements. Everything that is not a logical element is padding.
// ============================================================================
struct Geo {
    int64_t rows, cols, ld, stride;
    int batch;
    int64_t guard;
    __host__ __device__ int64_t total() const { return (int64_t)(batch - 1) * stride + rows * ld + guard; }
    __host__ __device__ int64_t logical() const { return (int64_t)batch * rows * cols; }
};

__device__ inline bool geo_locate(const Geo &g, int64_t idx, int &b, int64_t &row, int64_t &col) {
    int64_t span = (int64_t)(g.batch - 1) * g.stride + g.rows * g.ld;
    if (idx >= span) return false;
    int64_t bb = g.batch > 1 ? idx / g.stride : 0;
    if (bb >= g.batch) bb = g.batch - 1;
    int64_t local = idx - bb * g.stride;
    if (local >= g.rows * g.ld) return false;
    row = local / g.ld;
    col = local - row * g.ld;
    if (col >= g.cols) return false;
    b = (int)bb;
    return true;
}

// Role of a matrix: decides the Philox stream and how outer()/inner() map
// storage (row, col) to the logical index of op(X).
struct GenSpec {
    Geo geo;
    Dist dist;
    uint32_t matrix_id;
    int role;   // 0: op(A) [i,k]  1: op(B) [k,j]  2: plain (C, Q, K, V)
    int trans;  // op == T
};

__device__ inline double gen_value(const GenSpec &s, const GenKey &g, int64_t idx, int b, int64_t row, int64_t col) {
    double v = dist_base(s.dist, (uint64_t)idx, s.matrix_id, g);
    if (s.dist.mod != MOD_NONE) {
        // logical coordinates of op(X)
        int64_t i_or_k_first = s.trans ? col : row, second = s.trans ? row : col;
        int64_t l;
        uint32_t stream;
        if (s.dist.mod == MOD_OUTER) {
            l = s.role == 0 ? i_or_k_first : second;   // op(A) row i | op(B) column j
            stream = 16 + s.matrix_id;
        } else {
            l = s.role == 0 ? second : i_or_k_first;   // op(A) column k | op(B) row k
            stream = 32;
        }
        v = ldexp(v, dist_exponent(s.dist, (uint64_t)l, (uint32_t)b, stream, g));
    }
    return v;
}

template <class T>
__global__ void k_generate(T *p, GenSpec s, GenKey g) {
    typedef typename Bits<T>::U U;
    int64_t n = s.geo.total();
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int b; int64_t row, col;
        if (s.dist.kind == D_NONE || !geo_locate(s.geo, idx, b, row, col)) {
            U u = Bits<T>::nan;
            memcpy(&p[idx], &u, sizeof(U));
        } else {
            p[idx] = from_d<T>(gen_value(s, g, idx, b, row, col));
        }
    }
}

template <class T>
__global__ void k_negate(T *p, Geo geo) {
    typedef typename Bits<T>::U U;
    int64_t n = geo.total();
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int b; int64_t row, col;
        if (geo_locate(geo, idx, b, row, col)) {
            U u; memcpy(&u, &p[idx], sizeof(U));
            u ^= Bits<T>::sign;
            memcpy(&p[idx], &u, sizeof(U));
        }
    }
}

// counts[0]: non-finite logical elements, counts[1]: subnormal logical elements
template <class T>
__global__ void k_scan_values(const T *p, Geo geo, unsigned long long *counts) {
    int64_t n = geo.total();
    unsigned long long bad = 0, sub = 0;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int b; int64_t row, col;
        if (geo_locate(geo, idx, b, row, col)) {
            double v = to_d<T>(p[idx]);
            if (!isfinite(v)) bad++;
            else if (v != 0.0) {
                double mn = sizeof(T) == 8 ? 2.2250738585072014e-308 : sizeof(T) == 4 ? 1.1754943508222875e-38
                          : (Bits<T>::nan == Bits<__half>::nan ? 6.103515625e-05 : 1.1754943508222875e-38);
                if (fabs(v) < mn) sub++;
            }
        }
    }
    if (bad) atomicAdd(&counts[0], bad);
    if (sub) atomicAdd(&counts[1], sub);
}

// padding / guard check: every non-logical element must still hold the NaN payload.
// out[0] = count of modified elements, out[1] = smallest modified index
template <class T>
__global__ void k_check_padding(const T *p, Geo geo, unsigned long long *out) {
    typedef typename Bits<T>::U U;
    int64_t n = geo.total();
    unsigned long long cnt = 0, first = ~0ull;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int b; int64_t row, col;
        if (!geo_locate(geo, idx, b, row, col)) {
            U u; memcpy(&u, &p[idx], sizeof(U));
            if (u != Bits<T>::nan) { cnt++; if ((unsigned long long)idx < first) first = idx; }
        }
    }
    if (cnt) { atomicAdd(&out[0], cnt); atomicMin(&out[1], first); }
}

static int grid_for(int64_t n, int threads = 256) {
    int64_t b = (n + threads - 1) / threads;
    return (int)std::max<int64_t>(1, std::min<int64_t>(b, 170 * 32));
}

#define PPD_DISPATCH(dt, T, ...)                                    \
    switch (dt) {                                                   \
    case PP_FP16: { typedef __half T; __VA_ARGS__; } break;         \
    case PP_BF16: { typedef __nv_bfloat16 T; __VA_ARGS__; } break;  \
    case PP_FP32: { typedef float T; __VA_ARGS__; } break;          \
    case PP_FP64: { typedef double T; __VA_ARGS__; } break;         \
    }

static void generate(void *p, pp_dtype_t dt, const GenSpec &s, uint64_t seed, uint32_t set, cudaStream_t st = 0) {
    GenKey g{(uint32_t)seed, (uint32_t)(seed >> 32), set};
    int grid = grid_for(s.geo.total());
    PPD_DISPATCH(dt, T, k_generate<T><<<grid, 256, 0, st>>>((T *)p, s, g));
    PPD_CK(cudaGetLastError());
}
static void negate(void *p, pp_dtype_t dt, const Geo &geo, cudaStream_t st = 0) {
    int grid = grid_for(geo.total());
    PPD_DISPATCH(dt, T, k_negate<T><<<grid, 256, 0, st>>>((T *)p, geo));
    PPD_CK(cudaGetLastError());
}

struct ScanCounts { unsigned long long nonfinite, subnormal; };
static ScanCounts scan_values(const void *p, pp_dtype_t dt, const Geo &geo, unsigned long long *dcounts) {
    PPD_CK(cudaMemset(dcounts, 0, 2 * sizeof(unsigned long long)));
    int grid = grid_for(geo.total());
    PPD_DISPATCH(dt, T, k_scan_values<T><<<grid, 256>>>((const T *)p, geo, dcounts));
    ScanCounts c;
    PPD_CK(cudaMemcpy(&c, dcounts, sizeof c, cudaMemcpyDeviceToHost));
    return c;
}
struct PadResult { unsigned long long count, first; };
static PadResult check_padding(const void *p, pp_dtype_t dt, const Geo &geo, unsigned long long *dbuf) {
    unsigned long long init[2] = {0, ~0ull};
    PPD_CK(cudaMemcpy(dbuf, init, sizeof init, cudaMemcpyHostToDevice));
    int grid = grid_for(geo.total());
    PPD_DISPATCH(dt, T, k_check_padding<T><<<grid, 256>>>((const T *)p, geo, dbuf));
    PadResult r;
    PPD_CK(cudaMemcpy(&r, dbuf, sizeof r, cudaMemcpyDeviceToHost));
    return r;
}

// ============================================================================
// Error reduction helpers
// ============================================================================
struct ErrPart { double err; long long idx; unsigned long long nonfinite; };

__device__ inline void err_block_reduce(double e, long long idx, unsigned long long nf, ErrPart *out) {
    __shared__ double se[256];
    __shared__ long long si[256];
    __shared__ unsigned long long sn[256];
    int t = threadIdx.x;
    se[t] = e; si[t] = idx; sn[t] = nf;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            if (se[t + s] > se[t] || (se[t + s] == se[t] && si[t + s] >= 0 && (si[t] < 0 || si[t + s] < si[t]))) {
                se[t] = se[t + s]; si[t] = si[t + s];
            }
            sn[t] += sn[t + s];
        }
        __syncthreads();
    }
    if (t == 0) { out[blockIdx.x].err = se[0]; out[blockIdx.x].idx = si[0]; out[blockIdx.x].nonfinite = sn[0]; }
}

struct ErrResult { double err; long long idx; unsigned long long nonfinite; };
static ErrResult reduce_err_parts(const ErrPart *d, int n) {
    std::vector<ErrPart> h(n);
    PPD_CK(cudaMemcpy(h.data(), d, n * sizeof(ErrPart), cudaMemcpyDeviceToHost));
    ErrResult r{-1.0, -1, 0};
    for (auto &p : h) {
        r.nonfinite += p.nonfinite;
        if (p.err > r.err || (p.err == r.err && p.idx >= 0 && (r.idx < 0 || p.idx < r.idx))) { r.err = p.err; r.idx = p.idx; }
    }
    return r;
}
static const int kErrBlocks = 2048;

// ============================================================================
// GEMM case
// ============================================================================
struct GemmCase {
    std::string name, category;
    pp_gemm_desc d;
    Dist distA, distB, distC;
    uint64_t seed;
    double time_limit_ms;
    Geo gA, gB, gC;
};

static const int64_t kGuardBytes = 4096;

static GemmCase parse_gemm_case(const KV &kv, const std::string &name) {
    check_keys(kv, {"kind", "M", "N", "K", "opA", "opB", "typeAB", "typeC", "lda", "ldb", "ldc", "batch",
                    "strideA", "strideB", "strideC", "alpha", "beta", "tol", "distA", "distB", "distC",
                    "seed", "time_limit_ms", "category"});
    if (kv.get("kind") != "gemm") fail_case("kind must be 'gemm' for this program");
    GemmCase c;
    c.name = name;
    c.category = kv.has("category") ? kv.get("category") : "";
    pp_gemm_desc &d = c.d;
    memset(&d, 0, sizeof d);
    int64_t M = parse_int(kv, "M"), N = parse_int(kv, "N"), K = parse_int(kv, "K");
    if (M < 1 || N < 1 || K < 1 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) fail_case("M, N, K must be positive 32-bit integers");
    d.M = (int)M; d.N = (int)N; d.K = (int)K;
    d.opA = kv.has("opA") ? parse_op(kv.get("opA")) : PP_OP_N;
    d.opB = kv.has("opB") ? parse_op(kv.get("opB")) : PP_OP_N;
    d.typeAB = parse_dtype(kv.get("typeAB"));
    d.typeC = parse_dtype(kv.get("typeC"));
    bool ok = (d.typeAB == PP_FP16 && (d.typeC == PP_FP16 || d.typeC == PP_FP32)) ||
              (d.typeAB == PP_BF16 && (d.typeC == PP_BF16 || d.typeC == PP_FP32)) ||
              (d.typeAB == PP_FP32 && d.typeC == PP_FP32) || (d.typeAB == PP_FP64 && d.typeC == PP_FP64);
    if (!ok) fail_case("unsupported type combination %s -> %s", dtype_name(d.typeAB), dtype_name(d.typeC));
    int64_t rowsA = d.opA == PP_OP_N ? M : K, colsA = d.opA == PP_OP_N ? K : M;
    int64_t rowsB = d.opB == PP_OP_N ? K : N, colsB = d.opB == PP_OP_N ? N : K;
    d.lda = kv.has("lda") ? parse_int(kv, "lda") : colsA;
    d.ldb = kv.has("ldb") ? parse_int(kv, "ldb") : colsB;
    d.ldc = kv.has("ldc") ? parse_int(kv, "ldc") : N;
    if (d.lda < colsA) fail_case("lda=%lld is smaller than %lld", (long long)d.lda, (long long)colsA);
    if (d.ldb < colsB) fail_case("ldb=%lld is smaller than %lld", (long long)d.ldb, (long long)colsB);
    if (d.ldc < N) fail_case("ldc=%lld is smaller than N=%lld", (long long)d.ldc, (long long)N);
    int64_t batch = kv.has("batch") ? parse_int(kv, "batch") : 1;
    if (batch < 1 || batch > 65535) fail_case("batch must be in [1, 65535]");
    d.batch = (int)batch;
    int64_t tA = rowsA * d.lda, tB = rowsB * d.ldb, tC = M * d.ldc;
    d.strideA = kv.has("strideA") ? parse_int(kv, "strideA") : 0;
    d.strideB = kv.has("strideB") ? parse_int(kv, "strideB") : 0;
    d.strideC = kv.has("strideC") ? parse_int(kv, "strideC") : 0;
    if (batch > 1) {
        if (!kv.has("strideA") || d.strideA == 0) d.strideA = tA;
        if (!kv.has("strideB") || d.strideB == 0) d.strideB = tB;
        if (!kv.has("strideC") || d.strideC == 0) d.strideC = tC;
        if (d.strideA < tA || d.strideB < tB || d.strideC < tC) fail_case("batch strides must not make matrices overlap");
    }
    d.alpha = kv.has("alpha") ? parse_double(kv, "alpha") : 1.0;
    d.beta = kv.has("beta") ? parse_double(kv, "beta") : 0.0;
    d.tol = parse_double(kv, "tol");
    if (!(d.tol > 0)) fail_case("tol must be positive");
    c.distA = parse_dist(kv.get("distA"));
    c.distB = parse_dist(kv.get("distB"));
    c.distC = parse_dist(kv.has("distC") ? kv.get("distC") : "none");
    if (c.distA.kind == D_NONE || c.distB.kind == D_NONE) fail_case("distA and distB must not be none");
    if (d.beta == 0 && c.distC.kind != D_NONE) fail_case("beta == 0 requires distC=none");
    if (d.beta != 0 && c.distC.kind == D_NONE) fail_case("beta != 0 requires distC");
    if (c.distC.mod != MOD_NONE) fail_case("distC cannot use outer() or inner()");
    c.seed = parse_seed(kv);
    c.time_limit_ms = parse_double(kv, "time_limit_ms");
    if (!(c.time_limit_ms > 0)) fail_case("time_limit_ms must be positive");
    c.gA = Geo{rowsA, colsA, d.lda, batch > 1 ? d.strideA : 0, d.batch, 0};
    c.gB = Geo{rowsB, colsB, d.ldb, batch > 1 ? d.strideB : 0, d.batch, 0};
    c.gC = Geo{M, N, d.ldc, batch > 1 ? d.strideC : 0, d.batch, kGuardBytes / (int64_t)dtype_size(d.typeC)};
    // storage range check (the generator must not produce inf)
    double maxAB = d.typeAB == PP_FP16 ? 65504.0 : d.typeAB == PP_FP32 || d.typeAB == PP_BF16 ? 3.4e38 : 1.7e308;
    double maxC = d.typeC == PP_FP16 ? 65504.0 : d.typeC == PP_FP64 ? 1.7e308 : 3.4e38;
    if (c.distA.max_abs() >= maxAB || c.distB.max_abs() >= maxAB) fail_case("distA/distB can exceed the range of %s", dtype_name(d.typeAB));
    if (c.distC.kind != D_NONE && c.distC.max_abs() >= maxC) fail_case("distC can exceed the range of %s", dtype_name(d.typeC));
    return c;
}

static void print_gemm_case(const GemmCase &c, FILE *f) {
    const pp_gemm_desc &d = c.d;
    fprintf(f, "case %s: gemm M=%d N=%d K=%d op=%c%c %s->%s lda=%lld ldb=%lld ldc=%lld batch=%d alpha=%g beta=%g tol=%g\n",
            c.name.c_str(), d.M, d.N, d.K, d.opA ? 'T' : 'N', d.opB ? 'T' : 'N', dtype_name(d.typeAB), dtype_name(d.typeC),
            (long long)d.lda, (long long)d.ldb, (long long)d.ldc, d.batch, d.alpha, d.beta, d.tol);
}

struct GemmBufs { void *A = nullptr, *B = nullptr, *C = nullptr; };

static void gemm_alloc(const GemmCase &c, GemmBufs &b) {
    PPD_CK(cudaMalloc(&b.A, c.gA.total() * dtype_size(c.d.typeAB)));
    PPD_CK(cudaMalloc(&b.B, c.gB.total() * dtype_size(c.d.typeAB)));
    PPD_CK(cudaMalloc(&b.C, c.gC.total() * dtype_size(c.d.typeC)));
}
static void gemm_free(GemmBufs &b) { cudaFree(b.A); cudaFree(b.B); cudaFree(b.C); b = GemmBufs(); }

static GenSpec spec_A(const GemmCase &c) { return GenSpec{c.gA, c.distA, 0, 0, c.d.opA == PP_OP_T}; }
static GenSpec spec_B(const GemmCase &c) { return GenSpec{c.gB, c.distB, 1, 1, c.d.opB == PP_OP_T}; }
static GenSpec spec_C(const GemmCase &c) { return GenSpec{c.gC, c.distC, 2, 2, 0}; }

// Timed run r (1..3) uses the data of set 1 with signs flipped so that a result
// cached from an earlier call is wrong:  run 1: (A, B, C0)  run 2: (-A, B, -C0)
// run 3: (A, -B, -C0). Runs 2 and 3 have the exact result -R.
// set 0 (warm-up) uses its own data and its own buffers.
static void gemm_inputs(const GemmCase &c, GemmBufs &b, uint32_t set, int run) {
    generate(b.A, c.d.typeAB, spec_A(c), c.seed, set);
    generate(b.B, c.d.typeAB, spec_B(c), c.seed, set);
    if (run == 2) negate(b.A, c.d.typeAB, c.gA);
    if (run == 3) negate(b.B, c.d.typeAB, c.gB);
    generate(b.C, c.d.typeC, spec_C(c), c.seed, set);
    if (run >= 2 && c.distC.kind != D_NONE) negate(b.C, c.d.typeC, c.gC);
}
static void gemm_reset_C(const GemmCase &c, GemmBufs &b, uint32_t set, int run) {
    generate(b.C, c.d.typeC, spec_C(c), c.seed, set);
    if (run >= 2 && c.distC.kind != D_NONE) negate(b.C, c.d.typeC, c.gC);
}

// ---------------------------------------------------------------------------
// Trusted FP64 GEMM reference. Every output is accumulated in FP64 with FMA,
// K is split into chunks of 256 that are summed separately and then added in
// order. For small M*N the chunks are spread over several blocks (deterministic
// order, same chunk boundaries).
// ---------------------------------------------------------------------------
struct RefGeo {
    int M, N, K, batch, opA, opB;
    int64_t lda, ldb, strideA, strideB;
};

template <class TA>
__global__ void __launch_bounds__(256) k_ref_gemm(const TA *A, const TA *B, double *part, RefGeo g, int nsplit, int64_t chunks_per_split) {
    __shared__ double As[16][17], Bs[16][17];
    int tiles_n = (g.N + 15) / 16;
    int ti = blockIdx.x / tiles_n, tj = blockIdx.x % tiles_n;
    int b = blockIdx.y, s = blockIdx.z;
    int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    int i = ti * 16 + ty, j = tj * 16 + tx;
    const TA *Ab = A + (int64_t)b * g.strideA, *Bb = B + (int64_t)b * g.strideB;
    int64_t k0 = (int64_t)s * chunks_per_split * 256, k1 = k0 + chunks_per_split * 256;
    if (k1 > g.K) k1 = g.K;
    double total = 0.0, partial = 0.0;
    for (int64_t kt = k0; kt < k1; kt += 16) {
        // As[r][kk] = op(A)(ti*16 + r, kt + kk);  Bs[kk][cc] = op(B)(kt + kk, tj*16 + cc)
        if (g.opA == 0) {
            int64_t ii = ti * 16 + ty, kk = kt + tx;
            As[ty][tx] = (ii < g.M && kk < k1) ? to_d<TA>(Ab[ii * g.lda + kk]) : 0.0;
        } else {
            int64_t ii = ti * 16 + tx, kk = kt + ty;
            As[tx][ty] = (ii < g.M && kk < k1) ? to_d<TA>(Ab[kk * g.lda + ii]) : 0.0;
        }
        if (g.opB == 0) {
            int64_t kk = kt + ty, jj = tj * 16 + tx;
            Bs[ty][tx] = (jj < g.N && kk < k1) ? to_d<TA>(Bb[kk * g.ldb + jj]) : 0.0;
        } else {
            int64_t kk = kt + tx, jj = tj * 16 + ty;
            Bs[tx][ty] = (jj < g.N && kk < k1) ? to_d<TA>(Bb[jj * g.ldb + kk]) : 0.0;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) partial = __fma_rn(As[ty][kk], Bs[kk][tx], partial);
        __syncthreads();
        if (((kt + 16 - k0) & 255) == 0) { total = __dadd_rn(total, partial); partial = 0.0; }
    }
    total = __dadd_rn(total, partial);
    if (i < g.M && j < g.N) part[(((int64_t)s * g.batch + b) * g.M + i) * g.N + j] = total;
}

template <class TC>
__global__ void k_ref_combine(double *R, const double *part, const TC *C0, RefGeo g, int nsplit, int64_t ldc, int64_t strideC,
                              double alpha, double beta) {
    int64_t n = (int64_t)g.batch * g.M * g.N;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        double t = part[idx];
        for (int s = 1; s < nsplit; s++) t = __dadd_rn(t, part[(int64_t)s * n + idx]);
        double r = __dmul_rn(alpha, t);
        if (beta != 0.0) {
            int64_t b = idx / ((int64_t)g.M * g.N), rem = idx - b * g.M * g.N, i = rem / g.N, j = rem - i * g.N;
            r = __dadd_rn(r, __dmul_rn(beta, to_d<TC>(C0[b * strideC + i * ldc + j])));
        }
        R[idx] = r;
    }
}

// 2-norm of logical rows of op(A) (which=0) or columns of op(B) (which=1); one block per vector.
template <class TA>
__global__ void k_norms(const TA *X, double *out, int nvec, int64_t len, int64_t ld, int64_t stride, int contiguous) {
    __shared__ double sh[256];
    int v = blockIdx.x, b = blockIdx.y;
    const TA *base = X + (int64_t)b * stride;
    double acc = 0.0;
    for (int64_t k = threadIdx.x; k < len; k += blockDim.x) {
        double x = to_d<TA>(contiguous ? base[(int64_t)v * ld + k] : base[k * ld + v]);
        acc = __fma_rn(x, x, acc);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = __dadd_rn(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[(int64_t)b * nvec + v] = __dsqrt_rn(sh[0]);
}

template <class TC>
__global__ void k_gemm_err(const TC *C, const double *R, const double *na, const double *nb, const TC *C0, RefGeo g,
                           int64_t ldc, int64_t strideC, double alpha, double beta, double sign, ErrPart *out) {
    int64_t n = (int64_t)g.batch * g.M * g.N;
    double best = -1.0; long long bi = -1; unsigned long long nf = 0;
    double aa = fabs(alpha), ab = fabs(beta);
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t b = idx / ((int64_t)g.M * g.N), rem = idx - b * g.M * g.N, i = rem / g.N, j = rem - i * g.N;
        int64_t off = b * strideC + i * ldc + j;
        double c = to_d<TC>(C[off]);
        double e;
        if (!isfinite(c)) { nf++; e = INFINITY; }
        else {
            double den = aa * na[b * g.M + i] * nb[b * g.N + j];
            if (beta != 0.0) den += ab * fabs(to_d<TC>(C0[off]));
            if (!(den > 0.0)) den = 1.0;
            e = fabs(c - sign * R[idx]) / den;
        }
        if (e > best) { best = e; bi = idx; }
    }
    err_block_reduce(best, bi, nf, out);
}

struct GemmRef {
    double *R = nullptr, *na = nullptr, *nb = nullptr, *part = nullptr;
    void *C0 = nullptr;          // copy of the input C (beta != 0)
    ErrPart *parts = nullptr;
    unsigned long long *scratch = nullptr;
    int nsplit = 1;
    int64_t chunks_per_split = 1;
};

static RefGeo ref_geo(const GemmCase &c) {
    return RefGeo{c.d.M, c.d.N, c.d.K, c.d.batch, (int)c.d.opA, (int)c.d.opB, c.d.lda, c.d.ldb, c.gA.stride, c.gB.stride};
}

static void gemm_ref_alloc(const GemmCase &c, GemmRef &r) {
    int64_t mn = (int64_t)c.d.batch * c.d.M * c.d.N;
    int64_t tiles = (int64_t)((c.d.M + 15) / 16) * ((c.d.N + 15) / 16) * c.d.batch;
    int64_t chunks = (c.d.K + 255) / 256;
    r.nsplit = (int)std::max<int64_t>(1, std::min<int64_t>(chunks, (2048 + tiles - 1) / tiles));
    r.chunks_per_split = (chunks + r.nsplit - 1) / r.nsplit;
    r.nsplit = (int)((chunks + r.chunks_per_split - 1) / r.chunks_per_split);
    PPD_CK(cudaMalloc(&r.R, mn * sizeof(double)));
    PPD_CK(cudaMalloc(&r.part, (r.nsplit > 1 ? r.nsplit : 1) * mn * sizeof(double)));
    PPD_CK(cudaMalloc(&r.na, (int64_t)c.d.batch * c.d.M * sizeof(double)));
    PPD_CK(cudaMalloc(&r.nb, (int64_t)c.d.batch * c.d.N * sizeof(double)));
    if (c.d.beta != 0) PPD_CK(cudaMalloc(&r.C0, c.gC.total() * dtype_size(c.d.typeC)));
    PPD_CK(cudaMalloc(&r.parts, kErrBlocks * sizeof(ErrPart)));
    PPD_CK(cudaMalloc(&r.scratch, 4 * sizeof(unsigned long long)));
}
static void gemm_ref_free(GemmRef &r) {
    cudaFree(r.R); cudaFree(r.part); cudaFree(r.na); cudaFree(r.nb); cudaFree(r.C0); cudaFree(r.parts); cudaFree(r.scratch);
    r = GemmRef();
}

// Computes the reference from the run-1 inputs currently in `b` (A, B, C0).
static void gemm_ref_compute(const GemmCase &c, const GemmBufs &b, GemmRef &r) {
    RefGeo g = ref_geo(c);
    int tiles = ((c.d.M + 15) / 16) * ((c.d.N + 15) / 16);
    if (c.d.beta != 0) PPD_CK(cudaMemcpy(r.C0, b.C, c.gC.total() * dtype_size(c.d.typeC), cudaMemcpyDeviceToDevice));
    PPD_DISPATCH(c.d.typeAB, TA, {
        k_ref_gemm<TA><<<dim3(tiles, c.d.batch, r.nsplit), 256>>>((const TA *)b.A, (const TA *)b.B, r.part, g, r.nsplit, r.chunks_per_split);
        PPD_CK(cudaGetLastError());
        // op(A) row i: contiguous when opA == N;  op(B) column j: contiguous when opB == T
        k_norms<TA><<<dim3(c.d.M, c.d.batch), 256>>>((const TA *)b.A, r.na, c.d.M, c.d.K, c.d.lda, c.gA.stride, c.d.opA == PP_OP_N);
        k_norms<TA><<<dim3(c.d.N, c.d.batch), 256>>>((const TA *)b.B, r.nb, c.d.N, c.d.K, c.d.ldb, c.gB.stride, c.d.opB == PP_OP_T);
        PPD_CK(cudaGetLastError());
    });
    int64_t mn = (int64_t)c.d.batch * c.d.M * c.d.N;
    PPD_DISPATCH(c.d.typeC, TC, {
        k_ref_combine<TC><<<grid_for(mn), 256>>>(r.R, r.part, (const TC *)r.C0, g, r.nsplit, c.d.ldc, c.gC.stride, c.d.alpha, c.d.beta);
    });
    PPD_CK(cudaGetLastError());
    PPD_CK(cudaDeviceSynchronize());
}

struct CheckResult {
    bool pass;
    double err;
    std::string where, reason;
};

static CheckResult gemm_check(const GemmCase &c, const GemmRef &r, const void *C, int run) {
    RefGeo g = ref_geo(c);
    double sign = run == 1 ? 1.0 : -1.0;
    ErrResult e{};
    PPD_DISPATCH(c.d.typeC, TC, {
        k_gemm_err<TC><<<kErrBlocks, 256>>>((const TC *)C, r.R, r.na, r.nb, (const TC *)r.C0, g, c.d.ldc, c.gC.stride,
                                            c.d.alpha, c.d.beta, sign, r.parts);
    });
    PPD_CK(cudaGetLastError());
    e = reduce_err_parts(r.parts, kErrBlocks);
    PadResult pad = check_padding(C, c.d.typeC, c.gC, r.scratch);
    CheckResult res;
    res.err = e.err;
    char buf[256];
    if (e.idx >= 0) {
        int64_t mn = (int64_t)c.d.M * c.d.N, b = e.idx / mn, rem = e.idx - b * mn;
        snprintf(buf, sizeof buf, "(%lld,%lld,%lld)", (long long)b, (long long)(rem / c.d.N), (long long)(rem % c.d.N));
        res.where = buf;
    }
    if (e.nonfinite) {
        snprintf(buf, sizeof buf, "run %d: %llu output elements are NaN or inf", run, e.nonfinite);
        res.reason = buf; res.pass = false;
    } else if (pad.count) {
        int64_t span = (int64_t)(c.gC.batch - 1) * c.gC.stride + c.gC.rows * c.gC.ld;
        snprintf(buf, sizeof buf, "run %d: %llu elements outside the logical C were modified (first at offset %llu%s)", run,
                 pad.count, pad.first, (int64_t)pad.first >= span ? ", past the end of C" : "");
        res.reason = buf; res.pass = false;
    } else if (!(e.err <= c.d.tol)) {
        snprintf(buf, sizeof buf, "run %d: max err %.3e > tol %.1e", run, e.err, c.d.tol);
        res.reason = buf; res.pass = false;
    } else {
        res.pass = true;
    }
    return res;
}

// ============================================================================
// Attention case
// ============================================================================
struct AttnCase {
    std::string name, category;
    pp_attn_desc d;
    Dist distQ, distK, distV;
    uint64_t seed;
    double time_limit_ms;
    Geo gQ, gK, gV, gO;
};

static AttnCase parse_attn_case(const KV &kv, const std::string &name) {
    check_keys(kv, {"kind", "B", "Nq", "Nkv", "D", "dtype", "causal", "scale", "tol", "distQ", "distK", "distV",
                    "seed", "time_limit_ms", "category"});
    if (kv.get("kind") != "attn") fail_case("kind must be 'attn' for this program");
    AttnCase c;
    c.name = name;
    c.category = kv.has("category") ? kv.get("category") : "";
    pp_attn_desc &d = c.d;
    memset(&d, 0, sizeof d);
    int64_t B = parse_int(kv, "B"), Nq = parse_int(kv, "Nq"), Nkv = parse_int(kv, "Nkv"), D = parse_int(kv, "D");
    if (B < 1 || Nq < 1 || Nkv < 1 || B > INT32_MAX || Nq > INT32_MAX || Nkv > INT32_MAX) fail_case("B, Nq, Nkv must be positive");
    if (D != 64 && D != 128) fail_case("D must be 64 or 128");
    d.B = (int)B; d.Nq = (int)Nq; d.Nkv = (int)Nkv; d.D = (int)D;
    d.dtype = parse_dtype(kv.get("dtype"));
    if (d.dtype == PP_FP64) fail_case("attention dtype must be fp16, bf16 or fp32");
    int64_t causal = kv.has("causal") ? parse_int(kv, "causal") : 0;
    if (causal != 0 && causal != 1) fail_case("causal must be 0 or 1");
    d.causal = (int)causal;
    if (d.causal && Nq > Nkv) fail_case("causal cases need Nq <= Nkv");
    d.scale = kv.has("scale") ? parse_double(kv, "scale") : 1.0 / std::sqrt((double)D);
    d.tol = parse_double(kv, "tol");
    if (!(d.tol > 0)) fail_case("tol must be positive");
    c.distQ = parse_dist(kv.has("distQ") ? kv.get("distQ") : "normal(0,1)");
    c.distK = parse_dist(kv.has("distK") ? kv.get("distK") : "normal(0,1)");
    c.distV = parse_dist(kv.has("distV") ? kv.get("distV") : "normal(0,1)");
    for (const Dist *x : {&c.distQ, &c.distK, &c.distV}) {
        if (x->kind == D_NONE) fail_case("distQ/distK/distV must not be none");
        if (x->mod != MOD_NONE) fail_case("attention distributions cannot use outer() or inner()");
        double mx = d.dtype == PP_FP16 ? 65504.0 : 3.4e38;
        if (x->max_abs() >= mx) fail_case("distribution '%s' can exceed the range of %s", x->text, dtype_name(d.dtype));
    }
    c.seed = parse_seed(kv);
    c.time_limit_ms = parse_double(kv, "time_limit_ms");
    if (!(c.time_limit_ms > 0)) fail_case("time_limit_ms must be positive");
    c.gQ = Geo{(int64_t)B * Nq, D, D, 0, 1, 0};
    c.gK = Geo{(int64_t)B * Nkv, D, D, 0, 1, 0};
    c.gV = c.gK;
    c.gO = Geo{(int64_t)B * Nq, D, D, 0, 1, kGuardBytes / (int64_t)dtype_size(d.dtype)};
    return c;
}

static void print_attn_case(const AttnCase &c, FILE *f) {
    const pp_attn_desc &d = c.d;
    fprintf(f, "case %s: attention B=%d Nq=%d Nkv=%d D=%d %s causal=%d scale=%.6g tol=%g\n", c.name.c_str(), d.B, d.Nq, d.Nkv,
            d.D, dtype_name(d.dtype), d.causal, d.scale, d.tol);
}

struct AttnBufs { void *Q = nullptr, *K = nullptr, *V = nullptr, *O = nullptr; };
static void attn_alloc(const AttnCase &c, AttnBufs &b) {
    size_t s = dtype_size(c.d.dtype);
    PPD_CK(cudaMalloc(&b.Q, c.gQ.total() * s));
    PPD_CK(cudaMalloc(&b.K, c.gK.total() * s));
    PPD_CK(cudaMalloc(&b.V, c.gV.total() * s));
    PPD_CK(cudaMalloc(&b.O, c.gO.total() * s));
}
static void attn_free(AttnBufs &b) { cudaFree(b.Q); cudaFree(b.K); cudaFree(b.V); cudaFree(b.O); b = AttnBufs(); }

// run 1: (Q, K, V) -> R   run 2: (Q, K, -V) -> -R   run 3: (-Q, -K, V) -> R
static void attn_inputs(const AttnCase &c, AttnBufs &b, uint32_t set, int run) {
    generate(b.Q, c.d.dtype, GenSpec{c.gQ, c.distQ, 3, 2, 0}, c.seed, set);
    generate(b.K, c.d.dtype, GenSpec{c.gK, c.distK, 4, 2, 0}, c.seed, set);
    generate(b.V, c.d.dtype, GenSpec{c.gV, c.distV, 5, 2, 0}, c.seed, set);
    if (run == 2) negate(b.V, c.d.dtype, c.gV);
    if (run == 3) { negate(b.Q, c.d.dtype, c.gQ); negate(b.K, c.d.dtype, c.gK); }
    Dist none;
    generate(b.O, c.d.dtype, GenSpec{c.gO, none, 6, 2, 0}, c.seed, set);
}
static double attn_sign(int run) { return run == 2 ? -1.0 : 1.0; }

// Trusted FP64 attention: one block of 128 threads per (b, i); two passes over keys.
template <class T>
__global__ void __launch_bounds__(128) k_ref_attn(const T *Q, const T *K, const T *V, double *R, int Nq, int Nkv, int D, int causal, double scale) {
    __shared__ double q[128], p[128], red[128];
    int i = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const T *Qr = Q + ((int64_t)b * Nq + i) * D;
    const T *Kb = K + (int64_t)b * Nkv * D, *Vb = V + (int64_t)b * Nkv * D;
    if (t < D) q[t] = to_d<T>(Qr[t]);
    __syncthreads();
    int64_t nk = Nkv;
    if (causal && (int64_t)i + (Nkv - Nq) + 1 < nk) nk = (int64_t)i + (Nkv - Nq) + 1;
    double m = -INFINITY;
    for (int64_t j = t; j < nk; j += blockDim.x) {
        const T *kr = Kb + j * D;
        double s = 0.0;
        for (int c = 0; c < D; c++) s = __fma_rn(q[c], to_d<T>(kr[c]), s);
        m = fmax(m, __dmul_rn(scale, s));
    }
    red[t] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) red[t] = fmax(red[t], red[t + s]); __syncthreads(); }
    double mx = red[0];
    __syncthreads();
    double acc = 0.0, l = 0.0;
    for (int64_t j0 = 0; j0 < nk; j0 += blockDim.x) {
        int64_t j = j0 + t;
        double pj = 0.0;
        if (j < nk) {
            const T *kr = Kb + j * D;
            double s = 0.0;
            for (int c = 0; c < D; c++) s = __fma_rn(q[c], to_d<T>(kr[c]), s);
            pj = exp(__dadd_rn(__dmul_rn(scale, s), -mx));
        }
        p[t] = pj;
        l = __dadd_rn(l, pj);
        __syncthreads();
        if (t < D) {
            int64_t cnt = nk - j0 < (int64_t)blockDim.x ? nk - j0 : (int64_t)blockDim.x;
            for (int jj = 0; jj < cnt; jj++) acc = __fma_rn(p[jj], to_d<T>(Vb[(j0 + jj) * D + t]), acc);
        }
        __syncthreads();
    }
    red[t] = l;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) red[t] = __dadd_rn(red[t], red[t + s]); __syncthreads(); }
    if (t < D) R[((int64_t)b * Nq + i) * D + t] = acc / red[0];
}

template <class T>
__global__ void k_vmax(const T *V, double *vmax, int Nkv, int D) {
    int b = blockIdx.x, c = threadIdx.x;
    if (c >= D) return;
    double m = 0.0;
    for (int64_t j = 0; j < Nkv; j++) m = fmax(m, fabs(to_d<T>(V[((int64_t)b * Nkv + j) * D + c])));
    vmax[(int64_t)b * D + c] = m;
}

template <class T>
__global__ void k_attn_err(const T *O, const double *R, const double *vmax, int64_t n, int Nq, int D, double sign, ErrPart *out) {
    double best = -1.0; long long bi = -1; unsigned long long nf = 0;
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        double o = to_d<T>(O[idx]);
        double e;
        if (!isfinite(o)) { nf++; e = INFINITY; }
        else {
            int64_t b = idx / ((int64_t)Nq * D), c = idx % D;
            double den = vmax[b * D + c];
            if (!(den > 0.0)) den = 1.0;
            e = fabs(o - sign * R[idx]) / den;
        }
        if (e > best) { best = e; bi = idx; }
    }
    err_block_reduce(best, bi, nf, out);
}

struct AttnRef {
    double *R = nullptr, *vmax = nullptr;
    ErrPart *parts = nullptr;
    unsigned long long *scratch = nullptr;
};
static void attn_ref_alloc(const AttnCase &c, AttnRef &r) {
    PPD_CK(cudaMalloc(&r.R, c.gO.logical() * sizeof(double)));
    PPD_CK(cudaMalloc(&r.vmax, (int64_t)c.d.B * c.d.D * sizeof(double)));
    PPD_CK(cudaMalloc(&r.parts, kErrBlocks * sizeof(ErrPart)));
    PPD_CK(cudaMalloc(&r.scratch, 4 * sizeof(unsigned long long)));
}
static void attn_ref_free(AttnRef &r) { cudaFree(r.R); cudaFree(r.vmax); cudaFree(r.parts); cudaFree(r.scratch); r = AttnRef(); }

static void attn_ref_compute(const AttnCase &c, const AttnBufs &b, AttnRef &r) {
    PPD_DISPATCH(c.d.dtype, T, {
        k_ref_attn<T><<<dim3(c.d.Nq, c.d.B), 128>>>((const T *)b.Q, (const T *)b.K, (const T *)b.V, r.R, c.d.Nq, c.d.Nkv, c.d.D,
                                                    c.d.causal, c.d.scale);
        PPD_CK(cudaGetLastError());
        k_vmax<T><<<c.d.B, 128>>>((const T *)b.V, r.vmax, c.d.Nkv, c.d.D);
        PPD_CK(cudaGetLastError());
    });
    PPD_CK(cudaDeviceSynchronize());
}

static CheckResult attn_check(const AttnCase &c, const AttnRef &r, const void *O, int run) {
    int64_t n = c.gO.logical();
    PPD_DISPATCH(c.d.dtype, T, {
        k_attn_err<T><<<kErrBlocks, 256>>>((const T *)O, r.R, r.vmax, n, c.d.Nq, c.d.D, attn_sign(run), r.parts);
    });
    PPD_CK(cudaGetLastError());
    ErrResult e = reduce_err_parts(r.parts, kErrBlocks);
    PadResult pad = check_padding(O, c.d.dtype, c.gO, r.scratch);
    CheckResult res;
    res.err = e.err;
    char buf[256];
    if (e.idx >= 0) {
        int64_t per = (int64_t)c.d.Nq * c.d.D, b = e.idx / per, rem = e.idx - b * per;
        snprintf(buf, sizeof buf, "(%lld,%lld,%lld)", (long long)b, (long long)(rem / c.d.D), (long long)(rem % c.d.D));
        res.where = buf;
    }
    if (e.nonfinite) {
        snprintf(buf, sizeof buf, "run %d: %llu output elements are NaN or inf", run, e.nonfinite);
        res.reason = buf; res.pass = false;
    } else if (pad.count) {
        snprintf(buf, sizeof buf, "run %d: %llu elements past the end of O were modified", run, pad.count);
        res.reason = buf; res.pass = false;
    } else if (!(e.err <= c.d.tol)) {
        snprintf(buf, sizeof buf, "run %d: max err %.3e > tol %.1e", run, e.err, c.d.tol);
        res.reason = buf; res.pass = false;
    } else {
        res.pass = true;
    }
    return res;
}

// ============================================================================
// Timing and workspace
// ============================================================================
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Samples device memory in use every millisecond; reports the peak above the
// baseline taken at start(). The driver allocates all of its own buffers first.
class WorkspaceSampler {
    std::atomic<bool> stop_{false};
    std::atomic<size_t> peak_{0};
    size_t base_ = 0;
    std::thread th_;
    static size_t used() { size_t f = 0, t = 0; if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0; return t - f; }
public:
    void start() {
        base_ = used();
        peak_ = base_;
        int dev = 0; cudaGetDevice(&dev);
        th_ = std::thread([this, dev] {
            cudaSetDevice(dev);
            while (!stop_.load(std::memory_order_relaxed)) {
                size_t u = used();
                size_t p = peak_.load();
                while (u > p && !peak_.compare_exchange_weak(p, u)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }
    void sample() { size_t u = used(), p = peak_.load(); while (u > p && !peak_.compare_exchange_weak(p, u)) {} }
    size_t stop() {
        if (th_.joinable()) { sample(); stop_ = true; th_.join(); }
        size_t p = peak_.load();
        return p > base_ ? p - base_ : 0;
    }
};

static double median3(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

// ============================================================================
// Output dump (judge mode): header followed by the 3 timed output buffers.
// ============================================================================
struct DumpHeader {
    char magic[8];       // "PPHW4DMP"
    uint32_t version;    // 1
    uint32_t nruns;      // 3
    uint64_t bytes;      // bytes per run (whole output buffer incl. padding and guard)
    uint64_t seed;
    char kind[8];        // "gemm" / "attn"
};

class DumpWriter {
    FILE *f_ = nullptr;
    std::vector<char> host_;
    uint64_t bytes_ = 0;
public:
    void open(const char *path, const char *kind, uint64_t bytes, uint64_t seed) {
        f_ = fopen(path, "wb");
        if (!f_) fail_runtime("cannot create dump file", strerror(errno));
        DumpHeader h; memset(&h, 0, sizeof h);
        memcpy(h.magic, "PPHW4DMP", 8); h.version = 1; h.nruns = 3; h.bytes = bytes; h.seed = seed;
        strncpy(h.kind, kind, sizeof h.kind - 1);
        if (fwrite(&h, sizeof h, 1, f_) != 1) fail_runtime("cannot write dump file", strerror(errno));
        bytes_ = bytes;
        host_.resize(bytes);
    }
    bool active() const { return f_ != nullptr; }
    void write(const void *dev) {
        PPD_CK(cudaMemcpy(host_.data(), dev, bytes_, cudaMemcpyDeviceToHost));
        if (fwrite(host_.data(), 1, bytes_, f_) != bytes_) fail_runtime("cannot write dump file", strerror(errno));
    }
    void close() { if (f_) { fclose(f_); f_ = nullptr; } }
};

static std::string case_basename(const char *path) {
    std::string s = path;
    size_t sl = s.find_last_of('/');
    if (sl != std::string::npos) s = s.substr(sl + 1);
    if (s.size() > 5 && s.substr(s.size() - 5) == ".case") s = s.substr(0, s.size() - 5);
    return s;
}

static void print_result(const char *status, const std::string &name, double err, const std::string &where, double median,
                         double limit, size_t ws, const std::string &reason) {
    printf("RESULT case=%s status=%s err=%.3e at=%s time_ms=%.3f limit_ms=%.3f workspace_mib=%.1f", name.c_str(), status, err,
           where.empty() ? "-" : where.c_str(), median, limit, ws / 1048576.0);
    if (!reason.empty()) printf(" reason=\"%s\"", reason.c_str());
    printf("\n");
    fflush(stdout);
}

}  // namespace ppd
