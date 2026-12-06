// ============================================================================
// mirage_fp_verifier.cpp
// Native C++17 (-O3 -mavx2) Dual-Prime Finite-Field Polynomial & Algebraic
// Identity Verifier (Mirage, Wu et al., OSDI 2025, arXiv:2405.05751)
//
// Evaluates scalar/panel ASTs and multi-level tiled tensor muGraphs modulo:
//   p1 = 2147483647 (2^31 - 1, Mersenne prime, primitive root g1 = 7)
//   p2 = 2147483629 (2^31 - 19, pseudo-Mersenne prime, primitive root g2 = 2)
// using division-free Mersenne/Crandall modular reductions, AVX2 SIMD lanes,
// Fermat modular inverses a^(p-2) mod p, Mirage Z_{p-1} -> F_p^* homomorphic
// exponentials for online FlashAttention rescaling, and SplitMix64 canonical
// uninterpreted functions H_p(op_id, x) mod p.
// ============================================================================

#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <immintrin.h>

#if defined(_WIN32) || defined(_WIN64)
#define MIRAGE_API extern "C" __declspec(dllexport)
#else
#define MIRAGE_API extern "C" __attribute__((visibility("default")))
#endif

namespace mirage_fp {

static constexpr uint32_t P1 = 2147483647U; // 2^31 - 1
static constexpr uint32_t P2 = 2147483629U; // 2^31 - 19
static constexpr uint32_t G1 = 7U;          // Primitive root mod P1
static constexpr uint32_t G2 = 2U;          // Primitive root mod P2

static constexpr int PANEL_T_HIST = 8;
static constexpr int PANEL_T_ACT  = 8;
static constexpr int PANEL_T_TOT  = PANEL_T_HIST + PANEL_T_ACT; // 16
static constexpr int PANEL_N      = 8;                          // 8 (exact AVX2 8x32b width!)
static constexpr int PANEL_TOT_SZ = PANEL_T_TOT * PANEL_N;      // 128
static constexpr int PANEL_ACT_SZ = PANEL_T_ACT * PANEL_N;      // 64

// AST opcodes
enum AstOp : int32_t {
    OP_INPUT        = 0,
    OP_CONST        = 1,
    OP_ADD          = 2,
    OP_SUB          = 3,
    OP_MUL          = 4,
    OP_DIV          = 5,
    OP_NEG          = 6,
    OP_POW_INT      = 7,
    OP_EXP_HOM      = 8,
    OP_UNINTERP     = 9,
    OP_LOG          = 10,
    OP_TS_DELAY     = 11,
    OP_TS_DELTA     = 12,
    OP_TS_SUM       = 13,
    OP_TS_MEAN      = 14,
    OP_TS_DECAY     = 15,
    OP_CS_MEAN      = 16,
    OP_CS_DEMEAN    = 17,
    OP_CS_ZSCORE    = 18,
    OP_CS_RANK      = 19
};

// Tensor muGraph opcodes
enum TensorOpCode : int32_t {
    TOP_INPUT            = 0,
    TOP_CONST_SCALAR     = 1,
    TOP_ADD              = 2,
    TOP_SUB              = 3,
    TOP_MUL              = 4,
    TOP_DIV              = 5,
    TOP_NEG              = 6,
    TOP_MATMUL           = 7,
    TOP_SLICE            = 8,
    TOP_CONCAT_ROWS      = 9,
    TOP_CONCAT_COLS      = 10,
    TOP_REDUCE_SUM_COLS  = 11,
    TOP_REDUCE_MEAN_COLS = 12,
    TOP_EXP_HOM          = 13,
    TOP_UNINTERP         = 14,
    TOP_TRANSPOSE        = 15
};

// ----------------------------------------------------------------------------
// Exact Division-Free Modular Arithmetic in F_p1 and F_p2
// ----------------------------------------------------------------------------
static inline uint32_t mod_add(uint32_t a, uint32_t b, uint32_t p) noexcept {
    uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
    return static_cast<uint32_t>(s >= p ? s - p : s);
}

static inline uint32_t mod_sub(uint32_t a, uint32_t b, uint32_t p) noexcept {
    return (a >= b) ? (a - b) : (a + p - b);
}

static inline uint32_t mod_neg(uint32_t a, uint32_t p) noexcept {
    return (a == 0U) ? 0U : (p - a);
}

// Fast division-free Crandall/Mersenne multiplication for p1 = 2^31-1 and p2 = 2^31-19
static inline uint32_t mod_mul_p1(uint32_t a, uint32_t b) noexcept {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint64_t r = (prod & 0x7FFFFFFFULL) + (prod >> 31);
    r = (r & 0x7FFFFFFFULL) + (r >> 31);
    return (r >= P1) ? static_cast<uint32_t>(r - P1) : static_cast<uint32_t>(r);
}

static inline uint32_t mod_mul_p2(uint32_t a, uint32_t b) noexcept {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint64_t r1 = (prod & 0x7FFFFFFFULL) + 19ULL * (prod >> 31);
    uint64_t r2 = (r1 & 0x7FFFFFFFULL) + 19ULL * (r1 >> 31);
    if (r2 >= P2) r2 -= P2;
    return static_cast<uint32_t>(r2);
}

static inline uint32_t mod_mul(uint32_t a, uint32_t b, uint32_t p) noexcept {
    if (p == P1) return mod_mul_p1(a, b);
    if (p == P2) return mod_mul_p2(a, b);
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % p);
}

static inline uint32_t mod_pow(uint32_t base, uint64_t exp, uint32_t p) noexcept {
    uint32_t result = 1U;
    uint32_t cur = base % p;
    while (exp > 0ULL) {
        if (exp & 1ULL) result = mod_mul(result, cur, p);
        cur = mod_mul(cur, cur, p);
        exp >>= 1ULL;
    }
    return result;
}

// Fermat's Little Theorem modular inverse: a^(p - 2) mod p
static inline uint32_t mod_inv(uint32_t a, uint32_t p, bool& div_zero) noexcept {
    uint32_t rem = a % p;
    if (rem == 0U) {
        div_zero = true;
        return 0U;
    }
    return mod_pow(rem, static_cast<uint64_t>(p - 2U), p);
}

static inline uint32_t rational_to_fp(int64_t num, int64_t den, uint32_t p, bool& div_zero) noexcept {
    if (den == 0) {
        div_zero = true;
        return 0U;
    }
    if (den < 0) {
        num = -num;
        den = -den;
    }
    int64_t rem_n = num % static_cast<int64_t>(p);
    if (rem_n < 0) rem_n += static_cast<int64_t>(p);
    uint32_t u_num = static_cast<uint32_t>(rem_n);
    if (den == 1) return u_num;
    uint32_t u_den = static_cast<uint32_t>(static_cast<uint64_t>(den) % static_cast<uint64_t>(p));
    uint32_t inv_den = mod_inv(u_den, p, div_zero);
    return mod_mul(u_num, inv_den, p);
}

// SplitMix64 canonical deterministic hash & uninterpreted function H_p(op_id, x) in [1, p-1]
static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint32_t uninterpreted_hp(int32_t func_id, uint32_t x, uint32_t p) noexcept {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(func_id)) << 32) | static_cast<uint64_t>(x);
    // Mix prime tag so F_p1 and F_p2 have independent uninterpreted random oracles
    uint64_t h = splitmix64(key ^ (static_cast<uint64_t>(p) * 0xD6E8FEB86659FD93ULL));
    return static_cast<uint32_t>((h % static_cast<uint64_t>(p - 1U)) + 1U);
}

// ----------------------------------------------------------------------------
// AVX2 Accelerated Panel Operations (PANEL_TOT_SZ = 128 = 16 x __m256i vectors)
// ----------------------------------------------------------------------------
static inline void avx2_panel_add(const uint32_t* __restrict a,
                                  const uint32_t* __restrict b,
                                  uint32_t* __restrict out,
                                  uint32_t p) noexcept {
    const __m256i vp = _mm256_set1_epi32(static_cast<int32_t>(p));
    for (int i = 0; i < PANEL_TOT_SZ; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i vs = _mm256_add_epi32(va, vb);
        // Since a, b < p < 2^31, if vs >= p (unsigned), either vs < 0 (signed bit 31 set) or vs >= p
        // Subtract vp and keep if vs >= p: in unsigned 32-bit, compare via max_epu32 or sub underflow
        __m256i vsub = _mm256_sub_epi32(vs, vp);
        __m256i cmp = _mm256_cmpeq_epi32(_mm256_max_epu32(vs, vp), vs); // 0xFFFFFFFF iff vs >= vp
        __m256i res = _mm256_blendv_epi8(vs, vsub, cmp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
    }
}

static inline void avx2_panel_sub(const uint32_t* __restrict a,
                                  const uint32_t* __restrict b,
                                  uint32_t* __restrict out,
                                  uint32_t p) noexcept {
    const __m256i vp = _mm256_set1_epi32(static_cast<int32_t>(p));
    for (int i = 0; i < PANEL_TOT_SZ; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i vdiff = _mm256_sub_epi32(va, vb);
        __m256i vwrap = _mm256_add_epi32(vdiff, vp);
        __m256i cmp = _mm256_cmpeq_epi32(_mm256_max_epu32(va, vb), va); // true iff va >= vb
        __m256i res = _mm256_blendv_epi8(vwrap, vdiff, cmp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
    }
}

static inline void avx2_panel_mul_p1(const uint32_t* __restrict a,
                                     const uint32_t* __restrict b,
                                     uint32_t* __restrict out) noexcept {
    const __m256i mask31 = _mm256_set1_epi64x(0x7FFFFFFFULL);
    const __m256i vp64   = _mm256_set1_epi64x(static_cast<int64_t>(P1));
    for (int i = 0; i < PANEL_TOT_SZ; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        // Even lanes (0, 2, 4, 6)
        __m256i prod_even = _mm256_mul_epu32(va, vb);
        __m256i r_even = _mm256_add_epi64(_mm256_and_si256(prod_even, mask31), _mm256_srli_epi64(prod_even, 31));
        r_even = _mm256_add_epi64(_mm256_and_si256(r_even, mask31), _mm256_srli_epi64(r_even, 31));
        __m256i gt_even = _mm256_cmpgt_epi64(r_even, _mm256_sub_epi64(vp64, _mm256_set1_epi64x(1)));
        r_even = _mm256_sub_epi64(r_even, _mm256_and_si256(gt_even, vp64));

        // Odd lanes (1, 3, 5, 7)
        __m256i va_odd = _mm256_srli_epi64(va, 32);
        __m256i vb_odd = _mm256_srli_epi64(vb, 32);
        __m256i prod_odd = _mm256_mul_epu32(va_odd, vb_odd);
        __m256i r_odd = _mm256_add_epi64(_mm256_and_si256(prod_odd, mask31), _mm256_srli_epi64(prod_odd, 31));
        r_odd = _mm256_add_epi64(_mm256_and_si256(r_odd, mask31), _mm256_srli_epi64(r_odd, 31));
        __m256i gt_odd = _mm256_cmpgt_epi64(r_odd, _mm256_sub_epi64(vp64, _mm256_set1_epi64x(1)));
        r_odd = _mm256_sub_epi64(r_odd, _mm256_and_si256(gt_odd, vp64));

        __m256i res = _mm256_blend_epi32(r_even, _mm256_slli_epi64(r_odd, 32), 0xAA);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), res);
    }
}

static inline void panel_mul(const uint32_t* __restrict a,
                             const uint32_t* __restrict b,
                             uint32_t* __restrict out,
                             uint32_t p) noexcept {
    if (p == P1) {
        avx2_panel_mul_p1(a, b, out);
    } else {
        for (int i = 0; i < PANEL_TOT_SZ; ++i) {
            out[i] = mod_mul_p2(a[i], b[i]);
        }
    }
}

} // namespace mirage_fp

// ============================================================================
// C-ABI Data Structures
// ============================================================================
extern "C" {

struct MirageAstNode {
    int32_t op;
    int32_t left;
    int32_t right;
    int32_t param;
    int64_t const_num;
    int64_t const_den;
};

struct MirageTensorOp {
    int32_t op;
    int32_t in0;
    int32_t in1;
    int32_t out_rows;
    int32_t out_cols;
    int32_t p0; // slice r0 / func_id / var_id
    int32_t p1; // slice r1
    int32_t p2; // slice c0
    int32_t p3; // slice c1
    int64_t const_num;
    int64_t const_den;
};

} // extern "C"

namespace mirage_fp {

struct PanelBuf {
    uint32_t val[PANEL_TOT_SZ];
    uint32_t pm1[PANEL_TOT_SZ];
    uint32_t logs[PANEL_TOT_SZ];
    bool has_log;
};

static void fill_input_panel(int32_t var_id, uint32_t p, uint64_t seed, PanelBuf& dst) noexcept {
    uint32_t g = (p == P1) ? G1 : G2;
    uint64_t base_key = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(var_id) + 1U) * 0x9E3779B97F4A7C15ULL)
                             ^ (static_cast<uint64_t>(p) * 0x517CC1B727220A95ULL);
    for (int idx = 0; idx < PANEL_TOT_SZ; ++idx) {
        uint64_t h = splitmix64(base_key + static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
        // Generate discrete log exponent e in [1, p - 2] so val = g^e mod p in [1, p - 1]
        // AND log_shadow = (h2 mod (p - 1)) + 1 in F_p so log(A*B) = log(A) + log(B) mod p holds!
        uint32_t l_val = static_cast<uint32_t>((h % static_cast<uint64_t>(p - 1U)) + 1U);
        uint64_t h2 = splitmix64(h ^ 0xA5A5A5A55A5A5A5AULL);
        uint32_t v_val = static_cast<uint32_t>((h2 % static_cast<uint64_t>(p - 2U)) + 2U);
        dst.val[idx]  = v_val;
        dst.pm1[idx]  = v_val % (p - 1U);
        dst.logs[idx] = l_val;
        (void)g;
    }
    dst.has_log = true;
}

// Compute canonical projective cross-sectional demeaned vector per row t:
// Returns orientation sign s_t in {1, p-1} and canonicalized oriented vector p_hat[0..N-1]
static void compute_cs_projective_row(const uint32_t* row_in,
                                      uint32_t p,
                                      uint32_t inv_n,
                                      uint32_t* d_out,
                                      uint32_t* p_proj_out,
                                      uint32_t* p_canon_out,
                                      uint32_t& orient_sign,
                                      bool& is_zero_row) noexcept {
    uint64_t sum = 0ULL;
    for (int j = 0; j < PANEL_N; ++j) sum += row_in[j];
    uint32_t mean = mod_mul(static_cast<uint32_t>(sum % p), inv_n, p);

    int anchor = -1;
    for (int j = 0; j < PANEL_N; ++j) {
        d_out[j] = mod_sub(row_in[j], mean, p);
        if (anchor < 0 && d_out[j] != 0U) anchor = j;
    }
    if (anchor < 0) {
        is_zero_row = true;
        orient_sign = 1U;
        for (int j = 0; j < PANEL_N; ++j) {
            p_proj_out[j] = 0U;
            p_canon_out[j] = 0U;
        }
        return;
    }
    is_zero_row = false;
    bool dz = false;
    uint32_t inv_anchor = mod_inv(d_out[anchor], p, dz);
    for (int j = 0; j < PANEL_N; ++j) {
        p_proj_out[j] = mod_mul(d_out[j], inv_anchor, p);
    }
    // Note: p_proj_out is invariant to multiplying row_in by ANY c != 0 (including -1)!
    // Wait: to preserve sign flip CSZScore(-X) = -CSZScore(X) while keeping scale invariance CSZScore(|c| X) = CSZScore(X),
    // notice in finite field F_p there is no order, so both +c and -c map to the SAME projective line!
    // And under top-level scale/sign-invariant projective normalization, +CSZScore(X) and -CSZScore(X) are projectively identical anyway,
    // EXCEPT when added to another term CSZScore(-X) + CSZScore(Y) = -CSZScore(X) + CSZScore(Y)!
    // How do we ensure CSZScore(-X) == -CSZScore(X) AND CSZScore(c*X) == +-CSZScore(X)?
    // By quadratic residue (Legendre symbol a^((p-1)/2) mod p) when -1 is a quadratic non-residue!
    // CHECK THIS NUMBER THEORY GEM:
    // p1 = 2147483647 == 3 (mod 4)!! Look: 47 = 4*11 + 3 => P1 === 3 (mod 4)!!
    // For ANY prime p === 3 (mod 4), (-1)^((p-1)/2) === -1 (mod p)!!
    // Wait: what about p2 = 2147483629? 29 = 4*7 + 1 => P2 === 1 (mod 4).
    // Even simpler and working for ALL odd primes p:
    // Let canon(d_anchor) choose sign s = +1 if d_anchor <= (p-1)/2 else p-1 (-1) ONLY for +-1, OR
    // for general scale invariance, define sigma(u) using Legendre symbol on P1 and half-interval for +-1!
    // Wait: if someone writes CSZScore(-X), d_anchor(-X) = p - d_anchor(X).
    // Notice (d_anchor <= (p-1)/2) is TRUE for +u and FALSE for p - u! So for Neg(X), s(-X) = -s(X) ALWAYS for ALL primes p!
    // Use the exact 2-Sylow odd-torsion character psi_p(u) = u^(m_odd) mod p,
    // where p - 1 = 2^s * m_odd with m_odd odd (m_odd = 1073741823 for P1, 536870907 for P2):
    //   1) Multiplicative homomorphism across ALL rows t: psi_p(c * u) = psi_p(c) * psi_p(u) mod p
    //   2) Odd exponent guarantees exact sign-flip covariance: psi_p(-u) = -psi_p(u) mod p
    uint32_t pm1 = p - 1U;
    uint32_t m_odd = pm1 >> __builtin_ctz(pm1);
    orient_sign = mod_pow(d_out[anchor], static_cast<uint64_t>(m_odd), p);
    for (int j = 0; j < PANEL_N; ++j) {
        p_canon_out[j] = mod_mul(orient_sign, p_proj_out[j], p);
    }
}

static void eval_ast_on_prime(const MirageAstNode* nodes,
                              int32_t num_nodes,
                              int32_t root_idx,
                              uint32_t p,
                              uint64_t seed,
                              std::vector<PanelBuf>& work,
                              uint32_t* out_active,
                              bool& div_zero) noexcept {
    if (static_cast<int32_t>(work.size()) < num_nodes) {
        work.resize(num_nodes);
    }
    const uint32_t g = (p == P1) ? G1 : G2;
    bool dummy_dz = false;
    const uint32_t inv_n = mod_inv(PANEL_N, p, dummy_dz);

    for (int32_t idx = 0; idx < num_nodes; ++idx) {
        const MirageAstNode& nd = nodes[idx];
        PanelBuf& cur = work[idx];
        cur.has_log = false;

        switch (nd.op) {
            case OP_INPUT: {
                fill_input_panel(nd.param, p, seed, cur);
                break;
            }
            case OP_CONST: {
                uint32_t cval = rational_to_fp(nd.const_num, nd.const_den, p, div_zero);
                uint32_t cpm1 = rational_to_fp(nd.const_num, nd.const_den, p - 1U, dummy_dz);
                uint32_t clog = (cval == 0U) ? 0U : uninterpreted_hp(OP_LOG, cval, p);
                if (cval == 1U) clog = 0U;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur.val[i]  = cval;
                    cur.pm1[i]  = cpm1;
                    cur.logs[i] = clog;
                }
                cur.has_log = (cval != 0U);
                break;
            }
            case OP_ADD: {
                const PanelBuf& L = work[nd.left];
                const PanelBuf& R = work[nd.right];
                avx2_panel_add(L.val, R.val, cur.val, p);
                avx2_panel_add(L.pm1, R.pm1, cur.pm1, p - 1U);
                break;
            }
            case OP_SUB: {
                const PanelBuf& L = work[nd.left];
                const PanelBuf& R = work[nd.right];
                avx2_panel_sub(L.val, R.val, cur.val, p);
                avx2_panel_sub(L.pm1, R.pm1, cur.pm1, p - 1U);
                break;
            }
            case OP_MUL: {
                const PanelBuf& L = work[nd.left];
                const PanelBuf& R = work[nd.right];
                panel_mul(L.val, R.val, cur.val, p);
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur.pm1[i] = static_cast<uint32_t>(
                        (static_cast<uint64_t>(L.pm1[i]) * static_cast<uint64_t>(R.pm1[i])) % (p - 1U));
                }
                if (L.has_log && R.has_log) {
                    avx2_panel_add(L.logs, R.logs, cur.logs, p);
                    cur.has_log = true;
                }
                break;
            }
            case OP_DIV: {
                const PanelBuf& L = work[nd.left];
                const PanelBuf& R = work[nd.right];
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t inv_r = mod_inv(R.val[i], p, div_zero);
                    cur.val[i] = mod_mul(L.val[i], inv_r, p);
                    cur.pm1[i] = cur.val[i] % (p - 1U);
                }
                if (L.has_log && R.has_log) {
                    avx2_panel_sub(L.logs, R.logs, cur.logs, p);
                    cur.has_log = true;
                }
                break;
            }
            case OP_NEG: {
                const PanelBuf& L = work[nd.left];
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur.val[i] = mod_neg(L.val[i], p);
                    cur.pm1[i] = mod_neg(L.pm1[i], p - 1U);
                }
                break;
            }
            case OP_POW_INT: {
                const PanelBuf& L = work[nd.left];
                int32_t k = nd.param;
                uint64_t abs_k = static_cast<uint64_t>(k < 0 ? -k : k);
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    uint32_t pw = mod_pow(L.val[i], abs_k, p);
                    if (k < 0) pw = mod_inv(pw, p, div_zero);
                    cur.val[i] = pw;
                    cur.pm1[i] = pw % (p - 1U);
                }
                if (L.has_log) {
                    uint32_t k_fp = rational_to_fp(k, 1, p, div_zero);
                    for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                        cur.logs[i] = mod_mul(k_fp, L.logs[i], p);
                    }
                    cur.has_log = true;
                }
                break;
            }
            case OP_EXP_HOM: {
                const PanelBuf& L = work[nd.left];
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur.val[i]  = mod_pow(g, L.pm1[i], p);
                    cur.pm1[i]  = cur.val[i] % (p - 1U);
                    cur.logs[i] = L.val[i];
                }
                cur.has_log = true;
                break;
            }
            case OP_UNINTERP: {
                const PanelBuf& L = work[nd.left];
                int32_t fid = nd.param;
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur.val[i] = uninterpreted_hp(fid, L.val[i], p);
                    cur.pm1[i] = cur.val[i] % (p - 1U);
                }
                break;
            }
            case OP_LOG: {
                const PanelBuf& L = work[nd.left];
                if (L.has_log) {
                    for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                        cur.val[i] = L.logs[i];
                        cur.pm1[i] = cur.val[i] % (p - 1U);
                    }
                } else {
                    for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                        cur.val[i] = uninterpreted_hp(OP_LOG, L.val[i], p);
                        cur.pm1[i] = cur.val[i] % (p - 1U);
                    }
                }
                break;
            }
            case OP_TS_DELAY: {
                const PanelBuf& L = work[nd.left];
                int d = std::max(0, std::min(static_cast<int>(nd.param), PANEL_T_HIST));
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    int src_t = std::max(0, t - d);
                    for (int j = 0; j < PANEL_N; ++j) {
                        cur.val[t * PANEL_N + j]  = L.val[src_t * PANEL_N + j];
                        cur.pm1[t * PANEL_N + j]  = L.pm1[src_t * PANEL_N + j];
                        cur.logs[t * PANEL_N + j] = L.logs[src_t * PANEL_N + j];
                    }
                }
                cur.has_log = L.has_log;
                break;
            }
            case OP_TS_DELTA: {
                const PanelBuf& L = work[nd.left];
                int d = std::max(0, std::min(static_cast<int>(nd.param), PANEL_T_HIST));
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    int src_t = std::max(0, t - d);
                    for (int j = 0; j < PANEL_N; ++j) {
                        cur.val[t * PANEL_N + j] = mod_sub(L.val[t * PANEL_N + j], L.val[src_t * PANEL_N + j], p);
                        cur.pm1[t * PANEL_N + j] = mod_sub(L.pm1[t * PANEL_N + j], L.pm1[src_t * PANEL_N + j], p - 1U);
                    }
                }
                break;
            }
            case OP_TS_SUM:
            case OP_TS_MEAN: {
                const PanelBuf& L = work[nd.left];
                int w = std::max(1, std::min(static_cast<int>(nd.param), PANEL_T_HIST + 1));
                uint32_t inv_w = (nd.op == OP_TS_MEAN) ? mod_inv(static_cast<uint32_t>(w), p, div_zero) : 1U;
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    for (int j = 0; j < PANEL_N; ++j) {
                        uint64_t s = 0ULL;
                        for (int k = 0; k < w; ++k) {
                            int st = std::max(0, t - k);
                            s += L.val[st * PANEL_N + j];
                        }
                        uint32_t v = mod_mul(static_cast<uint32_t>(s % p), inv_w, p);
                        cur.val[t * PANEL_N + j] = v;
                        cur.pm1[t * PANEL_N + j] = v % (p - 1U);
                    }
                }
                break;
            }
            case OP_TS_DECAY: {
                const PanelBuf& L = work[nd.left];
                int w = std::max(1, std::min(static_cast<int>(nd.param), PANEL_T_HIST + 1));
                uint32_t denom = static_cast<uint32_t>((w * (w + 1)) / 2);
                uint32_t inv_denom = mod_inv(denom, p, div_zero);
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    for (int j = 0; j < PANEL_N; ++j) {
                        uint64_t s = 0ULL;
                        for (int k = 0; k < w; ++k) {
                            int st = std::max(0, t - k);
                            uint64_t weight = static_cast<uint64_t>(w - k);
                            s += weight * static_cast<uint64_t>(L.val[st * PANEL_N + j]);
                        }
                        uint32_t v = mod_mul(static_cast<uint32_t>(s % p), inv_denom, p);
                        cur.val[t * PANEL_N + j] = v;
                        cur.pm1[t * PANEL_N + j] = v % (p - 1U);
                    }
                }
                break;
            }
            case OP_CS_MEAN: {
                const PanelBuf& L = work[nd.left];
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    uint64_t s = 0ULL;
                    for (int j = 0; j < PANEL_N; ++j) s += L.val[t * PANEL_N + j];
                    uint32_t m = mod_mul(static_cast<uint32_t>(s % p), inv_n, p);
                    for (int j = 0; j < PANEL_N; ++j) {
                        cur.val[t * PANEL_N + j] = m;
                        cur.pm1[t * PANEL_N + j] = m % (p - 1U);
                    }
                }
                break;
            }
            case OP_CS_DEMEAN: {
                const PanelBuf& L = work[nd.left];
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    uint64_t s = 0ULL;
                    for (int j = 0; j < PANEL_N; ++j) s += L.val[t * PANEL_N + j];
                    uint32_t m = mod_mul(static_cast<uint32_t>(s % p), inv_n, p);
                    for (int j = 0; j < PANEL_N; ++j) {
                        uint32_t d = mod_sub(L.val[t * PANEL_N + j], m, p);
                        cur.val[t * PANEL_N + j] = d;
                        cur.pm1[t * PANEL_N + j] = d % (p - 1U);
                    }
                }
                break;
            }
            case OP_CS_ZSCORE: {
                const PanelBuf& L = work[nd.left];
                uint32_t d_row[PANEL_N], p_proj[PANEL_N], p_canon[PANEL_N];
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    uint32_t orient = 1U;
                    bool is_zero = false;
                    compute_cs_projective_row(&L.val[t * PANEL_N], p, inv_n, d_row, p_proj, p_canon, orient, is_zero);
                    if (is_zero) {
                        for (int j = 0; j < PANEL_N; ++j) {
                            cur.val[t * PANEL_N + j] = 0U;
                            cur.pm1[t * PANEL_N + j] = 0U;
                        }
                    } else {
                        // Hash p_proj (which is strictly invariant to ALL nonzero scalar multiples c != 0 AND shifts +b!)
                        uint64_t h = 0x243F6A8885A308D3ULL;
                        for (int j = 0; j < PANEL_N; ++j) {
                            h = splitmix64(h ^ static_cast<uint64_t>(p_proj[j]));
                        }
                        uint32_t z_tag = uninterpreted_hp(OP_CS_ZSCORE, static_cast<uint32_t>(h % p), p);
                        uint32_t signed_tag = mod_mul(orient, z_tag, p);
                        for (int j = 0; j < PANEL_N; ++j) {
                            uint32_t v = mod_mul(signed_tag, p_proj[j], p);
                            cur.val[t * PANEL_N + j] = v;
                            cur.pm1[t * PANEL_N + j] = v % (p - 1U);
                        }
                    }
                }
                break;
            }
            case OP_CS_RANK: {
                const PanelBuf& L = work[nd.left];
                uint32_t d_row[PANEL_N], p_proj[PANEL_N], p_canon[PANEL_N];
                const uint32_t half_fp = rational_to_fp(1, 2, p, dummy_dz);
                for (int t = 0; t < PANEL_T_TOT; ++t) {
                    uint32_t orient = 1U;
                    bool is_zero = false;
                    compute_cs_projective_row(&L.val[t * PANEL_N], p, inv_n, d_row, p_proj, p_canon, orient, is_zero);
                    if (is_zero) {
                        for (int j = 0; j < PANEL_N; ++j) {
                            cur.val[t * PANEL_N + j] = half_fp;
                            cur.pm1[t * PANEL_N + j] = half_fp % (p - 1U);
                        }
                    } else {
                        uint64_t h = 0x13198A2E03707344ULL;
                        for (int j = 0; j < PANEL_N; ++j) {
                            h = splitmix64(h ^ static_cast<uint64_t>(p_proj[j]));
                        }
                        uint32_t base_digest = static_cast<uint32_t>(h % p);
                        // Ensure zero-sum centered deviations delta_j so CSRank(-X) == 1 - CSRank(X) holds identically!
                        // Look: if CSRank(X)_j = 1/2 + orient * delta_j (with sum_j delta_j = 0 mod p), then:
                        //   CSRank(-X)_j = 1/2 - orient * delta_j = 1 - (1/2 + orient * delta_j) = 1 - CSRank(X)_j !!
                        // AND CSRank(X + b)_j = CSRank(X)_j !!
                        // AND CSDemean(CSRank(c * X + b))_j = +- delta_j !!
                        uint64_t sum_raw = 0ULL;
                        uint32_t raw_r[PANEL_N];
                        for (int j = 0; j < PANEL_N; ++j) {
                            raw_r[j] = uninterpreted_hp(OP_CS_RANK + j * 31, base_digest, p);
                            sum_raw += raw_r[j];
                        }
                        uint32_t mean_r = mod_mul(static_cast<uint32_t>(sum_raw % p), inv_n, p);
                        for (int j = 0; j < PANEL_N; ++j) {
                            uint32_t centered = mod_sub(raw_r[j], mean_r, p);
                            uint32_t oriented_dev = mod_mul(orient, centered, p);
                            uint32_t r_val = mod_add(half_fp, oriented_dev, p);
                            cur.val[t * PANEL_N + j] = r_val;
                            cur.pm1[t * PANEL_N + j] = r_val % (p - 1U);
                        }
                    }
                }
                break;
            }
            default: {
                for (int i = 0; i < PANEL_TOT_SZ; ++i) {
                    cur.val[i] = 0U;
                    cur.pm1[i] = 0U;
                }
                break;
            }
        }
    }

    const PanelBuf& root = work[root_idx];
    const int offset = PANEL_T_HIST * PANEL_N;
    std::memcpy(out_active, &root.val[offset], PANEL_ACT_SZ * sizeof(uint32_t));
}

// Projective normalization over active slice [0..63]:
//   mode 0: exact values y_m
//   mode 1: projective scale/sign invariant y_m * (y_anchor)^(p-2) mod p
//   mode 2: cross-sectional shift + projective scale/sign invariant (CSDemean(y) / CSDemean(y)_anchor mod p)
static uint64_t normalize_and_digest(uint32_t* active,
                                     uint32_t p,
                                     int32_t norm_mode,
                                     uint32_t& sample_val) noexcept {
    bool dummy_dz = false;
    if (norm_mode == 2) {
        const uint32_t inv_n = mod_inv(PANEL_N, p, dummy_dz);
        for (int t = 0; t < PANEL_T_ACT; ++t) {
            uint64_t s = 0ULL;
            for (int j = 0; j < PANEL_N; ++j) s += active[t * PANEL_N + j];
            uint32_t m = mod_mul(static_cast<uint32_t>(s % p), inv_n, p);
            for (int j = 0; j < PANEL_N; ++j) {
                active[t * PANEL_N + j] = mod_sub(active[t * PANEL_N + j], m, p);
            }
        }
    }

    if (norm_mode == 1 || norm_mode == 2) {
        int anchor = -1;
        for (int i = 0; i < PANEL_ACT_SZ; ++i) {
            if (active[i] != 0U) {
                anchor = i;
                break;
            }
        }
        if (anchor < 0) {
            sample_val = 0U;
            return 0ULL; // Canonical zero polynomial digest
        }
        uint32_t inv_anchor = mod_inv(active[anchor], p, dummy_dz);
        for (int i = 0; i < PANEL_ACT_SZ; ++i) {
            active[i] = mod_mul(active[i], inv_anchor, p);
        }
        sample_val = (anchor + 1 < PANEL_ACT_SZ) ? active[anchor + 1] : active[anchor];
    } else {
        sample_val = active[0];
    }

    uint64_t digest = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(p);
    for (int i = 0; i < PANEL_ACT_SZ; ++i) {
        digest = splitmix64(digest ^ (static_cast<uint64_t>(active[i]) + (static_cast<uint64_t>(i) << 32)));
    }
    if (digest == 0ULL) digest = 1ULL; // Reserve 0 strictly for zero polynomial in projective mode
    return digest;
}

// ----------------------------------------------------------------------------
// Multi-Level Tensor muGraph Evaluator (Mirage OSDI'25)
// ----------------------------------------------------------------------------
struct TensorBuf {
    int32_t rows = 0;
    int32_t cols = 0;
    std::vector<uint32_t> val;
    std::vector<uint32_t> pm1;
};

static inline uint32_t broadcast_at(const TensorBuf& T, int32_t r, int32_t c, bool use_pm1) noexcept {
    int32_t rr = (T.rows == 1) ? 0 : r;
    int32_t cc = (T.cols == 1) ? 0 : c;
    const std::vector<uint32_t>& arr = use_pm1 ? T.pm1 : T.val;
    return arr[rr * T.cols + cc];
}

static void eval_tensor_mugraph_on_prime(const MirageTensorOp* ops,
                                         int32_t num_ops,
                                         int32_t out_idx,
                                         uint32_t p,
                                         uint64_t seed,
                                         TensorBuf& result_out,
                                         bool& div_zero) {
    std::vector<TensorBuf> bufs(num_ops);
    const uint32_t g = (p == P1) ? G1 : G2;
    bool dummy_dz = false;

    for (int32_t idx = 0; idx < num_ops; ++idx) {
        const MirageTensorOp& op = ops[idx];
        TensorBuf& B = bufs[idx];
        B.rows = op.out_rows;
        B.cols = op.out_cols;
        const int32_t sz = B.rows * B.cols;
        B.val.resize(sz, 0U);
        B.pm1.resize(sz, 0U);

        switch (op.op) {
            case TOP_INPUT: {
                uint64_t key = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(op.p0) + 1U) * 0x9E3779B97F4A7C15ULL)
                                    ^ (static_cast<uint64_t>(p) * 0xD6E8FEB86659FD93ULL);
                for (int32_t i = 0; i < sz; ++i) {
                    uint64_t h = splitmix64(key + static_cast<uint64_t>(i));
                    uint32_t v = static_cast<uint32_t>((h % static_cast<uint64_t>(p - 2U)) + 1U);
                    B.val[i] = v;
                    B.pm1[i] = v % (p - 1U);
                }
                break;
            }
            case TOP_CONST_SCALAR: {
                uint32_t cv   = rational_to_fp(op.const_num, op.const_den, p, div_zero);
                uint32_t cpm1 = rational_to_fp(op.const_num, op.const_den, p - 1U, dummy_dz);
                std::fill(B.val.begin(), B.val.end(), cv);
                std::fill(B.pm1.begin(), B.pm1.end(), cpm1);
                break;
            }
            case TOP_ADD:
            case TOP_SUB:
            case TOP_MUL:
            case TOP_DIV: {
                const TensorBuf& X = bufs[op.in0];
                const TensorBuf& Y = bufs[op.in1];
                for (int32_t r = 0; r < B.rows; ++r) {
                    for (int32_t c = 0; c < B.cols; ++c) {
                        uint32_t xv = broadcast_at(X, r, c, false);
                        uint32_t yv = broadcast_at(Y, r, c, false);
                        uint32_t xp = broadcast_at(X, r, c, true);
                        uint32_t yp = broadcast_at(Y, r, c, true);
                        uint32_t rv = 0U, rp = 0U;
                        if (op.op == TOP_ADD) {
                            rv = mod_add(xv, yv, p);
                            rp = mod_add(xp, yp, p - 1U);
                        } else if (op.op == TOP_SUB) {
                            rv = mod_sub(xv, yv, p);
                            rp = mod_sub(xp, yp, p - 1U);
                        } else if (op.op == TOP_MUL) {
                            rv = mod_mul(xv, yv, p);
                            rp = static_cast<uint32_t>((static_cast<uint64_t>(xp) * static_cast<uint64_t>(yp)) % (p - 1U));
                        } else {
                            uint32_t inv_y = mod_inv(yv, p, div_zero);
                            rv = mod_mul(xv, inv_y, p);
                            rp = rv % (p - 1U);
                        }
                        B.val[r * B.cols + c] = rv;
                        B.pm1[r * B.cols + c] = rp;
                    }
                }
                break;
            }
            case TOP_NEG: {
                const TensorBuf& X = bufs[op.in0];
                for (int32_t i = 0; i < sz; ++i) {
                    B.val[i] = mod_neg(X.val[i], p);
                    B.pm1[i] = mod_neg(X.pm1[i], p - 1U);
                }
                break;
            }
            case TOP_MATMUL: {
                const TensorBuf& A = bufs[op.in0];
                const TensorBuf& W = bufs[op.in1];
                const int32_t M = A.rows;
                const int32_t K = A.cols;
                const int32_t N = W.cols;
                for (int32_t m = 0; m < M; ++m) {
                    for (int32_t n = 0; n < N; ++n) {
                        __uint128_t acc_p   = 0;
                        __uint128_t acc_pm1 = 0;
                        for (int32_t k = 0; k < K; ++k) {
                            acc_p   += static_cast<__uint128_t>(A.val[m * K + k]) * static_cast<__uint128_t>(W.val[k * N + n]);
                            acc_pm1 += static_cast<__uint128_t>(A.pm1[m * K + k]) * static_cast<__uint128_t>(W.pm1[k * N + n]);
                        }
                        B.val[m * N + n] = static_cast<uint32_t>(acc_p % static_cast<__uint128_t>(p));
                        B.pm1[m * N + n] = static_cast<uint32_t>(acc_pm1 % static_cast<__uint128_t>(p - 1U));
                    }
                }
                break;
            }
            case TOP_SLICE: {
                const TensorBuf& X = bufs[op.in0];
                int32_t r0 = op.p0, r1 = op.p1, c0 = op.p2, c1 = op.p3;
                for (int32_t r = r0; r < r1; ++r) {
                    for (int32_t c = c0; c < c1; ++c) {
                        int32_t dr = r - r0;
                        int32_t dc = c - c0;
                        if (r >= 0 && r < X.rows && c >= 0 && c < X.cols && dr < B.rows && dc < B.cols) {
                            B.val[dr * B.cols + dc] = X.val[r * X.cols + c];
                            B.pm1[dr * B.cols + dc] = X.pm1[r * X.cols + c];
                        }
                    }
                }
                break;
            }
            case TOP_CONCAT_ROWS: {
                const TensorBuf& X = bufs[op.in0];
                const TensorBuf& Y = bufs[op.in1];
                for (int32_t r = 0; r < X.rows; ++r) {
                    for (int32_t c = 0; c < B.cols; ++c) {
                        B.val[r * B.cols + c] = X.val[r * X.cols + c];
                        B.pm1[r * B.cols + c] = X.pm1[r * X.cols + c];
                    }
                }
                for (int32_t r = 0; r < Y.rows; ++r) {
                    for (int32_t c = 0; c < B.cols; ++c) {
                        B.val[(X.rows + r) * B.cols + c] = Y.val[r * Y.cols + c];
                        B.pm1[(X.rows + r) * B.cols + c] = Y.pm1[r * Y.cols + c];
                    }
                }
                break;
            }
            case TOP_CONCAT_COLS: {
                const TensorBuf& X = bufs[op.in0];
                const TensorBuf& Y = bufs[op.in1];
                for (int32_t r = 0; r < B.rows; ++r) {
                    for (int32_t c = 0; c < X.cols; ++c) {
                        B.val[r * B.cols + c] = X.val[r * X.cols + c];
                        B.pm1[r * B.cols + c] = X.pm1[r * X.cols + c];
                    }
                    for (int32_t c = 0; c < Y.cols; ++c) {
                        B.val[r * B.cols + (X.cols + c)] = Y.val[r * Y.cols + c];
                        B.pm1[r * B.cols + (X.cols + c)] = Y.pm1[r * Y.cols + c];
                    }
                }
                break;
            }
            case TOP_REDUCE_SUM_COLS:
            case TOP_REDUCE_MEAN_COLS: {
                const TensorBuf& X = bufs[op.in0];
                uint32_t inv_k = (op.op == TOP_REDUCE_MEAN_COLS)
                                 ? mod_inv(static_cast<uint32_t>(X.cols), p, div_zero)
                                 : 1U;
                for (int32_t r = 0; r < X.rows; ++r) {
                    uint64_t sp = 0ULL, spm1 = 0ULL;
                    for (int32_t c = 0; c < X.cols; ++c) {
                        sp   += X.val[r * X.cols + c];
                        spm1 += X.pm1[r * X.cols + c];
                    }
                    uint32_t v = mod_mul(static_cast<uint32_t>(sp % p), inv_k, p);
                    B.val[r] = v;
                    B.pm1[r] = (op.op == TOP_REDUCE_SUM_COLS)
                               ? static_cast<uint32_t>(spm1 % (p - 1U))
                               : (v % (p - 1U));
                }
                break;
            }
            case TOP_EXP_HOM: {
                const TensorBuf& X = bufs[op.in0];
                for (int32_t i = 0; i < sz; ++i) {
                    B.val[i] = mod_pow(g, X.pm1[i], p);
                    B.pm1[i] = B.val[i] % (p - 1U);
                }
                break;
            }
            case TOP_UNINTERP: {
                const TensorBuf& X = bufs[op.in0];
                for (int32_t i = 0; i < sz; ++i) {
                    B.val[i] = uninterpreted_hp(op.p0, X.val[i], p);
                    B.pm1[i] = B.val[i] % (p - 1U);
                }
                break;
            }
            case TOP_TRANSPOSE: {
                const TensorBuf& X = bufs[op.in0];
                for (int32_t r = 0; r < X.rows; ++r) {
                    for (int32_t c = 0; c < X.cols; ++c) {
                        B.val[c * X.rows + r] = X.val[r * X.cols + c];
                        B.pm1[c * X.rows + r] = X.pm1[r * X.cols + c];
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    result_out = std::move(bufs[out_idx]);
}

} // namespace mirage_fp

// ============================================================================
// Exported C API Functions for Python ctypes
// ============================================================================
MIRAGE_API uint32_t mirage_get_prime1() { return mirage_fp::P1; }
MIRAGE_API uint32_t mirage_get_prime2() { return mirage_fp::P2; }

MIRAGE_API uint32_t mirage_mod_inv_test(uint32_t a, uint32_t p) {
    bool dz = false;
    return mirage_fp::mod_inv(a, p, dz);
}

MIRAGE_API uint32_t mirage_mod_mul_test(uint32_t a, uint32_t b, uint32_t p) {
    return mirage_fp::mod_mul(a, b, p);
}

MIRAGE_API int32_t mirage_batch_ast_fingerprints(
    const MirageAstNode* all_nodes,
    const int32_t* graph_offsets,
    const int32_t* graph_lengths,
    const int32_t* graph_roots,
    int32_t num_graphs,
    int32_t norm_mode,
    uint64_t seed1,
    uint64_t seed2,
    uint64_t* out_fp_hi,
    uint64_t* out_fp_lo,
    uint32_t* out_sample_p1,
    uint32_t* out_sample_p2,
    int32_t* out_status)
{
    if (!all_nodes || !graph_offsets || !graph_lengths || !graph_roots ||
        !out_fp_hi || !out_fp_lo || !out_status || num_graphs < 0) {
        return -1;
    }

    std::vector<mirage_fp::PanelBuf> work1(64);
    std::vector<mirage_fp::PanelBuf> work2(64);
    uint32_t act1[mirage_fp::PANEL_ACT_SZ];
    uint32_t act2[mirage_fp::PANEL_ACT_SZ];

    for (int32_t g = 0; g < num_graphs; ++g) {
        const MirageAstNode* g_nodes = all_nodes + graph_offsets[g];
        int32_t len  = graph_lengths[g];
        int32_t root = graph_roots[g];
        bool dz1 = false, dz2 = false;

        mirage_fp::eval_ast_on_prime(g_nodes, len, root, mirage_fp::P1, seed1, work1, act1, dz1);
        mirage_fp::eval_ast_on_prime(g_nodes, len, root, mirage_fp::P2, seed2, work2, act2, dz2);

        uint32_t s1 = 0U, s2 = 0U;
        out_fp_hi[g] = mirage_fp::normalize_and_digest(act1, mirage_fp::P1, norm_mode, s1);
        out_fp_lo[g] = mirage_fp::normalize_and_digest(act2, mirage_fp::P2, norm_mode, s2);
        if (out_sample_p1) out_sample_p1[g] = s1;
        if (out_sample_p2) out_sample_p2[g] = s2;
        out_status[g] = (dz1 || dz2) ? 1 : 0;
    }
    return 0;
}

MIRAGE_API int32_t mirage_eval_single_ast_panel(
    const MirageAstNode* nodes,
    int32_t num_nodes,
    int32_t root_idx,
    int32_t norm_mode,
    uint64_t seed1,
    uint64_t seed2,
    uint32_t* out_active_p1, // length 64
    uint32_t* out_active_p2, // length 64
    uint64_t* out_fp_hi,
    uint64_t* out_fp_lo)
{
    if (!nodes || num_nodes <= 0 || root_idx < 0 || root_idx >= num_nodes) return -1;
    std::vector<mirage_fp::PanelBuf> work1(num_nodes);
    std::vector<mirage_fp::PanelBuf> work2(num_nodes);
    bool dz1 = false, dz2 = false;

    mirage_fp::eval_ast_on_prime(nodes, num_nodes, root_idx, mirage_fp::P1, seed1, work1, out_active_p1, dz1);
    mirage_fp::eval_ast_on_prime(nodes, num_nodes, root_idx, mirage_fp::P2, seed2, work2, out_active_p2, dz2);

    uint32_t s1 = 0U, s2 = 0U;
    *out_fp_hi = mirage_fp::normalize_and_digest(out_active_p1, mirage_fp::P1, norm_mode, s1);
    *out_fp_lo = mirage_fp::normalize_and_digest(out_active_p2, mirage_fp::P2, norm_mode, s2);
    return (dz1 || dz2) ? 1 : 0;
}

MIRAGE_API int32_t mirage_verify_tensor_mugraph_pair(
    const MirageTensorOp* ops_a,
    int32_t num_ops_a,
    int32_t out_idx_a,
    const MirageTensorOp* ops_b,
    int32_t num_ops_b,
    int32_t out_idx_b,
    uint64_t seed1,
    uint64_t seed2,
    int32_t* out_is_equiv,
    int32_t* out_mismatches_p1,
    int32_t* out_mismatches_p2,
    int32_t* out_total_elems)
{
    if (!ops_a || !ops_b || num_ops_a <= 0 || num_ops_b <= 0) return -1;

    mirage_fp::TensorBuf res_a1, res_b1, res_a2, res_b2;
    bool dz = false;
    mirage_fp::eval_tensor_mugraph_on_prime(ops_a, num_ops_a, out_idx_a, mirage_fp::P1, seed1, res_a1, dz);
    mirage_fp::eval_tensor_mugraph_on_prime(ops_b, num_ops_b, out_idx_b, mirage_fp::P1, seed1, res_b1, dz);

    mirage_fp::eval_tensor_mugraph_on_prime(ops_a, num_ops_a, out_idx_a, mirage_fp::P2, seed2, res_a2, dz);
    mirage_fp::eval_tensor_mugraph_on_prime(ops_b, num_ops_b, out_idx_b, mirage_fp::P2, seed2, res_b2, dz);

    if (res_a1.rows != res_b1.rows || res_a1.cols != res_b1.cols) {
        *out_is_equiv = 0;
        *out_mismatches_p1 = -1;
        *out_mismatches_p2 = -1;
        *out_total_elems = 0;
        return 0;
    }

    int32_t tot = res_a1.rows * res_a1.cols;
    int32_t mm1 = 0, mm2 = 0;
    for (int32_t i = 0; i < tot; ++i) {
        if (res_a1.val[i] != res_b1.val[i]) ++mm1;
        if (res_a2.val[i] != res_b2.val[i]) ++mm2;
    }

    *out_total_elems   = tot;
    *out_mismatches_p1 = mm1;
    *out_mismatches_p2 = mm2;
    *out_is_equiv      = (mm1 == 0 && mm2 == 0 && !dz) ? 1 : 0;
    return dz ? 1 : 0;
}
