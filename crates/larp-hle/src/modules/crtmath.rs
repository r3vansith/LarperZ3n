//! Leaf AVX2/FMA single-precision math overrides for `api-ms-win-crt-math-*`
//! and `ucrtbase.dll`.
//!
//! Profiling `game_scarlett_master.exe` under Proton on AMD Zen 3 (5800X3D)
//! showed `ucrtbase.dll` taking ~0.38% of total CPU — 95% of it directly on
//! `title-main` — inside scalar `f32` math (`exp2f`, `atanf`, `log2f`,
//! `atan2f`, `cosf`, `sinf`, `fmodf`, `powf`, `acosf`, `tanf`). Wine's
//! `ucrtbase.dll` is compiled for baseline SSE2 without AVX/FMA, using full
//! register-saving prologues, stack frames, and store-to-load stack spills.
//!
//! Evaluating the core range reduction and polynomials in `f64` with FMA
//! (`vfmadd213sd`) gives both higher throughput (zero stack frame, no table
//! lookups, fewer polynomial terms) and <= 1 ULP accuracy across the entire
//! IEEE-754 `f32` domain while avoiding AVX-SSE transition penalties.
//!
//! Exports are only registered when the CPU reports both `avx2` and `fma` at
//! runtime. Set `LARP_FAST_MATH=0` (or `off`) to fall back to host `ucrtbase`.

use crate::HleModule;

#[cfg(target_arch = "x86_64")]
mod fma {
    use std::f64::consts::{FRAC_1_PI, FRAC_PI_2, FRAC_PI_4, LN_2, LOG10_2, LOG2_E, PI};

    // High/low split of pi/2 for accurate Cody-Waite reduction up to |x| < 2^20.
    // PI_2_HI has exact 33-bit significand so k * PI_2_HI is exact for |k| < 2^20.
    const PI_2_HI: f64 = 1.57079632673412561417e+00; // 0x3ff921fb_54400000
    const PI_2_LO: f64 = 6.07710050650619224932e-11; // 0x3dd0b461_1a626331
    const INV_PI_2: f64 = 2.0 * FRAC_1_PI;

    // 2^f Taylor coefficients on [-0.5, 0.5]: ln(2)^k / k!, max err < 2^-31.
    const EXP2_C1: f64 = 6.93147180559945309417e-01; // ln(2)
    const EXP2_C2: f64 = 2.40226506959100712334e-01; // ln(2)^2 / 2!
    const EXP2_C3: f64 = 5.55041086648215799531e-02; // ln(2)^3 / 3!
    const EXP2_C4: f64 = 9.61812910762847716198e-03; // ln(2)^4 / 4!
    const EXP2_C5: f64 = 1.33335581464284434234e-03; // ln(2)^5 / 5!
    const EXP2_C6: f64 = 1.54035303933816085564e-04; // ln(2)^6 / 6!
    const EXP2_C7: f64 = 1.52527338040598402800e-05; // ln(2)^7 / 7!
    const EXP2_C8: f64 = 1.32154867901443094884e-06; // ln(2)^8 / 8!

    /// Core 2^xd for |xd| < 150.0 (no NaN/Inf).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp2_f64_fast(xd: f64) -> f64 {
        let k = xd.round_ties_even();
        let f = xd - k;
        let f2 = f * f;
        let f4 = f2 * f2;
        let p01 = f.mul_add(EXP2_C1, 1.0);
        let p23 = f.mul_add(EXP2_C3, EXP2_C2);
        let p45 = f.mul_add(EXP2_C5, EXP2_C4);
        let p67 = f.mul_add(EXP2_C7, EXP2_C6);
        let p03 = f2.mul_add(p23, p01);
        let p47 = f2.mul_add(p67, p45);
        let poly = f4.mul_add(f4.mul_add(EXP2_C8, p47), p03);
        let ki = k as i64;
        let scale = f64::from_bits(((ki + 1023) as u64) << 52);
        scale * poly
    }

    #[cold]
    #[inline(never)]
    fn exp2f_special(x: f32) -> f32 {
        if x.is_nan() {
            x + x
        } else if x >= 128.0 {
            f32::INFINITY
        } else {
            0.0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn exp2f(x: f32) -> f32 {
        if (x.to_bits() & 0x7fff_ffff) >= 0x4316_0000 {
            return exp2f_special(x);
        }
        unsafe { exp2_f64_fast(x as f64) as f32 }
    }

    #[cold]
    #[inline(never)]
    fn expf_special(x: f32) -> f32 {
        if x.is_nan() {
            x + x
        } else if x >= 88.72284 {
            f32::INFINITY
        } else {
            0.0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn expf(x: f32) -> f32 {
        if (x.to_bits() & 0x7fff_ffff) >= 0x42d0_0000 {
            return expf_special(x);
        }
        unsafe { exp2_f64_fast((x as f64) * LOG2_E) as f32 }
    }

    /// Computes ln(x) in `f64` for a normal positive `f32` bit pattern `ux`
    /// (`0x0080_0000 <= ux < 0x7f80_0000`). Accurate to > 45 bits so `powf`
    /// also stays <= 1 ULP even for large exponents.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn ln_pos_normal(ux: u32) -> (i32, f64) {
        // Shift mantissa so m lies in [sqrt(0.5), sqrt(2)) and x == m * 2^k exactly.
        let adj = ux.wrapping_add(0x004a_fb0d);
        let k = ((adj >> 23) as i32) - 127;
        let m = f32::from_bits((adj & 0x007f_ffff) + 0x3f35_04f3) as f64;
        // u = (m - 1) / (m + 1), |u| <= 3 - 2*sqrt(2) ~= 0.17157.
        let u = (m - 1.0) / (m + 1.0);
        let u2 = u * u;
        let u4 = u2 * u2;
        let u8 = u4 * u4;
        // ln(m) = 2*u * (1 + u^2/3 + u^4/5 + ... + u^14/15), max err < 2^-46.
        let p01 = u2.mul_add(1.0 / 3.0, 1.0);
        let p23 = u2.mul_add(1.0 / 7.0, 1.0 / 5.0);
        let p45 = u2.mul_add(1.0 / 11.0, 1.0 / 9.0);
        let p67 = u2.mul_add(1.0 / 15.0, 1.0 / 13.0);
        let lo = u4.mul_add(p23, p01);
        let hi = u4.mul_add(p67, p45);
        let ln_m = (2.0 * u) * u8.mul_add(hi, lo);
        (k, ln_m)
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn log_special(x: f32, mode: u8) -> f32 {
        let ux = x.to_bits();
        if (ux & 0x7fff_ffff) == 0 {
            return f32::NEG_INFINITY;
        }
        if x.is_nan() {
            return x + x;
        }
        if (ux & 0x8000_0000) != 0 {
            return f32::NAN;
        }
        if ux == 0x7f80_0000 {
            return f32::INFINITY;
        }
        // Positive subnormal: scale up by 2^24 into normal range.
        let scaled = (x * 16_777_216.0_f32).to_bits();
        let (k, ln_m) = unsafe { ln_pos_normal(scaled) };
        let kf = (k - 24) as f64;
        match mode {
            0 => kf.mul_add(LN_2, ln_m) as f32,
            1 => ln_m.mul_add(LOG2_E, kf) as f32,
            _ => (ln_m.mul_add(LOG2_E, kf) * LOG10_2) as f32,
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn logf(x: f32) -> f32 {
        let ux = x.to_bits();
        if ux.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
            return unsafe { log_special(x, 0) };
        }
        let (k, ln_m) = unsafe { ln_pos_normal(ux) };
        (k as f64).mul_add(LN_2, ln_m) as f32
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn log2f(x: f32) -> f32 {
        let ux = x.to_bits();
        if ux.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
            return unsafe { log_special(x, 1) };
        }
        let (k, ln_m) = unsafe { ln_pos_normal(ux) };
        ln_m.mul_add(LOG2_E, k as f64) as f32
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn log10f(x: f32) -> f32 {
        let ux = x.to_bits();
        if ux.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
            return unsafe { log_special(x, 2) };
        }
        let (k, ln_m) = unsafe { ln_pos_normal(ux) };
        (ln_m.mul_add(LOG2_E, k as f64) * LOG10_2) as f32
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn powf_special(x: f32, y: f32) -> f32 {
        // IEEE-754 / C99 powf rules:
        // pow(x, +-0) = 1.0 (even if x is NaN)
        // pow(1.0, y) = 1.0 (even if y is NaN)
        if y == 0.0 || x == 1.0 {
            return 1.0;
        }
        if x.is_nan() || y.is_nan() {
            return x + y;
        }
        let ux = x.to_bits();
        let uy = y.to_bits();
        let y_is_int = y.trunc() == y;
        let y_is_odd_int = if y_is_int && (uy & 0x7fff_ffff) < 0x4b80_0000 {
            ((y as i32) & 1) != 0
        } else {
            false
        };

        // y == +-inf
        if (uy & 0x7fff_ffff) == 0x7f80_0000 {
            let ax = x.abs();
            if ax == 1.0 {
                return 1.0;
            }
            return if (ax > 1.0) == (y > 0.0) {
                f32::INFINITY
            } else {
                0.0
            };
        }
        // x == +-0
        if (ux & 0x7fff_ffff) == 0 {
            let neg = (ux & 0x8000_0000) != 0 && y_is_odd_int;
            let res = if y < 0.0 { f32::INFINITY } else { 0.0 };
            return if neg { -res } else { res };
        }
        // x == +-inf
        if (ux & 0x7fff_ffff) == 0x7f80_0000 {
            let neg = (ux & 0x8000_0000) != 0 && y_is_odd_int;
            let res = if y > 0.0 { f32::INFINITY } else { 0.0 };
            return if neg { -res } else { res };
        }

        // Negative finite x: only defined for integer y.
        let sign_flip = if (ux & 0x8000_0000) != 0 {
            if !y_is_int {
                return f32::NAN;
            }
            y_is_odd_int
        } else {
            false
        };

        let ax = x.abs();
        let aux = ax.to_bits();
        let (k, ln_m) = if aux < 0x0080_0000 {
            let (ks, lm) = unsafe { ln_pos_normal((ax * 16_777_216.0_f32).to_bits()) };
            (ks - 24, lm)
        } else {
            unsafe { ln_pos_normal(aux) }
        };
        let prod = (y as f64) * ln_m.mul_add(LOG2_E, k as f64);
        let mag = if prod >= 128.0 {
            f32::INFINITY
        } else if prod <= -150.0 {
            0.0
        } else {
            unsafe { exp2_f64_fast(prod) as f32 }
        };
        if sign_flip { -mag } else { mag }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn powf(x: f32, y: f32) -> f32 {
        let ux = x.to_bits();
        let uy = y.to_bits();
        // Fast path: positive normal x and finite non-zero y.
        if ux.wrapping_sub(0x0080_0000) >= 0x7f00_0000 || (uy & 0x7fff_ffff) >= 0x7f80_0000 {
            return unsafe { powf_special(x, y) };
        }
        let (k, ln_m) = unsafe { ln_pos_normal(ux) };
        let prod = (y as f64) * ln_m.mul_add(LOG2_E, k as f64);
        if prod.abs() >= 150.0 {
            return if prod > 0.0 { f32::INFINITY } else { 0.0 };
        }
        unsafe { exp2_f64_fast(prod) as f32 }
    }

    // --- Trig (`sinf`, `cosf`, `tanf`) ---

    // 2/pi mantissa words (MSB first, 24 bits per word) for exact Payne-Hanek
    // range reduction on huge inputs |x| >= 2^20.
    const TWO_OVER_PI_24: [u32; 10] = [
        0xa2f983, 0x6e4e44, 0x1529fc, 0x2757d1, 0xf534dd, 0xc0db62, 0x95993c, 0x439041, 0xfe5163,
        0xabdebb,
    ];

    #[cold]
    #[inline(never)]
    fn payne_hanek_f32(x: f32) -> (f64, i32) {
        let ux = x.to_bits();
        let sign = (ux >> 31) != 0;
        let exp = ((ux >> 23) & 0xff) as i32 - 127; // >= 20
        let mant = ((ux & 0x007f_ffff) | 0x0080_0000) as u64; // 24-bit significand

        // x = mant * 2^(exp - 23). We want (x * 2/pi) mod 4.
        // Bit position in 2/pi binary expansion where mant's LSB aligns:
        // shift = exp - 23 >= -3. Since exp >= 20, bit_offset = exp - 23 >= -3.
        // Word index w = max(0, (exp - 23) / 24) - 1, pull 4 consecutive 24-bit words
        // into a 96-bit window around the integer/fraction boundary.
        let shift = exp - 23; // >= -3
        // Build 128-bit product of `mant` with 4 words of 2/pi starting at bit `base_bit`.
        let w0 = if shift >= 2 { ((shift - 2) / 24) as usize } else { 0 };
        let base_bit = (w0 as i32) * 24;
        // 4 words = 96 bits representing 2/pi * 2^(base_bit + 96)
        let mut p: u128 = 0;
        for i in 0..4 {
            let word = TWO_OVER_PI_24.get(w0 + i).copied().unwrap_or(0) as u128;
            p = (p << 24) | word;
        }
        // Value of p is approx (2/pi) * 2^(base_bit + 96) (mod integer part above base_bit).
        // Multiply by mant (24 bits) -> up to 120 bits.
        // Exact value of (|x| * 2/pi) = (mant * p) * 2^(shift - base_bit - 96).
        // Include carry from the 5th word so all `frac_bits` (>= 71) are exact
        // even for the worst-case f32 near-multiples of pi/2 (~29 bits cancellation).
        let w4 = TWO_OVER_PI_24.get(w0 + 4).copied().unwrap_or(0) as u128;
        let prod = (mant as u128) * p + (((mant as u128) * w4) >> 24);
        let frac_bits = (base_bit + 96 - shift) as u32;
        // Quadrant is bits [frac_bits + 1 : frac_bits], fraction is bits [frac_bits - 1 : 0].
        let q_raw = ((prod >> frac_bits) & 3) as i32;
        let frac_mask = (1u128 << frac_bits) - 1;
        let frac_u = prod & frac_mask;
        // Convert top 64 bits of fraction to f64 in [0, 1).
        let top64 = if frac_bits >= 64 {
            (frac_u >> (frac_bits - 64)) as u64
        } else {
            (frac_u << (64 - frac_bits)) as u64
        };
        // Wrap [0.5, 1) -> [-0.5, 0) in exact signed 64-bit integer arithmetic
        // before converting to f64 so near-multiples of pi/2 keep full precision.
        let mut q = q_raw;
        let signed_frac = top64 as i64;
        if signed_frac < 0 {
            q = (q + 1) & 3;
        }
        let mut r = (signed_frac as f64) * (5.42101086242752217004e-20 * FRAC_PI_2);
        if sign {
            r = -r;
            q = (-q) & 3;
        }
        (r, q)
    }

    // sin(r) on [-pi/4, pi/4]: r * (1 - r^2/3! + r^4/5! - r^6/7! + r^8/9! - r^10/11!)
    const SIN_C1: f64 = -1.66666666666666657415e-01; // -1/6
    const SIN_C2: f64 = 8.33333333333333321769e-03;  // +1/120
    const SIN_C3: f64 = -1.98412698412698412525e-04; // -1/5040
    const SIN_C4: f64 = 2.75573192239858925129e-06;  // +1/362880
    const SIN_C5: f64 = -2.50521083854417202246e-08; // -1/39916800

    // cos(r) on [-pi/4, pi/4]: 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - r^10/10!
    const COS_C1: f64 = -5.00000000000000000000e-01; // -1/2
    const COS_C2: f64 = 4.16666666666666643537e-02;  // +1/24
    const COS_C3: f64 = -1.38888888888888894192e-03; // -1/720
    const COS_C4: f64 = 2.48015873015873015656e-05;  // +1/40320
    const COS_C5: f64 = -2.75573192239858882759e-07; // -1/3628800

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sin_poly(r: f64, r2: f64) -> f64 {
        let r4 = r2 * r2;
        let p01 = r2.mul_add(SIN_C1, 1.0);
        let p23 = r2.mul_add(SIN_C3, SIN_C2);
        let p45 = r2.mul_add(SIN_C5, SIN_C4);
        r * r4.mul_add(r4.mul_add(p45, p23), p01)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cos_poly(r2: f64) -> f64 {
        let r4 = r2 * r2;
        let p01 = r2.mul_add(COS_C1, 1.0);
        let p23 = r2.mul_add(COS_C3, COS_C2);
        let p45 = r2.mul_add(COS_C5, COS_C4);
        r4.mul_add(r4.mul_add(p45, p23), p01)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn trig_reduce(x: f32) -> (f64, i32) {
        let xd = x as f64;
        let kf = (xd * INV_PI_2).round_ties_even();
        let r = (-kf).mul_add(PI_2_HI, xd);
        let r = (-kf).mul_add(PI_2_LO, r);
        (r, kf as i64 as i32)
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn trig_huge(x: f32, kind: u8) -> f32 {
        if (x.to_bits() & 0x7fff_ffff) >= 0x7f80_0000 {
            return x - x; // NaN for Inf and NaN
        }
        let (r, q) = payne_hanek_f32(x);
        let r2 = r * r;
        match kind {
            0 => {
                let v = if (q & 1) == 0 {
                    unsafe { sin_poly(r, r2) }
                } else {
                    unsafe { cos_poly(r2) }
                };
                (if (q & 2) != 0 { -v } else { v }) as f32
            }
            1 => {
                let q1 = q + 1;
                let v = if (q1 & 1) == 0 {
                    unsafe { sin_poly(r, r2) }
                } else {
                    unsafe { cos_poly(r2) }
                };
                (if (q1 & 2) != 0 { -v } else { v }) as f32
            }
            _ => {
                let s = unsafe { sin_poly(r, r2) };
                let c = unsafe { cos_poly(r2) };
                (if (q & 1) == 0 { s / c } else { -c / s }) as f32
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sinf(x: f32) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax >= 0x4980_0000 {
            return unsafe { trig_huge(x, 0) };
        }
        if ax < 0x3980_0000 {
            // Preserve exact -0.0 and tiny subnormal x where sin(x) == x in f32.
            return x;
        }
        let (r, q) = unsafe { trig_reduce(x) };
        let r2 = r * r;
        let v = if (q & 1) == 0 {
            unsafe { sin_poly(r, r2) }
        } else {
            unsafe { cos_poly(r2) }
        };
        (if (q & 2) != 0 { -v } else { v }) as f32
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn cosf(x: f32) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax >= 0x4980_0000 {
            return unsafe { trig_huge(x, 1) };
        }
        let (r, q) = unsafe { trig_reduce(x) };
        let q1 = q + 1;
        let r2 = r * r;
        let v = if (q1 & 1) == 0 {
            unsafe { sin_poly(r, r2) }
        } else {
            unsafe { cos_poly(r2) }
        };
        (if (q1 & 2) != 0 { -v } else { v }) as f32
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn tanf(x: f32) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        if ax >= 0x4980_0000 {
            return unsafe { trig_huge(x, 2) };
        }
        if ax < 0x3980_0000 {
            return x;
        }
        let (r, q) = unsafe { trig_reduce(x) };
        let r2 = r * r;
        let s = unsafe { sin_poly(r, r2) };
        let c = unsafe { cos_poly(r2) };
        (if (q & 1) == 0 { s / c } else { -c / s }) as f32
    }

    // --- Inverse trig (`atanf`, `atan2f`, `asinf`, `acosf`) ---

    // tan(pi/8) = sqrt(2) - 1, used to fold [0, 1] into [-tan(pi/8), tan(pi/8)].
    const TAN_PI_8: f64 = 4.14213562373095048802e-01;

    /// Computes atan(a) in `f64` for `a >= 0` finite. Max error < 2^-33.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn atan_pos_f64(a: f64) -> f64 {
        // Reduce into [-tan(pi/8), tan(pi/8)] (~= [-0.4142, 0.4142]):
        //   a > 2.41421356 (tan(3*pi/8)): z = -1/a,           base = pi/2
        //   a > 0.41421356 (tan(pi/8)):   z = (a - 1)/(a + 1), base = pi/4
        //   else:                         z = a,               base = 0
        let (z, base) = if a > 2.41421356237309504880 {
            (-1.0 / a, FRAC_PI_2)
        } else if a > TAN_PI_8 {
            ((a - 1.0) / (a + 1.0), FRAC_PI_4)
        } else {
            (a, 0.0)
        };
        // Taylor series on |z| <= 0.4142: z * (1 - z^2/3 + z^4/5 - ... + z^20/21).
        // Using 11 terms gives |0.4142|^23 / 23 ~= 6.7e-11 < 2^-33.
        let z2 = z * z;
        let z4 = z2 * z2;
        let z8 = z4 * z4;
        let p01 = z2.mul_add(-1.0 / 3.0, 1.0);
        let p23 = z2.mul_add(-1.0 / 7.0, 1.0 / 5.0);
        let p45 = z2.mul_add(-1.0 / 11.0, 1.0 / 9.0);
        let p67 = z2.mul_add(-1.0 / 15.0, 1.0 / 13.0);
        let p89 = z2.mul_add(-1.0 / 19.0, 1.0 / 17.0);
        let p03 = z4.mul_add(p23, p01);
        let p47 = z4.mul_add(p67, p45);
        let p8a = z4.mul_add(1.0 / 21.0, p89);
        let poly = z8.mul_add(z8.mul_add(p8a, p47), p03);
        z.mul_add(poly, base)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn atanf(x: f32) -> f32 {
        let ux = x.to_bits();
        let ax = ux & 0x7fff_ffff;
        if ax < 0x3980_0000 {
            return x; // preserves -0.0 and tiny values
        }
        if ax >= 0x7f80_0000 {
            return if x.is_nan() {
                x + x
            } else {
                (FRAC_PI_2 as f32).copysign(x)
            };
        }
        let r = unsafe { atan_pos_f64((x as f64).abs()) as f32 };
        r.copysign(x)
    }

    #[cold]
    #[inline(never)]
    fn atan2f_special(y: f32, x: f32) -> f32 {
        if y.is_nan() || x.is_nan() {
            return y + x;
        }
        let y_neg = (y.to_bits() & 0x8000_0000) != 0;
        let x_neg = (x.to_bits() & 0x8000_0000) != 0;
        let y_inf = y.is_infinite();
        let x_inf = x.is_infinite();
        if y_inf && x_inf {
            let v = if x_neg { (3.0 * FRAC_PI_4) as f32 } else { FRAC_PI_4 as f32 };
            return if y_neg { -v } else { v };
        }
        if y_inf {
            return if y_neg { -(FRAC_PI_2 as f32) } else { FRAC_PI_2 as f32 };
        }
        if x_inf {
            let v = if x_neg { PI as f32 } else { 0.0 };
            return if y_neg { -v } else { v };
        }
        // y == +-0 or x == +-0
        if y == 0.0 {
            let v = if x_neg { PI as f32 } else { 0.0 };
            return if y_neg { -v } else { v };
        }
        if y_neg { -(FRAC_PI_2 as f32) } else { FRAC_PI_2 as f32 }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn atan2f(y: f32, x: f32) -> f32 {
        let ay = y.to_bits() & 0x7fff_ffff;
        let ax = x.to_bits() & 0x7fff_ffff;
        if ay == 0 || ax == 0 || ay >= 0x7f80_0000 || ax >= 0x7f80_0000 {
            return atan2f_special(y, x);
        }
        let yd = (y as f64).abs();
        let xd = (x as f64).abs();
        // Avoid ratio overflow by always passing min/max <= 1 to atan_pos_f64.
        let mut r = if yd <= xd {
            unsafe { atan_pos_f64(yd / xd) }
        } else {
            FRAC_PI_2 - unsafe { atan_pos_f64(xd / yd) }
        };
        if (x.to_bits() & 0x8000_0000) != 0 {
            r = PI - r;
        }
        (r as f32).copysign(y)
    }

    // asin(z) / z on [0, 0.5]: 1 + 1/6 z^2 + 3/40 z^4 + 5/112 z^6 + ...
    // 10 terms give max err < 2^-33 at z = 0.5.
    const ASIN_C1: f64 = 1.66666666666666657415e-01; // 1/6
    const ASIN_C2: f64 = 7.50000000000000000000e-02; // 3/40
    const ASIN_C3: f64 = 4.46428571428571438484e-02; // 5/112
    const ASIN_C4: f64 = 3.03819444444444440585e-02; // 35/1152
    const ASIN_C5: f64 = 2.23721590909090915294e-02; // 63/2816
    const ASIN_C6: f64 = 1.73527644230769234625e-02; // 231/13312
    const ASIN_C7: f64 = 1.39648437500000000000e-02; // 143/10240
    const ASIN_C8: f64 = 1.15518008961397055615e-02; // 6435/557056
    const ASIN_C9: f64 = 9.76160952919407894737e-03; // 12155/1245184
    const ASIN_C10: f64 = 8.39034977712129291735e-03; // 46189/5505024

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn asin_poly(z: f64) -> f64 {
        let z2 = z * z;
        let z4 = z2 * z2;
        let z8 = z4 * z4;
        let p01 = z2.mul_add(ASIN_C1, 1.0);
        let p23 = z2.mul_add(ASIN_C3, ASIN_C2);
        let p45 = z2.mul_add(ASIN_C5, ASIN_C4);
        let p67 = z2.mul_add(ASIN_C7, ASIN_C6);
        let p89 = z2.mul_add(ASIN_C9, ASIN_C8);
        let p03 = z4.mul_add(p23, p01);
        let p47 = z4.mul_add(p67, p45);
        let p8a = z4.mul_add(ASIN_C10, p89);
        z * z8.mul_add(z8.mul_add(p8a, p47), p03)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn asinf(x: f32) -> f32 {
        let ax_bits = x.to_bits() & 0x7fff_ffff;
        if ax_bits > 0x3f80_0000 {
            return if x.is_nan() { x + x } else { f32::NAN };
        }
        if ax_bits < 0x3980_0000 {
            return x;
        }
        let ax = (x as f64).abs();
        let r = if ax <= 0.5 {
            unsafe { asin_poly(ax) }
        } else {
            let s = (0.5 * (1.0 - ax)).sqrt();
            (-2.0_f64).mul_add(unsafe { asin_poly(s) }, FRAC_PI_2)
        };
        (r as f32).copysign(x)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn acosf(x: f32) -> f32 {
        let ax_bits = x.to_bits() & 0x7fff_ffff;
        if ax_bits > 0x3f80_0000 {
            return if x.is_nan() { x + x } else { f32::NAN };
        }
        let xd = x as f64;
        let r = if xd > 0.5 {
            let s = (0.5 * (1.0 - xd)).sqrt();
            2.0 * unsafe { asin_poly(s) }
        } else if xd < -0.5 {
            let s = (0.5 * (1.0 + xd)).sqrt();
            (-2.0_f64).mul_add(unsafe { asin_poly(s) }, PI)
        } else {
            FRAC_PI_2 - unsafe { asin_poly(xd) }
        };
        r as f32
    }

    // --- `fmodf`, `ceilf`, `floorf`, `truncf` ---

    #[cold]
    #[inline(never)]
    fn fmodf_exact(x: f32, y: f32) -> f32 {
        let ux = x.to_bits();
        let uy = y.to_bits();
        let sx = ux & 0x8000_0000;
        let ax = ux & 0x7fff_ffff;
        let ay = uy & 0x7fff_ffff;
        if ay == 0 || ax >= 0x7f80_0000 || ay > 0x7f80_0000 {
            return if x.is_nan() || y.is_nan() { x + y } else { f32::NAN };
        }
        if ax < ay {
            return x;
        }
        if ax == ay {
            return f32::from_bits(sx);
        }
        // Normalize x and y significands to [2^23, 2^24).
        let (mut ex, mut mx) = if ax < 0x0080_0000 {
            let lz = ax.leading_zeros() as i32 - 8;
            (1 - lz, ax << lz)
        } else {
            ((ax >> 23) as i32, (ax & 0x007f_ffff) | 0x0080_0000)
        };
        let (ey, my) = if ay < 0x0080_0000 {
            let lz = ay.leading_zeros() as i32 - 8;
            (1 - lz, ay << lz)
        } else {
            ((ay >> 23) as i32, (ay & 0x007f_ffff) | 0x0080_0000)
        };
        let mut n = ex - ey;
        while n > 0 {
            if mx >= my {
                mx -= my;
                if mx == 0 {
                    return f32::from_bits(sx);
                }
            }
            mx <<= 1;
            n -= 1;
        }
        if mx >= my {
            mx -= my;
            if mx == 0 {
                return f32::from_bits(sx);
            }
        }
        ex = ey;
        while (mx & 0x0080_0000) == 0 {
            mx <<= 1;
            ex -= 1;
        }
        if ex > 0 {
            f32::from_bits(sx | ((ex as u32) << 23) | (mx & 0x007f_ffff))
        } else {
            let shift = (1 - ex) as u32;
            f32::from_bits(sx | (mx >> shift))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn fmodf(x: f32, y: f32) -> f32 {
        let ax = x.to_bits() & 0x7fff_ffff;
        let ay = y.to_bits() & 0x7fff_ffff;
        if ay == 0 || ax >= 0x7f80_0000 || ay >= 0x7f80_0000 {
            return fmodf_exact(x, y);
        }
        if ax < ay {
            return x;
        }
        let xd = x as f64;
        let yd = y as f64;
        let q = (xd / yd).trunc();
        // If |q| < 2^24, q * yd has <= 48 mantissa bits and fits exactly in f64!
        if q.abs() >= 16_777_216.0 {
            return fmodf_exact(x, y);
        }
        let rem = (-q).mul_add(yd, xd) as f32;
        if rem == 0.0 {
            0.0_f32.copysign(x)
        } else {
            rem
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn ceilf(x: f32) -> f32 {
        x.ceil()
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn floorf(x: f32) -> f32 {
        x.floor()
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn truncf(x: f32) -> f32 {
        x.trunc()
    }
}

fn enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return false;
        }
        !std::env::var("LARP_FAST_MATH")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn module() -> HleModule {
    #[cfg(target_arch = "x86_64")]
    let exports = if enabled() {
        vec![
            crate::HleExport { name: "exp2f", address: fma::exp2f as *const () as usize },
            crate::HleExport { name: "expf", address: fma::expf as *const () as usize },
            crate::HleExport { name: "log2f", address: fma::log2f as *const () as usize },
            crate::HleExport { name: "logf", address: fma::logf as *const () as usize },
            crate::HleExport { name: "log10f", address: fma::log10f as *const () as usize },
            crate::HleExport { name: "powf", address: fma::powf as *const () as usize },
            crate::HleExport { name: "sinf", address: fma::sinf as *const () as usize },
            crate::HleExport { name: "cosf", address: fma::cosf as *const () as usize },
            crate::HleExport { name: "tanf", address: fma::tanf as *const () as usize },
            crate::HleExport { name: "atanf", address: fma::atanf as *const () as usize },
            crate::HleExport { name: "atan2f", address: fma::atan2f as *const () as usize },
            crate::HleExport { name: "asinf", address: fma::asinf as *const () as usize },
            crate::HleExport { name: "acosf", address: fma::acosf as *const () as usize },
            crate::HleExport { name: "fmodf", address: fma::fmodf as *const () as usize },
            crate::HleExport { name: "ceilf", address: fma::ceilf as *const () as usize },
            crate::HleExport { name: "floorf", address: fma::floorf as *const () as usize },
            crate::HleExport { name: "truncf", address: fma::truncf as *const () as usize },
        ]
    } else {
        Vec::new()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let exports = Vec::new();
    HleModule {
        name: "crtmath",
        dlls: &["api-ms-win-crt-math-*", "ucrtbase.dll"],
        exports,
    }
}
