use std::f64::consts::{EULER_GAMMA, FRAC_1_SQRT_2, FRAC_2_PI, FRAC_PI_2, LN_2, PI};

use super::SpecialEvalError;

// Turning-point methods above this order would require a uniform large-order expansion.
const MAX_RECURRENCE_ORDER: u32 = 10_000;
const MAX_SERIES_TERMS: u32 = 16_384;
const LOG_UNDERFLOW_BOUND: f64 = -746.0;
const LOG_OVERFLOW_BOUND: f64 = 710.0;
const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_8;
const SCALE_UP: f64 = f64::from_bits(1535 << 52); // 2^512
const SCALE_DOWN: f64 = f64::from_bits(511 << 52); // 2^-512

/// Evaluates the ordinary Bessel function of the first kind at finite real `x`.
pub fn eval_bessel_j_f64(n: i32, x: f64) -> Result<f64, SpecialEvalError> {
    if !x.is_finite() {
        return Err(SpecialEvalError::Domain);
    }
    let order = n.unsigned_abs();
    let argument = x.abs();
    let value = bessel_j(order, argument)?;
    Ok(if order % 2 == 1 && ((n < 0) ^ x.is_sign_negative()) {
        -value
    } else {
        value
    })
}

/// Evaluates the ordinary Bessel function of the second kind at finite `x > 0`.
pub fn eval_bessel_y_f64(n: i32, x: f64) -> Result<f64, SpecialEvalError> {
    positive_argument(x)?;
    let order = n.unsigned_abs();
    let value = if use_hankel_expansion(order, x) {
        hankel_expansion(order, x)[1]
    } else {
        if order > MAX_RECURRENCE_ORDER && x >= f64::from(MAX_RECURRENCE_ORDER) {
            return Err(SpecialEvalError::NoConvergence);
        }
        let (_, [y0, y1]) = ordinary_bases(x);
        let mut previous = y0;
        let mut current = y1;
        for k in 1..order.min(MAX_RECURRENCE_ORDER) {
            (previous, current) = (
                current,
                (2.0 * f64::from(k) / x).mul_add(current, -previous),
            );
            if !current.is_finite() {
                return Err(SpecialEvalError::Overflow);
            }
        }
        if order > MAX_RECURRENCE_ORDER {
            return Err(SpecialEvalError::NoConvergence);
        }
        if order == 0 { y0 } else { current }
    };
    finite_value(if n < 0 && order % 2 == 1 {
        -value
    } else {
        value
    })
}

/// Evaluates the modified Bessel function of the first kind at finite real `x`.
pub fn eval_bessel_i_f64(n: i32, x: f64) -> Result<f64, SpecialEvalError> {
    if !x.is_finite() {
        return Err(SpecialEvalError::Domain);
    }
    let order = n.unsigned_abs();
    let argument = x.abs();
    let degree = f64::from(order);
    let value = if argument == 0.0 {
        f64::from(order == 0)
    } else {
        // For this x the first 512 term ratios are at least four and the leading term is >= 1.
        if argument >= 2.0 * degree + 2048.0 {
            return Err(SpecialEvalError::Overflow);
        }
        if order > MAX_RECURRENCE_ORDER {
            let hypotenuse = degree.hypot(argument);
            // The generating function on a circle gives an upper bound; any term a lower bound.
            let contour_log_bound =
                hypotenuse - degree * ((degree + hypotenuse).ln() - argument.ln());
            if contour_log_bound < LOG_UNDERFLOW_BOUND {
                return Ok(if order % 2 == 1 && x.is_sign_negative() {
                    -0.0
                } else {
                    0.0
                });
            }
            let k = (0.5 * argument * (argument / (degree + hypotenuse))).floor();
            let term_log_bound = (2.0 * k + degree) * (argument.ln() - LN_2)
                - log_factorial_upper(k)
                - log_factorial_upper(degree + k);
            return Err(if term_log_bound > LOG_OVERFLOW_BOUND {
                SpecialEvalError::Overflow
            } else {
                SpecialEvalError::NoConvergence
            });
        }
        power_series(order, argument, 1.0)?
    };
    finite_value(if order % 2 == 1 && x.is_sign_negative() {
        -value
    } else {
        value
    })
}

/// Evaluates the modified Bessel function of the second kind at finite `x > 0`.
pub fn eval_bessel_k_f64(n: i32, x: f64) -> Result<f64, SpecialEvalError> {
    positive_argument(x)?;
    let order = n.unsigned_abs();
    let degree = f64::from(order);
    // In the cosh integral, cosh(t) >= 1 + t²/2 gives a Gaussian upper bound.
    if -x + 0.5 * degree * degree / x + 0.5 * (FRAC_PI_2.ln() - x.ln()) < LOG_UNDERFLOW_BOUND {
        return Ok(0.0);
    }
    if order > MAX_RECURRENCE_ORDER {
        // K_n(x) >= exp(-x) Γ(n) 2^(n-1) / x^n (DLMF 10.32.8).
        let lower_bound =
            log_factorial_lower(degree) - degree.ln() - LN_2 - x + degree * (LN_2 - x.ln());
        return Err(if lower_bound > LOG_OVERFLOW_BOUND {
            SpecialEvalError::Overflow
        } else {
            SpecialEvalError::NoConvergence
        });
    }
    let (bases, decay) = if x <= 2.0 {
        (origin_bases(x, 1.0, -1.0).1, 0.0)
    } else {
        (scaled_k_bases(x), x)
    };
    let [mut previous, mut current] = bases;
    let mut scale = 0;
    for k in 1..order {
        if current >= SCALE_UP {
            if !current.is_finite() {
                return Err(SpecialEvalError::Overflow);
            }
            previous *= SCALE_DOWN;
            current *= SCALE_DOWN;
            scale += 1;
        }
        (previous, current) = (current, (2.0 * f64::from(k) / x).mul_add(current, previous));
    }
    let value = if order == 0 { previous } else { current };
    // Split exp(-decay) into a normal mantissa and blocks of 512 binary exponents.
    const BLOCK_LOG: f64 = 512.0 * LN_2;
    const BLOCK_LOG_TAIL: f64 = 512.0 * 2.319_046_813_846_299_6e-17;
    let blocks = (decay / BLOCK_LOG) as i32;
    let blocks_f64 = f64::from(blocks);
    let decay_remainder = (-blocks_f64).mul_add(BLOCK_LOG, decay) - blocks_f64 * BLOCK_LOG_TAIL;
    finite_value(rescale(value * (-decay_remainder).exp(), scale - blocks))
}

fn positive_argument(x: f64) -> Result<(), SpecialEvalError> {
    if !x.is_finite() || x < 0.0 {
        Err(SpecialEvalError::Domain)
    } else if x == 0.0 {
        Err(SpecialEvalError::Pole)
    } else {
        Ok(())
    }
}

fn finite_value(value: f64) -> Result<f64, SpecialEvalError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SpecialEvalError::Overflow)
    }
}

fn bessel_j(order: u32, x: f64) -> Result<f64, SpecialEvalError> {
    if x == 0.0 {
        return Ok(f64::from(order == 0));
    }
    let degree = f64::from(order);
    if x < degree {
        // Optimizing the Cauchy bound on the generating function over the circle radius.
        let root = ((degree - x) * (degree + x)).sqrt();
        if root - degree * ((degree + root).ln() - x.ln()) < LOG_UNDERFLOW_BOUND {
            return Ok(0.0);
        }
    }
    if use_hankel_expansion(order, x) {
        return Ok(hankel_expansion(order, x)[0]);
    }
    if order > MAX_RECURRENCE_ORDER {
        return Err(SpecialEvalError::NoConvergence);
    }
    if x * x <= 2.0 * (degree + 1.0) {
        return power_series(order, x, -1.0);
    }
    let ([j0, j1], _) = ordinary_bases(x);
    match order {
        0 => Ok(j0),
        1 => Ok(j1),
        _ if x >= degree => {
            let mut previous = j0;
            let mut current = j1;
            for k in 1..order {
                (previous, current) = (
                    current,
                    (2.0 * f64::from(k) / x).mul_add(current, -previous),
                );
            }
            Ok(current)
        }
        _ => Ok(miller_j(order, x, j0, j1)),
    }
}

fn miller_j(order: u32, x: f64, j0: f64, j1: f64) -> f64 {
    // Start beyond the O(x^(1/3)) turning region, where the complementary solution grows.
    let start = order + 32 + 12 * (x.cbrt() as u32 + 1);
    let (mut current, mut next) = (1.0, 0.0);
    let (mut target, mut scale) = (0.0, 0);
    for k in (1..=start).rev() {
        (current, next) = ((2.0 * f64::from(k) / x).mul_add(current, -next), current);
        if current.abs() > SCALE_UP {
            current *= SCALE_DOWN;
            next *= SCALE_DOWN;
            if k <= order {
                scale -= 1;
            }
        }
        if k == order + 1 {
            target = current;
        }
    }
    let value = if current.abs() >= next.abs() {
        (target / current) * j0
    } else {
        (target / next) * j1
    };
    rescale(value, scale)
}

fn power_series(order: u32, x: f64, series_sign: f64) -> Result<f64, SpecialEvalError> {
    if order == 1 && x < 2.0 * f64::MIN_POSITIVE {
        // Binary64 x/2 can be exactly between subnormals. The first correction
        // puts J_1 below the midpoint and I_1 above it, regardless of ties-to-even.
        let units = x.to_bits();
        let rounded = if series_sign < 0.0 {
            units / 2
        } else {
            units.div_ceil(2)
        };
        return Ok(f64::from_bits(rounded));
    }
    let half_x = x * 0.5;
    let mut prefactor = 1.0;
    let mut scale = 0;
    for k in 1..=order {
        prefactor *= half_x / f64::from(k);
        if prefactor >= SCALE_UP {
            prefactor *= SCALE_DOWN;
            scale += 1;
        } else if prefactor < SCALE_DOWN {
            prefactor *= SCALE_UP;
            scale -= 1;
        }
    }
    if prefactor == 0.0 {
        return Ok(0.0);
    }
    let signed_square = series_sign * half_x * half_x;
    let mut term = 1.0;
    let mut sum = term;
    for k in 1..=MAX_SERIES_TERMS {
        term *= signed_square / (f64::from(k) * f64::from(order + k));
        sum += term;
        if sum >= SCALE_UP {
            term *= SCALE_DOWN;
            sum *= SCALE_DOWN;
            scale += 1;
        }
        if term.abs() <= 0.25 * f64::EPSILON * sum.abs() {
            return Ok(rescale(prefactor * sum, scale));
        }
    }
    Err(SpecialEvalError::NoConvergence)
}

fn rescale(mut value: f64, blocks: i32) -> f64 {
    let factor = if blocks > 0 { SCALE_UP } else { SCALE_DOWN };
    for _ in 0..blocks.unsigned_abs() {
        if value == 0.0 || !value.is_finite() {
            break;
        }
        value *= factor;
    }
    value
}

fn log_factorial_lower(n: f64) -> f64 {
    (n + 0.5) * n.ln() - n + LOG_SQRT_2_PI
}

fn log_factorial_upper(n: f64) -> f64 {
    if n == 0.0 {
        0.0
    } else {
        log_factorial_lower(n) + 1.0 / (12.0 * n)
    }
}

fn ordinary_bases(x: f64) -> ([f64; 2], [f64; 2]) {
    if x <= 2.0 {
        return origin_bases(x, -1.0, FRAC_2_PI);
    }
    let ([j0, y0], [j1, y1]) = if x >= 24.0 {
        (hankel_expansion(0, x), hankel_expansion(1, x))
    } else {
        hankel_integral_bases(x)
    };
    ([j0, j1], [y0, y1])
}

fn origin_bases(x: f64, series_sign: f64, normalization: f64) -> ([f64; 2], [f64; 2]) {
    // DLMF 10.8.1 and 10.31.2: differentiate the logarithmic companion to get order 1.
    let signed_square = series_sign * (x * 0.5).powi(2);
    let mut term = 1.0;
    let mut harmonic = 0.0;
    let (mut f0, mut f1) = (1.0, 1.0);
    let (mut correction, mut derivative_numerator) = (0.0, 1.0);
    for k in 1..=18 {
        let k = f64::from(k);
        harmonic += 1.0 / k;
        term *= signed_square / (k * k);
        f0 += term;
        f1 += term / (k + 1.0);
        correction += harmonic * term;
        derivative_numerator += (1.0 - 2.0 * k * harmonic) * term;
    }
    f1 *= x * 0.5;
    let log_term = x.ln() - LN_2 + EULER_GAMMA;
    let log0 = normalization * log_term.mul_add(f0, -correction);
    let log1 = (-normalization * series_sign * log_term)
        .mul_add(f1, (-normalization * derivative_numerator) / x);
    ([f0, f1], [log0, log1])
}

fn use_hankel_expansion(order: u32, x: f64) -> bool {
    x >= 24.0 && x >= f64::from(order).powi(2)
}

fn hankel_expansion(order: u32, x: f64) -> [f64; 2] {
    // DLMF 10.17.5; accumulate successive powers of i in the two components.
    let mut real = 1.0;
    let mut imaginary = 0.0;
    let mut term = 1.0;
    let four_degree_squared = 4.0 * f64::from(order).powi(2);
    for k in 1..=48 {
        let odd = f64::from(2 * k - 1);
        term *= ((four_degree_squared - odd * odd) / (8.0 * f64::from(k))) / x;
        match k % 4 {
            0 => real += term,
            1 => imaginary += term,
            2 => real -= term,
            _ => imaginary -= term,
        }
        if term.abs() < 0.25 * f64::EPSILON {
            break;
        }
    }
    hankel_phase(order, x, real, imaginary)
}

fn hankel_phase(order: u32, x: f64, real: f64, imaginary: f64) -> [f64; 2] {
    // Rotate the already range-reduced sin/cos; subtracting the phase from x can round it away.
    let (sin, cos) = x.sin_cos();
    let c = (cos + sin) * FRAC_1_SQRT_2;
    let s = (sin - cos) * FRAC_1_SQRT_2;
    let (c, s) = match order % 4 {
        0 => (c, s),
        1 => (s, -c),
        2 => (-c, -s),
        _ => (-s, c),
    };
    let amplitude = FRAC_2_PI.sqrt() / x.sqrt();
    [
        amplitude * c.mul_add(real, -s * imaginary),
        amplitude * s.mul_add(real, c * imaginary),
    ]
}

fn hankel_integral_bases(x: f64) -> ([f64; 2], [f64; 2]) {
    // Rotate the Laplace representation (DLMF 10.32.8) to -ix and set its variable to u².
    let [re0, im0, re1, im1] = gaussian_integral(|u_squared| {
        let y = u_squared / (2.0 * x);
        let modulus = 1.0_f64.hypot(y);
        let real = (0.5 * (modulus + 1.0)).sqrt();
        let imaginary = y / (2.0 * real);
        [
            real / modulus,
            -imaginary / modulus,
            2.0 * u_squared * real,
            2.0 * u_squared * imaginary,
        ]
    });
    let normalization = 2.0 / PI.sqrt();
    (
        hankel_phase(0, x, normalization * re0, normalization * im0),
        hankel_phase(1, x, normalization * re1, normalization * im1),
    )
}

fn scaled_k_bases(x: f64) -> [f64; 2] {
    // In the cosh integral substitute cosh(t) = 1 + u²/x to remove the exponential scale.
    let [k0, k1] = gaussian_integral(|u_squared| {
        let ratio = u_squared / x;
        let weight = (1.0 + 0.5 * ratio).sqrt().recip();
        [weight, (1.0 + ratio) * weight]
    });
    let amplitude = (2.0 / x).sqrt();
    [amplitude * k0, amplitude * k1]
}

fn gaussian_integral<const N: usize>(integrand: impl Fn(f64) -> [f64; N]) -> [f64; N] {
    // The omitted Gaussian tail past 8 is below a rounding unit for these integrands.
    // Positive nodes and corresponding weights of the 16-point Gauss–Legendre rule.
    const NODES_WEIGHTS: [(f64, f64); 8] = [
        (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
        (0.281_603_550_779_258_9, 0.182_603_415_044_923_6),
        (0.458_016_777_657_227_4, 0.169_156_519_395_002_54),
        (0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
        (0.755_404_408_355_003, 0.124_628_971_255_533_88),
        (0.865_631_202_387_831_8, 0.095_158_511_682_492_79),
        (0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
        (0.989_400_934_991_649_9, 0.027_152_459_411_754_096),
    ];
    let mut sum = [0.0; N];
    for panel in 0..8 {
        let midpoint = f64::from(panel) + 0.5;
        for (node, weight) in NODES_WEIGHTS {
            for offset in [-0.5 * node, 0.5 * node] {
                let u_squared = (midpoint + offset).powi(2);
                let scale = 0.5 * weight * (-u_squared).exp();
                for (sum, value) in sum.iter_mut().zip(integrand(u_squared)) {
                    *sum = scale.mul_add(value, *sum);
                }
            }
        }
    }
    sum
}
