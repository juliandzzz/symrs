//! Integer arithmetic, primality, factorization, modular and Diophantine algorithms.

pub mod diophantine;
pub mod factor;
pub mod modular;
pub mod primes;

pub use diophantine::{
    LinearDiophantineSolution, PellSolution, continued_fraction_rational, continued_fraction_sqrt,
    convergents, diophantine_linear, diophantine_pell,
};
pub use factor::{
    carmichael_lambda, divisor_count, divisor_sigma, divisors, factor_int, factor_int_batch,
    mobius, totient,
};
pub use modular::{
    crt, discrete_log, jacobi_symbol, kronecker_symbol, legendre_symbol, mod_inverse,
    primitive_root, sqrt_mod,
};
pub use primes::{is_prime, is_prime_batch, next_prime, prev_prime, prime_pi, sieve_primes};
