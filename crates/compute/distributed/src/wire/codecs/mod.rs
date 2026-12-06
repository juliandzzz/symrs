//! Canonical version-1 [`SYMR`](super) frames for exact values and typed containers.
//! Frame kinds identify the outer type. Container headers also identify their full
//! element types, even when empty. Nested values share one frame and its limits.
//! Decoders reject noncanonical encodings and trailing bytes.

mod combinators;
mod expression;
mod polynomial;
mod scalar;
mod value;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{Polynomial, rational::univariate::UniPolynomial};
use symrs_core::{Expr, Symbol};

use super::Codec;
pub use value::WireCodec;

/// Maximum nesting below the root of a value frame.
pub const MAX_VALUE_DEPTH: usize = 128;
/// Maximum total length-prefixed collection slots and expression nodes in one value frame.
pub const MAX_VALUE_ITEMS: usize = 1_000_000;
/// Maximum byte length of one exact integer magnitude.
pub const MAX_INTEGER_BYTES: usize = 64 * 1024;

pub const fn bigint_codec() -> Codec<BigInt> {
    WireCodec::CODEC
}

pub const fn bigrational_codec() -> Codec<BigRational> {
    WireCodec::CODEC
}

pub const fn symbol_codec() -> Codec<Symbol> {
    WireCodec::CODEC
}

/// Encode the expression structure, including value children and domain conditions.
pub const fn expr_codec() -> Codec<Expr> {
    WireCodec::CODEC
}

/// Encode the sparse coefficients and ambient ring, including unused variables.
pub const fn polynomial_codec() -> Codec<Polynomial> {
    WireCodec::CODEC
}

pub const fn unipolynomial_codec() -> Codec<UniPolynomial> {
    WireCodec::CODEC
}

/// Encode the exact IEEE-754 bit pattern, including signed zeros and NaN payloads.
pub const fn f64_codec() -> Codec<f64> {
    WireCodec::CODEC
}

pub const fn string_codec() -> Codec<String> {
    WireCodec::CODEC
}

pub const fn vec_codec<T: WireCodec>() -> Codec<Vec<T>> {
    WireCodec::CODEC
}

pub const fn option_codec<T: WireCodec>() -> Codec<Option<T>> {
    WireCodec::CODEC
}

pub const fn pair_codec<A: WireCodec, B: WireCodec>() -> Codec<(A, B)> {
    WireCodec::CODEC
}

pub const fn result_codec<T: WireCodec, E: WireCodec>() -> Codec<Result<T, E>> {
    WireCodec::CODEC
}
