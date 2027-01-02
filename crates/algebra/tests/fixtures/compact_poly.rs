use num_bigint::BigInt;
use num_traits::One;
use symrs_algebra::{CompactPoly, Polynomial};

pub(super) fn compact_from(polynomial: &Polynomial) -> CompactPoly {
    let (compact, denominator) = CompactPoly::from_polynomial(polynomial);
    assert_eq!(
        denominator,
        BigInt::one(),
        "integer fixture must have denominator one"
    );
    compact
}
