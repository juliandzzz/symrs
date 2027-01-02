use num_rational::BigRational;
use symrs::{Expr, SymbolicExprMatrix};

use super::{
    flash_attention::verify_tiled_attention,
    kernels::{Affine, Kernel, Parameter},
};

#[test]
fn tied_causal_flash_rows_induce_the_frozen_attention_kernel() {
    let gram = SymbolicExprMatrix::from_rows(vec![
        vec![Expr::integer(3), Expr::integer(1)],
        vec![Expr::integer(1), Expr::integer(5)],
    ])
    .unwrap();
    let v = |n: i32| BigRational::from_integer(n.into());
    let basis = vec![vec![v(1), v(0)], vec![v(0), v(1)]];
    let logits = [[Some(v(7)), None], [Some(v(-3)), Some(v(-3))]];
    let mixing = SymbolicExprMatrix::from_rows(
        logits
            .iter()
            .map(|row| {
                let verified = verify_tiled_attention(row, &basis, &[&[1], &[0]])
                    .unwrap()
                    .unwrap();
                let (numerator, denominator) = verified.polynomial_ratio();
                let reciprocal = Expr::pow(denominator.clone(), -1).unwrap();
                numerator
                    .iter()
                    .map(|coefficient| Expr::mul([coefficient.clone(), reciprocal.clone()]))
                    .collect()
            })
            .collect(),
    )
    .unwrap();
    let expected = mixing
        .mul(&gram)
        .unwrap()
        .mul(&mixing.transpose().unwrap())
        .unwrap();
    let identity = Affine::new(
        Parameter::Frozen(Expr::integer(1)),
        Parameter::Frozen(Expr::integer(0)),
    )
    .unwrap();
    let kernel = Kernel::new(gram.clone(), gram)
        .unwrap()
        .frozen_attention(&[&[true, false], &[true, true]], &identity, &identity)
        .unwrap();
    assert_eq!(kernel.nngp(), &expected);
    assert_eq!(kernel.ntk(), &expected);
}
