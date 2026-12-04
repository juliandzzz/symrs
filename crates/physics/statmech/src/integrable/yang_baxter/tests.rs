use super::*;
use symrs_algebra::RationalFunctionMatrixError;
use symrs_core::Symbol;

fn basis_map(
    d: usize,
    permute: impl Fn(usize, usize) -> (usize, usize),
    scale: &RationalFunction,
) -> Result<RationalFunctionMatrix, RationalFunctionMatrixError> {
    let n = d * d;
    let mut entries = vec![RationalFunction::zero(); n * n];
    for input in 0..n {
        let (a, b) = permute(input / d, input % d);
        entries[(a * d + b) * n + input] = scale.clone();
    }
    RationalFunctionMatrix::new(n, n, entries)
}

#[test]
fn difference_argument_is_checked_as_an_identity_not_at_a_single_point()
-> Result<(), Box<dyn std::error::Error>> {
    let u = RationalFunction::variable(Symbol::new("u"));
    let v = RationalFunction::variable(Symbol::new("v"));
    let eta = RationalFunction::variable(Symbol::new("eta"));
    let exchange = basis_map(2, |i, j| (j, i), &eta)?;
    let yang = |x: &RationalFunction| basis_map(2, |i, j| (i, j), x)?.add(&exchange);
    let (a, b) = (yang(&u)?, yang(&v)?);
    assert!(verify_yang_baxter(&yang(&u.sub(&v)?)?, &a, &b)?.is_none());
    assert!(verify_yang_baxter(&yang(&u.add(&v)?)?, &a, &b)?.is_some());
    Ok(())
}

#[test]
fn three_color_permutation_with_a_formal_pole() -> Result<(), Box<dyn std::error::Error>> {
    let one = RationalFunction::one();
    let scale = one.div(&RationalFunction::variable(Symbol::new("x")))?;
    let swap = basis_map(3, |i, j| (j, i), &one)?;
    let scaled = basis_map(3, |i, j| (j, i), &scale)?;
    assert!(verify_yang_baxter(&scaled, &swap, &swap)?.is_none());
    Ok(())
}

#[test]
fn nonsymmetric_vertex_returns_the_exact_offending_transition()
-> Result<(), Box<dyn std::error::Error>> {
    let cnot = basis_map(2, |i, j| (i, i ^ j), &RationalFunction::one())?;
    assert_eq!(
        verify_yang_baxter(&cnot, &cnot, &cnot)?,
        Some(YangBaxterDefect {
            input: [1, 0, 0],
            output: [1, 1, 0],
            residual: RationalFunction::one().neg()
        })
    );
    Ok(())
}

#[test]
fn reject_shapes_that_are_not_two_identical_tensor_factors()
-> Result<(), RationalFunctionMatrixError> {
    let three = RationalFunctionMatrix::identity(3)?;
    assert!(matches!(
        verify_yang_baxter(&three, &three, &three),
        Err(YangBaxterError::IncompatibleShapes(_))
    ));
    let four = RationalFunctionMatrix::identity(4)?;
    assert!(matches!(
        verify_yang_baxter(&four, &three, &four),
        Err(YangBaxterError::IncompatibleShapes(_))
    ));
    Ok(())
}
