//! Exact partial-derivative, Jacobian, and tensor rank methods.

mod jacobian;
mod partials;
mod tensor;
mod waring;

pub use jacobian::*;
pub use partials::*;
pub use tensor::*;
pub use waring::*;

use std::cell::RefCell;
use symrs_algebra::{PolynomialError, RationalFunctionMatrixError};

use crate::{TcsError, TcsLimits};

struct ExactWork {
    limits: TcsLimits,
    work: RefCell<symrs_core::WorkGuard>,
}

impl ExactWork {
    fn new(limits: TcsLimits) -> Self {
        Self {
            limits,
            work: RefCell::new(limits.work_guard()),
        }
    }

    fn require_space(&self, states: usize) -> Result<(), TcsError> {
        self.limits.require_states(states)
    }

    fn charge_matrix(&mut self, rows: usize, columns: usize) -> Result<(), TcsError> {
        self.limits.require_matrix(rows, columns)?;
        self.charge(&[rows, columns])
    }

    fn charge(&self, factors: &[usize]) -> Result<(), TcsError> {
        let units = if factors.contains(&0) {
            0
        } else {
            factors
                .iter()
                .try_fold(1usize, |n, &factor| n.checked_mul(factor))
                .ok_or(TcsError::LimitExceeded("exact algebraic work"))?
        };
        self.work.borrow_mut().charge(units)?;
        Ok(())
    }

    fn charge_elimination(&mut self, rows: usize, columns: usize) -> Result<(), TcsError> {
        self.limits.require_matrix(rows, columns)?;
        self.charge(&[
            rows.max(1),
            columns.max(1),
            rows.min(columns).saturating_add(1),
        ])
    }
}

fn matrix_error(error: RationalFunctionMatrixError) -> TcsError {
    match error {
        RationalFunctionMatrixError::Cancelled(e) => e.into(),
        RationalFunctionMatrixError::DimensionOverflow { .. } => {
            TcsError::LimitExceeded("exact matrix dimensions")
        }
        _ => TcsError::Unsupported("exact matrix backend rejected the operation"),
    }
}

fn polynomial_error(error: PolynomialError) -> TcsError {
    match error {
        PolynomialError::Cancelled(e) => e.into(),
        PolynomialError::ExponentOverflow => TcsError::LimitExceeded("polynomial exponent range"),
        _ => TcsError::Unsupported("exact polynomial backend rejected the operation"),
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionMatrix};
    use symrs_core::{Expr, Symbol};

    use super::*;

    #[test]
    fn nw_rows_include_zero_columns_and_ordinary_derivative_coefficients() {
        let f = polynomial(Expr::pow(Expr::symbol("x"), 2).unwrap() * Expr::symbol("y"));
        let matrix = partial_derivative_matrix(&f, 1, TcsLimits::default()).unwrap();
        assert_eq!(matrix.variables(), &[Symbol::new("x"), Symbol::new("y")]);
        assert_eq!(
            matrix
                .derivatives()
                .iter()
                .map(Box::as_ref)
                .collect::<Vec<_>>(),
            [[0, 1], [1, 0]]
        );
        assert_eq!(
            matrix
                .monomials()
                .iter()
                .map(Box::as_ref)
                .collect::<Vec<_>>(),
            [[0, 2], [1, 1], [2, 0]]
        );
        assert_eq!(matrix.coefficients().shape(), (2, 3));
        assert_eq!(
            rational_entries(matrix.coefficients()),
            integers(&[0, 0, 1, 0, 2, 0])
        );
        assert_eq!(matrix.rank(TcsLimits::default()).unwrap(), 2);

        let second = partial_derivative_matrix(&f, 2, TcsLimits::default()).unwrap();
        assert_eq!(second.coefficients().shape(), (3, 2));
        assert_eq!(
            rational_entries(second.coefficients()),
            integers(&[0, 0, 0, 2, 2, 0])
        );
    }

    #[test]
    fn shifts_keep_all_rows_and_detect_coincident_monomials() {
        let f = polynomial(Expr::pow(Expr::symbol("x"), 2).unwrap() * Expr::symbol("y"));
        let matrix = shifted_partial_derivative_matrix(&f, 1, 1, TcsLimits::default()).unwrap();
        assert_eq!(
            matrix.shifts().iter().map(Box::as_ref).collect::<Vec<_>>(),
            [[0, 0], [0, 1], [1, 0]]
        );
        assert_eq!(matrix.coefficients().shape(), (6, 7));
        let mut expected = vec![0; 6 * 7];
        for (row, column, value) in [
            (0, 4, 1),
            (1, 5, 1),
            (2, 6, 1),
            (3, 2, 2),
            (4, 3, 2),
            (5, 5, 2),
        ] {
            expected[row * 7 + column] = value;
        }
        assert_eq!(rational_entries(matrix.coefficients()), integers(&expected));
        assert_eq!(matrix.rank(TcsLimits::default()).unwrap(), 5);
    }

    #[test]
    fn shifts_up_to_a_degree_span_one_inhomogeneous_coefficient_space() {
        let f = polynomial(Expr::symbol("x") + Expr::integer(1));
        let limits = TcsLimits::default();
        let matrix = shifted_partial_derivative_matrix(&f, 0, 1, limits).unwrap();
        assert_eq!(matrix.coefficients().shape(), (2, 3));
        assert_eq!(
            rational_entries(matrix.coefficients()),
            integers(&[1, 1, 0, 0, 1, 1])
        );
        assert_eq!(matrix.rank(limits).unwrap(), 2);
    }

    #[test]
    fn shifts_in_three_variables_include_each_total_degree_once() {
        let f = polynomial(Expr::symbol("x") * Expr::symbol("y") * Expr::symbol("z"));
        let limits = TcsLimits::default();
        let matrix = shifted_partial_derivative_matrix(&f, 1, 2, limits).unwrap();
        assert_eq!(matrix.shifts().len(), 10);
        assert_eq!(matrix.coefficients().shape(), (30, 31));
        // The span is all degree-2 through degree-4 monomials involving at least two variables.
        assert_eq!(matrix.rank(limits).unwrap(), (6 - 3) + (10 - 3) + (15 - 3));
    }

    #[test]
    fn inhomogeneous_and_zero_derivative_blocks_preserve_exact_shape() {
        let f = polynomial(Expr::pow(Expr::symbol("x"), 2).unwrap() + Expr::integer(1));
        let matrix = partial_derivative_matrix(&f, 0, TcsLimits::default()).unwrap();
        assert_eq!(
            matrix
                .monomials()
                .iter()
                .map(Box::as_ref)
                .collect::<Vec<_>>(),
            [[0], [2]]
        );
        let zero = partial_derivative_matrix(&f, 3, TcsLimits::default()).unwrap();
        assert_eq!(zero.coefficients().shape(), (1, 0));
        assert_eq!(zero.rank(TcsLimits::default()).unwrap(), 0);
        let constant =
            partial_derivative_matrix(&Polynomial::one(), 0, TcsLimits::default()).unwrap();
        assert_eq!(constant.coefficients().shape(), (1, 1));
        assert_eq!(rational_entries(constant.coefficients()), integers(&[1]));
    }

    #[test]
    fn jacobian_keeps_original_rows_and_skips_a_dependent_column() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let input = [polynomial(z.clone()), polynomial(z), polynomial(x + y)];
        let limits = TcsLimits::default();
        let profile = symbolic_jacobian_rank(&input, limits).unwrap();
        assert_eq!(profile.polynomial_indices, [2, 0]);
        assert_eq!(profile.variables, [Symbol::new("x"), Symbol::new("z")]);
        assert!(profile.verify(&input, limits).unwrap());
    }

    #[test]
    fn jacobian_detects_independence_even_when_the_origin_jacobian_vanishes() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let f = polynomial(Expr::pow(x.clone(), 2).unwrap() * y.clone());
        let g = polynomial(x * Expr::pow(y, 2).unwrap());
        let h = f.mul(&g).unwrap();
        let input = [h, f, g];
        let limits = TcsLimits::default();
        // The last two rows have determinant 3 x^2 y^2; the first obeys h = f g.
        let alternate = JacobianRankCertificate {
            polynomial_indices: vec![1, 2],
            variables: vec![Symbol::new("x"), Symbol::new("y")],
        };
        let rank = symbolic_jacobian_rank(&input, limits).unwrap();
        assert_eq!(rank.rank(), 2);
        assert!(rank.verify(&input, limits).unwrap());
        assert!(alternate.verify(&input, limits).unwrap());
        assert_eq!(
            symbolic_jacobian_rank(&input[1..], limits).unwrap().rank(),
            2
        );
        assert_eq!(
            symbolic_jacobian_rank(&[Polynomial::one()], limits)
                .unwrap()
                .rank(),
            0
        );
    }

    #[test]
    fn jacobian_verifier_rejects_nonmaximal_and_singular_minors() {
        let input = [polynomial(Expr::symbol("x")), polynomial(Expr::symbol("y"))];
        let limits = TcsLimits::default();
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        for cert in [
            JacobianRankCertificate {
                polynomial_indices: vec![0],
                variables: vec![x.clone()],
            },
            JacobianRankCertificate {
                polynomial_indices: vec![0, 0],
                variables: vec![x.clone(), y.clone()],
            },
            JacobianRankCertificate {
                polynomial_indices: vec![0, 1],
                variables: vec![x.clone(), x.clone()],
            },
            JacobianRankCertificate {
                polynomial_indices: vec![0, 2],
                variables: vec![x, y],
            },
        ] {
            assert!(!cert.verify(&input, limits).unwrap());
        }
    }

    #[test]
    fn catalecticant_uses_binomial_normalization() {
        let matrix =
            binary_catalecticant(&integers(&[1, 2, 3, 4]), 2, TcsLimits::default()).unwrap();
        let two_thirds = BigRational::new(2.into(), 3.into());
        assert_eq!(matrix.shape(), (2, 3));
        let mut expected = integers(&[1, 0, 1, 0, 1, 4]);
        expected[1] = two_thirds.clone();
        expected[3] = two_thirds;
        assert_eq!(rational_entries(&matrix), expected);
    }

    #[test]
    fn sylvester_rank_handles_nonsplit_witnesses_and_repeated_roots() {
        let limits = TcsLimits::default();
        // x^3 - 3xy^2 has its unique quadratic annihilator U^2 + V^2.
        let form = integers(&[1, 0, -3, 0]);
        let rank = binary_waring_rank(&form, limits).unwrap();
        assert_eq!(rank.rank(), 2);
        assert_eq!(rank.apolar_form, integers(&[1, 0, 1]));
        assert!(rank.verify(&form, limits).unwrap());

        // The monomial formula gives max(a,b)+1 for x^a y^b with a,b > 0.
        // For xy^3 and x^2y^2, neither monomial generator of (U^(a+1), V^(b+1)) is squarefree.
        for (form, expected) in [
            (integers(&[0, 0, 0, 1, 0]), 4),
            (integers(&[0, 0, 1, 0, 0]), 3),
        ] {
            let rank = binary_waring_rank(&form, limits).unwrap();
            assert_eq!(rank.rank(), expected);
            assert!(rank.verify(&form, limits).unwrap());
        }
    }

    #[test]
    fn waring_verifier_checks_infinity_annihilation_and_minimality() {
        let limits = TcsLimits::default();
        let form = integers(&[1, 0, 0, 1]); // x^3 + y^3; rank 2, witness UV.
        let rank = binary_waring_rank(&form, limits).unwrap();
        assert_eq!(rank.apolar_form, integers(&[0, 1, 0]));
        assert!(rank.verify(&form, limits).unwrap());
        for coefficients in [&[1, 0][..], &[0, 1][..], &[1, 0, 0][..], &[0, 1, -1, 0][..]] {
            let wrong = BinaryWaringCertificate {
                apolar_form: integers(coefficients),
            };
            assert!(!wrong.verify(&form, limits).unwrap());
        }
        // Rank-sized but non-apolar (respectively apolar but not squarefree).
        let not_apolar = BinaryWaringCertificate {
            apolar_form: integers(&[1, 0, 1]),
        };
        assert!(!not_apolar.verify(&form, limits).unwrap());
        let not_squarefree = BinaryWaringCertificate {
            apolar_form: integers(&[0, 0, 0, 1]),
        };
        assert!(
            !not_squarefree
                .verify(&integers(&[0, 1, 0, 0]), limits)
                .unwrap()
        );
        for (form, expected) in [(integers(&[0, 0, 0]), 0), (integers(&[3]), 1)] {
            let rank = binary_waring_rank(&form, limits).unwrap();
            assert_eq!(rank.rank(), expected);
            assert!(rank.verify(&form, limits).unwrap());
        }
    }

    #[test]
    fn binary_form_and_certificate_rationals_are_checked_at_the_boundary() {
        let limits = TcsLimits::default();
        let malformed = BigRational::new_raw(1.into(), 0.into());
        assert!(matches!(
            binary_catalecticant(std::slice::from_ref(&malformed), 0, limits),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            binary_waring_rank(std::slice::from_ref(&malformed), limits),
            Err(TcsError::InvalidInput(_))
        ));
        let wrong = BinaryWaringCertificate {
            apolar_form: vec![malformed, BigRational::from_integer(0.into())],
        };
        assert!(!wrong.verify(&integers(&[3]), limits).unwrap());

        let raw = BigRational::new_raw((-6).into(), (-2).into());
        let canonical = binary_catalecticant(std::slice::from_ref(&raw), 0, limits).unwrap();
        assert_eq!(rational_entries(&canonical), integers(&[3]));
        let valid = BinaryWaringCertificate {
            apolar_form: vec![raw, BigRational::from_integer(0.into())],
        };
        assert!(valid.verify(&integers(&[3]), limits).unwrap());
    }

    #[test]
    fn rejects_explosive_shapes_and_work_without_returning_a_rank() {
        let f = polynomial(Expr::symbol("x") * Expr::symbol("y"));
        let limits = TcsLimits::default();
        assert!(matches!(
            shifted_partial_derivative_matrix(&f, u32::MAX, u32::MAX, limits),
            Err(TcsError::LimitExceeded(_))
        ));
        let no_work = TcsLimits {
            max_work: 0,
            ..limits
        };
        assert!(matches!(
            binary_waring_rank(&integers(&[1, 0, 0, 1]), no_work),
            Err(TcsError::LimitExceeded(_))
        ));
        let tight = TcsLimits {
            max_matrix_entries: 3,
            ..limits
        };
        assert!(matches!(
            shifted_partial_derivative_matrix(&f, 1, 1, tight),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            symbolic_jacobian_rank(&[f.clone(), f], tight),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            binary_catalecticant(&integers(&[1]), usize::MAX, limits),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            binary_waring_rank(&[], limits),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            binary_waring_rank(&integers(&[1, 0, 1, 0]), tight),
            Err(TcsError::LimitExceeded(_))
        ));
    }

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).unwrap()
    }

    fn integers(values: &[i64]) -> Vec<BigRational> {
        values
            .iter()
            .map(|&value| BigRational::from_integer(value.into()))
            .collect()
    }

    fn rational_entries(matrix: &RationalFunctionMatrix) -> Vec<BigRational> {
        matrix
            .entries()
            .iter()
            .map(RationalFunction::as_rational)
            .map(Option::unwrap)
            .collect()
    }
}
