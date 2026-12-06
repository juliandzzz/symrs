//! Exact integer solution families for supported Diophantine equations.

use thiserror::Error;

use crate::{Expr, Polynomial, PolynomialError, Symbol};

/// The complete integer solution set of a recognized Pythagorean equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PythagoreanFamily {
    variables: [Symbol; 3],
    parameters: [Symbol; 3],
    branches: [[Expr; 3]; 2],
}

impl PythagoreanFamily {
    /// Coordinates in ascending symbol order.
    #[must_use]
    pub fn variables(&self) -> &[Symbol; 3] {
        &self.variables
    }

    /// Integer parameters in Euclidean order `(m, n, k)`, with `k` the scale.
    #[must_use]
    pub fn parameters(&self) -> &[Symbol; 3] {
        &self.parameters
    }

    /// Two triples in coordinate order, each evaluated over all integer parameters.
    /// The two branches exchange the legs; neither the branches nor their
    /// parameterizations need be disjoint.
    #[must_use]
    pub fn branches(&self) -> &[[Expr; 3]; 2] {
        &self.branches
    }
}

/// Reasons an expression cannot be solved by the supported integer families.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DiophantineError {
    /// The polynomial is outside the supported Pythagorean family.
    #[error(
        "diophantine currently supports only nonzero rational multiples of x^2 + y^2 - z^2 in exactly three symbols"
    )]
    UnsupportedEquation,
    /// The expression could not be converted to an unrestricted exact rational polynomial.
    #[error("diophantine requires an unrestricted exact rational polynomial: {0}")]
    Polynomial(#[from] PolynomialError),
}

/// Solves an expression equal to zero over the integers.
///
/// Currently recognizes only nonzero rational multiples of `x^2 + y^2 - z^2`,
/// allowing any coordinate to be the hypotenuse. In even-leg, odd-leg,
/// hypotenuse order the first branch is `(2kmn, k(m^2 - n^2), k(m^2 + n^2))`.
/// Euclid's formula supplies the positive primitive triples; arbitrary integer
/// `k` scales them and sets the hypotenuse sign, negating `n` flips the even
/// leg, and exchanging `m` and `n` flips the odd leg. The other branch swaps
/// the legs. Taking `n = 0` and `m = 1` or exchanging those gives the zero-leg
/// triples; `k = 0` gives the origin.
///
/// # Errors
/// Returns an error for domain-restricted expressions, expressions outside
/// the exact rational polynomial fragment, or other Diophantine shapes.
pub fn solve_diophantine(equation: &Expr) -> Result<PythagoreanFamily, DiophantineError> {
    let polynomial = Polynomial::from_expr(equation)?;
    let variables: &[Symbol; 3] = polynomial
        .variables()
        .try_into()
        .map_err(|_| DiophantineError::UnsupportedEquation)?;
    let hypotenuse = hypotenuse_index(&polynomial).ok_or(DiophantineError::UnsupportedEquation)?;
    let parameters = ["m", "n", "k"].map(|stem| {
        let mut name = stem.to_owned();
        while variables.iter().any(|variable| variable.name() == name) {
            name.push('_');
        }
        Symbol::new(name)
    });
    Ok(PythagoreanFamily {
        variables: variables.clone(),
        branches: pythagorean_branches(&parameters, hypotenuse),
        parameters,
    })
}

fn hypotenuse_index(polynomial: &Polynomial) -> Option<usize> {
    let mut terms = polynomial.terms().rev();
    let (Some(([2, 0, 0], a)), Some(([0, 2, 0], b)), Some(([0, 0, 2], c)), None) =
        (terms.next(), terms.next(), terms.next(), terms.next())
    else {
        return None;
    };
    if a == b && *a == -c {
        Some(2)
    } else if a == c && *a == -b {
        Some(1)
    } else if b == c && *b == -a {
        Some(0)
    } else {
        None
    }
}

fn pythagorean_branches(parameters: &[Symbol; 3], hypotenuse: usize) -> [[Expr; 3]; 2] {
    let [m, n, k] = parameters.each_ref().map(Expr::symbol);
    let m_squared = &m * &m;
    let n_squared = &n * &n;
    let even_leg = Expr::mul([Expr::integer(2), k.clone(), m, n]);
    let odd_leg = &k * (&m_squared - &n_squared);
    let hyp = k * (m_squared + n_squared);
    [
        [even_leg.clone(), odd_leg.clone(), hyp.clone()],
        [odd_leg, even_leg, hyp],
    ]
    .map(|mut branch| {
        branch[hypotenuse..].rotate_right(1);
        branch
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use num_bigint::BigInt;

    use super::*;
    use crate::io::parse_expr;

    #[test]
    fn handles_exact_rescaling_and_each_hypotenuse_axis() {
        for (equation, expected) in [
            ("(7/3)*(b^2+c^2-a^2)", [[-10, -8, -6], [-10, -6, -8]]),
            ("(-7/3)*(a^2+c^2-b^2)", [[-8, -10, -6], [-6, -10, -8]]),
            ("(a+b)^2-2*a*b-c^2", [[-8, -6, -10], [-6, -8, -10]]),
        ] {
            let family = solve_diophantine(&parse_expr(equation).unwrap()).unwrap();
            assert_eq!(family.variables(), &["a", "b", "c"].map(Symbol::new));
            let values = family
                .parameters()
                .iter()
                .cloned()
                .zip([2, 1, -2].map(BigInt::from))
                .collect();
            let branches = polynomial_branches(&family);
            assert_eq!(evaluate(&branches, &values), expected);
        }
    }

    #[test]
    fn chooses_parameters_disjoint_from_coordinates() {
        let family = solve_diophantine(&parse_expr("m^2+n^2-k^2").unwrap()).unwrap();
        assert_eq!(family.variables(), &["k", "m", "n"].map(Symbol::new));
        assert_eq!(family.parameters(), &["m_", "n_", "k_"].map(Symbol::new));
    }

    #[test]
    fn covers_all_signed_triples_in_a_finite_cube() {
        let family = solve_diophantine(&parse_expr("x^2+y^2-z^2").unwrap()).unwrap();
        let branches = polynomial_branches(&family);
        let bound = 17_i32;
        let mut actual = BTreeSet::new();
        for m in -4..=4 {
            for n in -4..=4 {
                for k in -bound..=bound {
                    let values = family
                        .parameters()
                        .iter()
                        .cloned()
                        .zip([m, n, k].map(BigInt::from))
                        .collect();
                    actual.extend(
                        evaluate(&branches, &values)
                            .into_iter()
                            .filter(|triple| triple[2].abs() <= bound),
                    );
                }
            }
        }
        let mut expected = BTreeSet::new();
        for x in -bound..=bound {
            for y in -bound..=bound {
                for z in -bound..=bound {
                    if x * x + y * y == z * z {
                        expected.insert([x, y, z]);
                    }
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn rejects_other_shapes_and_domain_guards() {
        for equation in [
            "x^2+y^2+z^2",
            "x^2+y^2-2*z^2",
            "x^2+y^2-z^2+x*y",
            "x^2+y^2-z^2+w^2",
            "x^2+y^2-z^2+1",
            "x+y-3",
            "0",
        ] {
            assert!(matches!(
                solve_diophantine(&parse_expr(equation).unwrap()),
                Err(DiophantineError::UnsupportedEquation)
            ));
        }
        let guarded = parse_expr("x^2+y^2-z^2")
            .unwrap()
            .with_domain_condition(crate::DomainCondition::NonZero(Expr::symbol("x")));
        assert!(matches!(
            solve_diophantine(&guarded),
            Err(DiophantineError::Polynomial(
                PolynomialError::DomainRestricted
            ))
        ));
    }

    fn polynomial_branches(family: &PythagoreanFamily) -> [[Polynomial; 3]; 2] {
        family.branches().each_ref().map(|branch| {
            branch
                .each_ref()
                .map(|expr| Polynomial::from_expr(expr).unwrap())
        })
    }

    fn evaluate(
        branches: &[[Polynomial; 3]; 2],
        values: &HashMap<Symbol, BigInt>,
    ) -> [[i32; 3]; 2] {
        branches.each_ref().map(|branch| {
            branch.each_ref().map(|polynomial| {
                let value = polynomial.evaluate(values).unwrap();
                assert!(value.is_integer());
                i32::try_from(value.to_integer()).unwrap()
            })
        })
    }
}
