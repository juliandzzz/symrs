//! Branch-consistent radical formulas over the complex numbers.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::UniPolynomial;
use symrs_core::{Expr, Symbol};

use crate::{AntError, Result};

mod quintic;

/// An ordered radical definition; its radicand only uses earlier symbols.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RadicalDefinition {
    /// Bind `symbol` to any one complex solution of `symbol^degree = radicand`.
    Root {
        symbol: Symbol,
        degree: u32,
        radicand: Expr,
    },
    /// Bind `symbol` to any primitive `order`-th root of unity.
    PrimitiveUnity { symbol: Symbol, order: u32 },
}

/// Exact expressions for the roots, with multiplicities and shared radical choices.
///
/// Evaluate the definitions in order, making one choice per symbol. The root
/// multiset does not depend on these choices, but inconsistent choices between
/// occurrences of the same symbol do not satisfy the formulas.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RadicalFormula {
    definitions: Vec<RadicalDefinition>,
    roots: Vec<Expr>,
}

impl RadicalFormula {
    pub fn definitions(&self) -> &[RadicalDefinition] {
        &self.definitions
    }

    pub fn roots(&self) -> &[Expr] {
        &self.roots
    }

    fn root(&mut self, degree: u32, radicand: Expr) -> Expr {
        let name = format!("radical{}", self.definitions.len() + 1);
        self.definitions.push(RadicalDefinition::Root {
            symbol: Symbol::new(&name),
            degree,
            radicand,
        });
        Expr::symbol(name)
    }

    fn unity(&mut self, order: u32) -> Expr {
        let name = format!("radical{}", self.definitions.len() + 1);
        self.definitions.push(RadicalDefinition::PrimitiveUnity {
            symbol: Symbol::new(&name),
            order,
        });
        Expr::symbol(name)
    }
}

/// Explicit roots of rational polynomials of degree 1–4, irreducible solvable
/// quintics (C5, D5, F20) and pure binomials of degree at most 64.
/// Quintic resolvents require a completely split prime within the search bound.
pub fn radical_roots(polynomial: &UniPolynomial) -> Result<RadicalFormula> {
    let degree = polynomial
        .degree()
        .filter(|&n| n > 0)
        .ok_or(AntError::InvalidInput(
            "radicals require a nonconstant polynomial",
        ))?;
    if degree > 64 {
        return Err(AntError::ResourceLimit("radical polynomial degree"));
    }
    let coefficients = polynomial.coefficients();
    if coefficients.iter().any(|value| value.denom().is_zero()) {
        return Err(AntError::InvalidInput("zero denominator in radical input"));
    }
    if polynomial.coefficient_bits() > 4096 {
        return Err(AntError::ResourceLimit(
            "radical polynomial coefficient bits",
        ));
    }
    let leading = normalized(&coefficients[degree]);
    let coefficients: Vec<_> = coefficients[..degree]
        .iter()
        .map(|value| normalized(value) / &leading)
        .collect();
    let mut formula = RadicalFormula::default();
    formula.roots = match coefficients.as_slice() {
        [a] => vec![rational(-a)],
        [b, a] => quadratic(&mut formula, rational(a.clone()), rational(b.clone())).into(),
        [c, b, a] => cubic(&mut formula, a, b, c).into(),
        [d, c, b, a] => quartic(&mut formula, a, b, c, d).into(),
        [a, tail @ ..] if tail.iter().all(Zero::is_zero) => {
            binomial(&mut formula, degree as u32, rational(-a))
        }
        [e, d, c, b, a] => quintic::roots(&mut formula, [e, d, c, b, a])?,
        _ => {
            return Err(AntError::Unsupported(
                "explicit radicals for this polynomial",
            ));
        }
    };
    Ok(formula)
}

/// Explicit primitive roots of unity, i.e. the roots of `Φ_order`.
pub fn cyclotomic_radicals(order: u32) -> Result<RadicalFormula> {
    if order == 0 {
        return Err(AntError::InvalidInput("cyclotomic order must be positive"));
    }
    if order > 65_536 {
        return Err(AntError::ResourceLimit("cyclotomic radical order"));
    }
    let mut formula = RadicalFormula::default();
    let unity = formula.unity(order);
    formula.roots = (1..=order)
        .filter(|k| k.gcd(&order) == 1)
        .map(|k| power(&unity, i64::from(k)))
        .collect();
    Ok(formula)
}

fn quartic(
    formula: &mut RadicalFormula,
    a: &BigRational,
    b: &BigRational,
    c: &BigRational,
    d: &BigRational,
) -> [Expr; 4] {
    let p = b - a.pow(2) * BigInt::from(3) / BigInt::from(8);
    let q = c - a * b / BigInt::from(2) + a.pow(3) / BigInt::from(8);
    let r = d - a * c / BigInt::from(4) + a.pow(2) * b / BigInt::from(16)
        - a.pow(4) * BigInt::from(3) / BigInt::from(256);
    let roots = if q.is_zero() {
        let [v, w] = quadratic(formula, rational(p), rational(r));
        let v = formula.root(2, v);
        let w = formula.root(2, w);
        [v.clone(), negate(v), w.clone(), negate(w)]
    } else {
        let [m, ..] = cubic(
            formula,
            &(&p * BigInt::from(2)),
            &(p.pow(2) - r * BigInt::from(4)),
            &-q.pow(2),
        );
        let s = formula.root(2, m.clone());
        let q_over_s = Expr::mul([rational(q), power(&s, -1)]);
        let shared_constant = Expr::add([rational(p), m]);
        let t = times(
            1,
            2,
            Expr::add([shared_constant.clone(), negate(q_over_s.clone())]),
        );
        let u = times(1, 2, Expr::add([shared_constant, q_over_s]));
        let [v, w] = quadratic(formula, s.clone(), t);
        let [x, y] = quadratic(formula, negate(s), u);
        [v, w, x, y]
    };
    translate(roots, -a / BigInt::from(4))
}

fn cubic(
    formula: &mut RadicalFormula,
    a: &BigRational,
    b: &BigRational,
    c: &BigRational,
) -> [Expr; 3] {
    let p = b - a.pow(2) / BigInt::from(3);
    let q = a.pow(3) * BigInt::from(2) / BigInt::from(27) - a * b / BigInt::from(3) + c;
    let omega = formula.unity(3);
    let roots = if p.is_zero() {
        let u = formula.root(3, rational(-q));
        std::array::from_fn(|k| Expr::mul([u.clone(), power(&omega, k as i64)]))
    } else {
        let half_q = q / BigInt::from(2);
        let delta = half_q.pow(2) + (&p / BigInt::from(3)).pow(3);
        let sqrt = formula.root(2, rational(delta));
        let u = formula.root(3, Expr::add([rational(-half_q), sqrt]));
        // Taking a second independent cube root would lose the condition uv = −p/3.
        let v = Expr::mul([rational(-p / BigInt::from(3)), power(&u, -1)]);
        std::array::from_fn(|k| {
            Expr::add([
                Expr::mul([u.clone(), power(&omega, k as i64)]),
                Expr::mul([v.clone(), power(&omega, ((3 - k) % 3) as i64)]),
            ])
        })
    };
    translate(roots, -a / BigInt::from(3))
}

fn quadratic(formula: &mut RadicalFormula, b: Expr, c: Expr) -> [Expr; 2] {
    let delta = Expr::add([power(&b, 2), times(-4, 1, c)]);
    let radical = formula.root(2, delta);
    let minus_b = negate(b);
    [
        times(1, 2, Expr::add([minus_b.clone(), radical.clone()])),
        times(1, 2, Expr::add([minus_b, negate(radical)])),
    ]
}

fn binomial(formula: &mut RadicalFormula, degree: u32, radicand: Expr) -> Vec<Expr> {
    let root = formula.root(degree, radicand);
    let unity = formula.unity(degree);
    (0..degree)
        .map(|k| Expr::mul([root.clone(), power(&unity, i64::from(k))]))
        .collect()
}

fn translate<const N: usize>(roots: [Expr; N], translation: BigRational) -> [Expr; N] {
    let translation = rational(translation);
    roots.map(|value| Expr::add([value, translation.clone()]))
}

fn normalized(value: &BigRational) -> BigRational {
    BigRational::new(value.numer().clone(), value.denom().clone())
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn times(numerator: i64, denominator: i64, value: Expr) -> Expr {
    Expr::mul([
        rational(BigRational::new(numerator.into(), denominator.into())),
        value,
    ])
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn power(value: &Expr, degree: i64) -> Expr {
    Expr::pow(value.clone(), degree)
        .expect("radical divisors are nonzero, and exponents on other values are positive")
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::ToPrimitive;
    use std::{collections::BTreeMap, f64::consts::TAU};
    use symrs_algebra::high_precision::{
        BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
    };
    use symrs_core::ExprView;

    #[test]
    fn formulas_satisfy_polynomials_and_match_all_roots() {
        for coefficients in [
            &[1, 2][..],
            &[5, 1, 2],
            &[1, -3, 0, 1],
            &[1, 2, 0, 0, 1],
            &[1, 0, 1, 0, 1],
            &[-1, -2, 0, 1, 1],
            &[1, 3, -3, -4, 1, 1],
            &[1, 0, -1, 2, -2, 1],
            &[5, 5, 50, 10, 25, 1],
            &[-3, 5, -10, 10, -5, 1],
            &[-2, 0, 0, 0, 0, 1],
        ] {
            let polynomial = UniPolynomial::from_coefficients(
                coefficients
                    .iter()
                    .map(|&n| BigRational::from_integer(n.into())),
            );
            let roots = evaluate(&radical_roots(&polynomial).unwrap());
            let mut reconstructed = vec![complex(1.0, 0.0)];
            for root in roots {
                reconstructed.push(complex(0.0, 0.0));
                for j in (0..reconstructed.len()).rev() {
                    let next = if j > 0 {
                        reconstructed[j - 1].clone()
                    } else {
                        complex(0.0, 0.0)
                    };
                    reconstructed[j] = next
                        .checked_sub(&reconstructed[j].checked_mul(&root).unwrap())
                        .unwrap();
                }
            }
            assert_eq!(reconstructed.len(), coefficients.len());
            for (a, &b) in reconstructed.iter().zip(coefficients) {
                let b = f64::from(b) / f64::from(*coefficients.last().unwrap());
                assert!(
                    (a.real().to_f64().unwrap() - b).abs() < 1e-10,
                    "coefficients {coefficients:?}, got {a} not {b}"
                );
                assert!(a.imaginary().to_f64().unwrap().abs() < 1e-10);
            }
        }
    }

    #[test]
    fn rejects_a_zero_denominator() {
        let malformed = BigRational::new_raw(1.into(), 0.into());
        let polynomial =
            UniPolynomial::from_coefficients([malformed, BigRational::from_integer(1.into())]);
        assert!(matches!(
            radical_roots(&polynomial),
            Err(AntError::InvalidInput(_))
        ));
    }

    #[test]
    fn fourth_roots_of_unity_are_primitive() {
        let roots = evaluate(&cyclotomic_radicals(4).unwrap());
        assert_eq!(roots.len(), 2);
        for root in roots {
            assert!(root.real().to_f64().unwrap().abs() < 1e-14);
            assert!((root.imaginary().to_f64().unwrap().abs() - 1.0).abs() < 1e-14);
        }
    }

    fn evaluate(formula: &RadicalFormula) -> Vec<Complex> {
        let mut values = BTreeMap::new();
        for definition in formula.definitions() {
            match definition {
                RadicalDefinition::Root {
                    symbol,
                    radicand,
                    degree,
                } => {
                    let v = expr(radicand, &values);
                    let (x, y) = (v.real().to_f64().unwrap(), v.imaginary().to_f64().unwrap());
                    let (s, c) = (y.atan2(x) / f64::from(*degree)).sin_cos();
                    let r = x.hypot(y).powf(f64::from(*degree).recip());
                    values.insert(symbol.clone(), complex(r * c, r * s));
                }
                RadicalDefinition::PrimitiveUnity { symbol, order } => {
                    let (s, c) = (TAU / f64::from(*order)).sin_cos();
                    values.insert(symbol.clone(), complex(c, s));
                }
            }
        }
        formula
            .roots()
            .iter()
            .map(|root| expr(root, &values))
            .collect()
    }

    fn expr(expression: &Expr, values: &BTreeMap<Symbol, Complex>) -> Complex {
        match expression.view() {
            ExprView::Rational(r) => complex(r.to_f64().unwrap(), 0.0),
            ExprView::Symbol(s) => values[s].clone(),
            ExprView::Add(terms) => terms.iter().fold(complex(0.0, 0.0), |sum, term| {
                sum.checked_add(&expr(term, values)).unwrap()
            }),
            ExprView::Mul(factors) => factors.iter().fold(complex(1.0, 0.0), |prod, factor| {
                prod.checked_mul(&expr(factor, values)).unwrap()
            }),
            ExprView::Pow { base, exponent } => expr(base, values).checked_pow(exponent).unwrap(),
            _ => panic!("expected a rational expression"),
        }
    }

    fn complex(a: f64, b: f64) -> Complex {
        let precision = BinaryPrecision::new(96).unwrap();
        Complex::new(
            Real::from_f64(a, precision).unwrap(),
            Real::from_f64(b, precision).unwrap(),
        )
        .unwrap()
    }
}
