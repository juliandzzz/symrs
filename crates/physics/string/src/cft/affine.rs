//! Affine current presentations and scalar-shift Sugawara stress tensors.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix, RationalFunctionMatrixError};
use symrs_core::Expr;
use thiserror::Error;

use super::{CftError, Field, Generator, OpeAlgebra, Parity, scalar::normalize};

/// An affine current algebra with a nondegenerate invariant form `g` and
/// Killing form `2 h_dual g`. The level multiplies `g` in the second pole.
#[derive(Debug)]
pub struct AffineAlgebra {
    currents: Vec<Generator>,
    algebra: OpeAlgebra,
    level: Expr,
    h_dual: BigRational,
    inverse_form: Vec<Vec<BigRational>>,
}

/// Invalid affine data or an undefined Sugawara construction.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AffineError {
    #[error("an affine algebra needs at least one current")]
    EmptyBasis,
    #[error("duplicate current name {0:?}")]
    DuplicateCurrent(String),
    #[error("the invariant form must have shape {0} × {0}")]
    FormShape(usize),
    #[error("affine input contains a rational with a zero denominator")]
    InvalidRational,
    #[error("the invariant form is not symmetric at ({0}, {1})")]
    AsymmetricForm(usize, usize),
    #[error("could not invert the invariant form: {0}")]
    FormInversion(#[from] RationalFunctionMatrixError),
    #[error(
        "structure coefficient at {0:?} must have in-range indices and first index < second index"
    )]
    InvalidCoefficientIndex((usize, usize, usize)),
    #[error("duplicate structure coefficient at {0:?}")]
    DuplicateCoefficient((usize, usize, usize)),
    #[error("the bracket fails the Jacobi identity at {0:?}")]
    Jacobi((usize, usize, usize)),
    #[error("the form is not invariant at {0:?}")]
    NonInvariantForm((usize, usize, usize)),
    #[error("the Killing form differs from 2 h_dual g at ({0}, {1})")]
    KillingNormalization(usize, usize),
    #[error("the Sugawara construction is undefined at the critical level k = -h_dual")]
    CriticalLevel,
    #[error(transparent)]
    Ope(#[from] CftError),
}

impl AffineAlgebra {
    /// Constructs currents of weight one in the given basis order.
    ///
    /// The form and structure constants follow the convention of
    /// [`install_affine`]. This constructor additionally requires a
    /// nondegenerate form and `tr(ad J_a ad J_b) = 2 h_dual form[a][b]`.
    /// Use [`install_affine`] for currents that do not admit this scalar shift.
    ///
    /// # Errors
    /// Returns an error for invalid basis, bracket, invariant form, or Killing
    /// normalization. The current algebra is defined even at critical level.
    pub fn new(
        names: impl IntoIterator<Item = impl Into<String>>,
        form: Vec<Vec<BigRational>>,
        structure_constants: impl IntoIterator<Item = ((usize, usize, usize), BigRational)>,
        h_dual: BigRational,
        level: Expr,
    ) -> Result<Self, AffineError> {
        let data = CurrentData::validate(names, form, structure_constants)?;
        let h_dual = normalize_rational(h_dual)?;
        validate_killing_normalization(&data.brackets, &data.form, &h_dual)?;
        let inverse_form = invert_form(&data.form)?;
        let level = normalize(level);
        let mut algebra = OpeAlgebra::default();
        data.register(&mut algebra, &level)?;
        Ok(Self {
            currents: data.currents,
            algebra,
            level,
            h_dual,
            inverse_form,
        })
    }

    /// Constructs the complexified `su(2)` current algebra in the rational
    /// `E, F, H` basis, with `[E,F] = H`, `[H,E] = 2E`, `[H,F] = -2F`,
    /// `g(E,F) = 1`, `g(H,H) = 2`, and `h_dual = 2`.
    ///
    /// # Errors
    /// Returns an error if registration of the current OPEs fails.
    pub fn su2(level: Expr) -> Result<Self, AffineError> {
        let q = |n: i64| BigRational::from_integer(n.into());
        Self::new(
            ["E", "F", "H"],
            vec![
                vec![q(0), q(1), q(0)],
                vec![q(1), q(0), q(0)],
                vec![q(0), q(0), q(2)],
            ],
            [((0, 1, 2), q(1)), ((0, 2, 0), q(-2)), ((1, 2, 1), q(2))],
            q(2),
            level,
        )
    }

    /// The ordered current basis used by the affine data.
    pub fn currents(&self) -> &[Generator] {
        &self.currents
    }

    /// The OPE and normal-ordering engine for these currents.
    pub fn algebra(&self) -> &OpeAlgebra {
        &self.algebra
    }

    /// Returns `sum_ab g^{ab} :J_a J_b: / (2(k + h_dual))`.
    ///
    /// The result is formal on the domain `k + h_dual != 0`.
    ///
    /// # Errors
    /// Returns [`AffineError::CriticalLevel`] if `k + h_dual` is identically zero.
    pub fn sugawara(&self) -> Result<Field, AffineError> {
        let factor = self.inverse_shift()?
            * Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let currents: Vec<_> = self.currents.iter().map(Generator::field).collect();
        let mut casimir = Field::zero();
        for (a, row) in self.inverse_form.iter().enumerate() {
            for (b, entry) in row.iter().enumerate().filter(|(_, entry)| !entry.is_zero()) {
                let product = self.algebra.normal(&currents[a], &currents[b]);
                casimir =
                    casimir.plus(&product.scale(Expr::from_normalized_rational(entry.clone())));
            }
        }
        Ok(casimir.scale(factor))
    }

    /// Returns the Sugawara charge `k dim(g) / (k + h_dual)`.
    /// It is formal on the domain `k + h_dual != 0` even after cancellation.
    ///
    /// # Errors
    /// Returns [`AffineError::CriticalLevel`] if `k + h_dual` is identically zero.
    pub fn central_charge(&self) -> Result<Expr, AffineError> {
        Ok(normalize(
            Expr::integer(self.currents.len()) * &self.level * self.inverse_shift()?,
        ))
    }

    fn inverse_shift(&self) -> Result<Expr, AffineError> {
        let shift = normalize(&self.level + Expr::from_normalized_rational(self.h_dual.clone()));
        if shift.is_zero() {
            return Err(AffineError::CriticalLevel);
        }
        Ok(shift.pow_i64(-1).map_err(CftError::from)?)
    }
}

/// Installs weight-one currents with first pole `[J_a, J_b]` and second
/// pole `level * form[a][b]`. Returns the generators in input basis order.
///
/// Supply `((a, b, c), f)` for the coefficient of `f J_c` in `[J_a, J_b]`,
/// with zero-based indices and `a < b`. Missing entries are zero; antisymmetry
/// supplies the reverse bracket. The form must be symmetric and invariant, but
/// may be degenerate. No condition is imposed on the Killing form.
///
/// # Errors
/// Returns an error for invalid affine data or a conflict with an existing
/// declaration or registered pair. On error, `algebra` is unchanged. On
/// success, OPEs involving other generators are retained; any mixed Jacobi
/// identities are the caller's responsibility.
pub fn install_affine(
    algebra: &mut OpeAlgebra,
    names: impl IntoIterator<Item = impl Into<String>>,
    form: Vec<Vec<BigRational>>,
    structure_constants: impl IntoIterator<Item = ((usize, usize, usize), BigRational)>,
    level: Expr,
) -> Result<Vec<Generator>, AffineError> {
    let data = CurrentData::validate(names, form, structure_constants)?;
    let mut trial = algebra.clone();
    data.register(&mut trial, &normalize(level))?;
    *algebra = trial;
    Ok(data.currents)
}

// brackets[a][b] is the sparse vector of coefficients of [J_a, J_b].
type Brackets = Vec<Vec<BTreeMap<usize, BigRational>>>;

struct CurrentData {
    currents: Vec<Generator>,
    form: Vec<Vec<BigRational>>,
    brackets: Brackets,
}

impl CurrentData {
    fn validate(
        names: impl IntoIterator<Item = impl Into<String>>,
        form: Vec<Vec<BigRational>>,
        structure_constants: impl IntoIterator<Item = ((usize, usize, usize), BigRational)>,
    ) -> Result<Self, AffineError> {
        let currents = make_currents(names)?;
        let form = normalize_form(form, currents.len())?;
        let brackets = make_brackets(structure_constants, currents.len())?;
        validate_jacobi(&brackets)?;
        validate_invariance(&brackets, &form)?;
        Ok(Self {
            currents,
            form,
            brackets,
        })
    }

    fn register(&self, algebra: &mut OpeAlgebra, level: &Expr) -> Result<(), CftError> {
        let fields: Vec<_> = self.currents.iter().map(Generator::field).collect();
        for (a, current) in self.currents.iter().enumerate() {
            for (b, other) in self.currents.iter().enumerate().skip(a) {
                let simple = self.brackets[a][b]
                    .iter()
                    .fold(Field::zero(), |sum, (&c, value)| {
                        sum.plus(&fields[c].scale(Expr::from_normalized_rational(value.clone())))
                    });
                let double =
                    Field::scalar(level * Expr::from_normalized_rational(self.form[a][b].clone()));
                // Reserve regular pairs too, so no existing OPE can survive in conflict.
                algebra.register(current, other, [(1, simple), (2, double)])?;
            }
        }
        Ok(())
    }
}

fn make_currents(
    names: impl IntoIterator<Item = impl Into<String>>,
) -> Result<Vec<Generator>, AffineError> {
    let names: Vec<String> = names.into_iter().map(Into::into).collect();
    if names.is_empty() {
        return Err(AffineError::EmptyBasis);
    }
    let mut seen = BTreeSet::new();
    for name in &names {
        if !seen.insert(name) {
            return Err(AffineError::DuplicateCurrent(name.clone()));
        }
    }
    Ok(names
        .into_iter()
        .map(|name| Generator::new(name, Parity::Bosonic, BigRational::one()))
        .collect())
}

fn normalize_form(
    form: Vec<Vec<BigRational>>,
    dimension: usize,
) -> Result<Vec<Vec<BigRational>>, AffineError> {
    if form.len() != dimension || form.iter().any(|row| row.len() != dimension) {
        return Err(AffineError::FormShape(dimension));
    }
    let form: Vec<Vec<_>> = form
        .into_iter()
        .map(|row| row.into_iter().map(normalize_rational).collect())
        .collect::<Result<_, _>>()?;
    for (a, row) in form.iter().enumerate() {
        for (b, entry) in row.iter().enumerate().skip(a + 1) {
            if entry != &form[b][a] {
                return Err(AffineError::AsymmetricForm(a, b));
            }
        }
    }
    Ok(form)
}

fn normalize_rational(value: BigRational) -> Result<BigRational, AffineError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(AffineError::InvalidRational);
    }
    Ok(BigRational::new(numerator, denominator))
}

fn make_brackets(
    coefficients: impl IntoIterator<Item = ((usize, usize, usize), BigRational)>,
    dimension: usize,
) -> Result<Brackets, AffineError> {
    let mut brackets = vec![vec![BTreeMap::new(); dimension]; dimension];
    for (index @ (a, b, c), coefficient) in coefficients {
        if a >= b || b >= dimension || c >= dimension {
            return Err(AffineError::InvalidCoefficientIndex(index));
        }
        let coefficient = normalize_rational(coefficient)?;
        if brackets[a][b].insert(c, coefficient.clone()).is_some() {
            return Err(AffineError::DuplicateCoefficient(index));
        }
        brackets[b][a].insert(c, -coefficient);
    }
    Ok(brackets)
}

fn validate_jacobi(brackets: &Brackets) -> Result<(), AffineError> {
    let dimension = brackets.len();
    for a in 0..dimension {
        for b in a + 1..dimension {
            for c in b + 1..dimension {
                let mut residual = BTreeMap::<_, BigRational>::new();
                for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
                    for (&m, inner) in &brackets[j][k] {
                        for (&n, outer) in &brackets[i][m] {
                            *residual.entry(n).or_default() += inner * outer;
                        }
                    }
                }
                if residual.values().any(|value| !value.is_zero()) {
                    return Err(AffineError::Jacobi((a, b, c)));
                }
            }
        }
    }
    Ok(())
}

fn validate_invariance(brackets: &Brackets, form: &[Vec<BigRational>]) -> Result<(), AffineError> {
    let lowered = |a: usize, b: usize, c: usize| {
        brackets[a][b]
            .iter()
            .map(|(&m, value)| value * &form[m][c])
            .sum::<BigRational>()
    };
    for a in 0..form.len() {
        for b in 0..form.len() {
            for c in 0..form.len() {
                if lowered(a, b, c) != lowered(b, c, a) {
                    return Err(AffineError::NonInvariantForm((a, b, c)));
                }
            }
        }
    }
    Ok(())
}

fn validate_killing_normalization(
    brackets: &Brackets,
    form: &[Vec<BigRational>],
    h_dual: &BigRational,
) -> Result<(), AffineError> {
    let twice_h_dual = h_dual + h_dual;
    for (a, row) in form.iter().enumerate() {
        for (b, entry) in row.iter().enumerate().skip(a) {
            let trace: BigRational = brackets[a]
                .iter()
                .enumerate()
                .flat_map(|(i, outputs)| {
                    outputs.iter().filter_map(move |(&j, coefficient)| {
                        brackets[b][j].get(&i).map(|other| coefficient * other)
                    })
                })
                .sum();
            if trace != &twice_h_dual * entry {
                return Err(AffineError::KillingNormalization(a, b));
            }
        }
    }
    Ok(())
}

fn invert_form(form: &[Vec<BigRational>]) -> Result<Vec<Vec<BigRational>>, AffineError> {
    let matrix = RationalFunctionMatrix::from_rows(
        form.iter()
            .map(|row| {
                row.iter()
                    .cloned()
                    .map(RationalFunction::from_rational)
                    .collect()
            })
            .collect(),
    )?;
    let inverse = matrix.inverse()?;
    Ok(inverse
        .iter_rows()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    entry
                        .as_rational()
                        .expect("the inverse of an exact rational matrix is rational")
                })
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cft::Jet;
    use symrs_core::{int, sym};

    #[test]
    fn su2_currents_and_sugawara_at_symbolic_level() {
        let k = sym("k");
        let aff = AffineAlgebra::su2(k.clone()).unwrap();
        let [e, f, h] = aff.currents() else {
            panic!("expected E, F, H")
        };
        let ope = aff.algebra();
        let identity = Field::scalar(k.clone());
        assert_eq!(
            ope.ope(&e.field(), &f.field()),
            BTreeMap::from([(1, h.field()), (2, identity.clone())])
        );
        assert_eq!(
            ope.ope(&f.field(), &e.field()),
            BTreeMap::from([(1, h.field().scale(int(-1))), (2, identity)])
        );
        assert_eq!(
            ope.ope(&h.field(), &h.field()),
            BTreeMap::from([(2, Field::scalar(int(2) * &k))])
        );
        assert!(ope.jacobi(&e.field(), &f.field(), &h.field()).is_empty());

        let shift = &k + int(2);
        let actual = aff.sugawara().unwrap();
        let undivided = Field::word(vec![jet(e, 0), jet(f, 0)])
            .scale(int(4))
            .plus(&Field::word(vec![jet(h, 0), jet(h, 0)]))
            .minus(&Field::word(vec![jet(h, 1)]).scale(int(2)));
        assert_eq!(
            actual,
            undivided.scale(int(1).div(&(int(4) * &shift)).unwrap())
        );
        assert_virasoro_and_primary_currents(&aff, &actual, (int(3) * &k).div(&shift).unwrap());
    }

    #[test]
    fn split_form_nilpotent_sugawara_at_symbolic_level() {
        // The cotangent algebra of the Heisenberg Lie algebra, with commuting
        // dual generators P, Q, R and invariant pairings X:P, Y:Q, Z:R.
        let mut form = vec![vec![q(0); 6]; 6];
        for i in 0..3 {
            form[i][i + 3] = q(1);
            form[i + 3][i] = q(1);
        }
        let k = sym("k");
        let aff = AffineAlgebra::new(
            ["X", "Y", "Z", "P", "Q", "R"],
            form,
            [((0, 1, 2), q(1)), ((0, 5, 4), q(-1)), ((1, 5, 3), q(1))],
            q(0),
            k.clone(),
        )
        .unwrap();
        let [x, y, z, p, q_dual, r] = aff.currents() else {
            panic!("expected six currents")
        };
        let ope = aff.algebra();
        assert_eq!(
            ope.ope(&x.field(), &y.field()),
            BTreeMap::from([(1, z.field())])
        );
        assert_eq!(
            ope.ope(&x.field(), &r.field()),
            BTreeMap::from([(1, q_dual.field().scale(int(-1)))])
        );
        assert_eq!(
            ope.ope(&x.field(), &p.field()),
            BTreeMap::from([(2, Field::scalar(k))])
        );
        assert!(ope.jacobi(&x.field(), &y.field(), &r.field()).is_empty());
        assert_virasoro_and_primary_currents(&aff, &aff.sugawara().unwrap(), int(6));
    }

    #[test]
    fn installs_sl2_with_central_currents_and_a_degenerate_form() {
        let k = sym("k");
        let spectator = Generator::new("spectator", Parity::Bosonic, q(1));
        let mut ope = OpeAlgebra::default();
        ope.register(&spectator, &spectator, [(2, Field::scalar(int(7)))])
            .unwrap();

        let currents = install_affine(
            &mut ope,
            ["E", "F", "H", "U", "R"],
            vec![
                vec![q(0), q(1), q(0), q(0), q(0)],
                vec![q(1), q(0), q(0), q(0), q(0)],
                vec![q(0), q(0), q(2), q(0), q(0)],
                vec![q(0), q(0), q(0), q(3), q(0)],
                vec![q(0), q(0), q(0), q(0), q(0)],
            ],
            [((0, 1, 2), q(1)), ((0, 2, 0), q(-2)), ((1, 2, 1), q(2))],
            k.clone(),
        )
        .unwrap();
        let [e, f, h, u, r] = currents.as_slice() else {
            panic!("expected five currents")
        };
        assert_eq!(
            ope.ope(&e.field(), &f.field()),
            BTreeMap::from([(1, h.field()), (2, Field::scalar(k.clone()))])
        );
        assert_eq!(
            ope.ope(&u.field(), &u.field()),
            BTreeMap::from([(2, Field::scalar(int(3) * &k))])
        );
        assert!(ope.ope(&u.field(), &h.field()).is_empty());
        assert!(ope.ope(&r.field(), &r.field()).is_empty());
        assert_eq!(
            ope.ope(&spectator.field(), &spectator.field()),
            BTreeMap::from([(2, Field::scalar(int(7)))])
        );
    }

    #[test]
    fn installer_rolls_back_if_even_a_regular_pair_is_already_registered() {
        let a = Generator::new("A", Parity::Bosonic, q(1));
        let b = Generator::new("B", Parity::Bosonic, q(1));
        let mut ope = OpeAlgebra::default();
        ope.register(&b, &b, [(2, Field::scalar(int(7)))]).unwrap();

        let result = install_affine(
            &mut ope,
            ["A", "B"],
            vec![vec![q(1), q(0)], vec![q(0), q(0)]],
            [],
            int(1),
        );
        assert!(
            matches!(result, Err(AffineError::Ope(CftError::DuplicatePair(left, right))) if left == "B" && right == "B")
        );
        assert!(ope.ope(&a.field(), &a.field()).is_empty());
        assert_eq!(
            ope.ope(&b.field(), &b.field()),
            BTreeMap::from([(2, Field::scalar(int(7)))])
        );
    }

    #[test]
    fn critical_level_keeps_currents_but_has_no_sugawara_tensor() {
        let aff = AffineAlgebra::su2(int(-2)).unwrap();
        let h = &aff.currents()[2].field();
        assert_eq!(
            aff.algebra().ope(h, h),
            BTreeMap::from([(2, Field::scalar(int(-4)))])
        );
        assert!(matches!(aff.sugawara(), Err(AffineError::CriticalLevel)));
        assert!(matches!(
            aff.central_charge(),
            Err(AffineError::CriticalLevel)
        ));
    }

    #[test]
    fn rejects_non_lie_and_non_invariant_inputs_independently() {
        let non_lie = AffineAlgebra::new(
            ["A", "B", "C", "D", "E"],
            identity(5),
            [
                ((0, 1, 2), q(1)),
                ((0, 2, 1), q(-1)),
                ((1, 2, 0), q(1)),
                ((0, 3, 4), q(1)),
                ((0, 4, 3), q(-1)),
                ((3, 4, 0), q(1)),
            ],
            q(0),
            int(1),
        );
        assert!(matches!(non_lie, Err(AffineError::Jacobi(_))));

        let non_invariant = AffineAlgebra::new(
            ["X", "Y", "Z"],
            identity(3),
            [((0, 1, 2), q(1))],
            q(0),
            int(1),
        );
        assert!(matches!(
            non_invariant,
            Err(AffineError::NonInvariantForm(_))
        ));

        let wrong_shift = AffineAlgebra::new(["A"], identity(1), [], q(1), int(1));
        assert!(matches!(
            wrong_shift,
            Err(AffineError::KillingNormalization(0, 0))
        ));
    }

    #[test]
    fn rejects_invalid_structure_indices_and_duplicate_coefficients() {
        let construct = |bin| AffineAlgebra::new(["A", "B"], identity(2), bin, q(0), int(1));
        assert!(matches!(
            construct([((1, 0, 0), q(1)), ((0, 1, 1), q(0))]),
            Err(AffineError::InvalidCoefficientIndex((1, 0, 0)))
        ));
        assert!(matches!(
            construct([((0, 1, 2), q(1)), ((0, 1, 1), q(0))]),
            Err(AffineError::InvalidCoefficientIndex((0, 1, 2)))
        ));
        assert!(matches!(
            construct([((0, 1, 0), q(0)), ((0, 1, 0), q(1))]),
            Err(AffineError::DuplicateCoefficient((0, 1, 0)))
        ));
    }

    #[test]
    fn rejects_invalid_basis_and_form() {
        let construct = |names, form| AffineAlgebra::new(names, form, [], q(0), int(1));
        assert!(matches!(
            construct(["A", "A"], identity(2)),
            Err(AffineError::DuplicateCurrent(_))
        ));
        assert!(matches!(
            construct(["A", "B"], identity(1)),
            Err(AffineError::FormShape(2))
        ));
        assert!(matches!(
            construct(["A", "B"], vec![vec![q(1), q(1)], vec![q(0), q(1)]]),
            Err(AffineError::AsymmetricForm(0, 1))
        ));
        assert!(matches!(
            construct(["A", "B"], vec![vec![q(1), q(1)]; 2]),
            Err(AffineError::FormInversion(
                RationalFunctionMatrixError::Singular
            ))
        ));
        let raw = BigRational::new_raw(1.into(), 0.into());
        assert!(matches!(
            construct(["A", "B"], vec![vec![raw, q(0)], vec![q(0), q(1)]]),
            Err(AffineError::InvalidRational)
        ));
        assert!(matches!(
            AffineAlgebra::new(Vec::<String>::new(), vec![], [], q(0), int(1)),
            Err(AffineError::EmptyBasis)
        ));
    }

    fn assert_virasoro_and_primary_currents(aff: &AffineAlgebra, t: &Field, charge: Expr) {
        let ope = aff.algebra();
        assert_eq!(
            Field::scalar(aff.central_charge().unwrap()),
            Field::scalar(charge.clone())
        );
        assert_eq!(
            ope.ope(t, t),
            BTreeMap::from([
                (1, ope.derivative(t, 1)),
                (2, t.scale(int(2))),
                (4, Field::scalar(charge.div(&int(2)).unwrap())),
            ])
        );
        for j in aff.currents().iter().map(Generator::field) {
            assert_eq!(
                ope.ope(t, &j),
                BTreeMap::from([(1, ope.derivative(&j, 1)), (2, j)])
            );
        }
    }

    fn jet(generator: &Generator, order: usize) -> Jet {
        Jet {
            generator: generator.clone(),
            order,
        }
    }

    fn identity(dimension: usize) -> Vec<Vec<BigRational>> {
        (0..dimension)
            .map(|a| (0..dimension).map(|b| q(i64::from(a == b))).collect())
            .collect()
    }

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }
}
