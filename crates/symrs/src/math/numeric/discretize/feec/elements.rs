//! Moment-dual polynomial finite elements in the exact reference de Rham complexes.

use num_rational::BigRational;
use symrs_algebra::{RationalFunction, linear::matrix::RationalFunctionMatrix};
use symrs_core::Expr;

use super::{FeecError, ReferenceForm, forms::coordinate};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolynomialFamily {
    /// `P_r⁻ Λ^k`; for k=1 this includes first-kind Nédélec edge elements.
    Trimmed,
    /// `P_r Λ^k`; for k=n−1 this gives BDM elements.
    Full,
}

/// Canonical moment interpolation onto the selected polynomial differential-form space.
#[derive(Clone, Debug)]
pub struct FeecElement {
    dimension: usize,
    degree: usize,
    moments: Vec<Moment>,
    basis: Vec<ReferenceForm>,
}

impl FeecElement {
    /// FEEC polynomial order r. Trimmed r=1 gives Whitney forms, and
    /// trimmed r=s+1 at degree n−1 gives Raviart–Thomas of conventional order s.
    pub fn new(
        dimension: usize,
        degree: usize,
        order: u32,
        family: PolynomialFamily,
    ) -> Result<Self, FeecError> {
        if !(1..=3).contains(&dimension) || degree > dimension || order == 0 {
            return Err(FeecError::Parameters);
        }
        let polynomial_basis = polynomial_basis(dimension, degree, i64::from(order), family)?;
        let moments = moments(dimension, degree, i64::from(order), family)?;
        let basis = dual_basis(dimension, degree, &polynomial_basis, &moments)?;
        Ok(Self {
            dimension,
            degree,
            moments,
            basis,
        })
    }

    pub fn nedelec(dimension: usize, order: u32) -> Result<Self, FeecError> {
        Self::new(dimension, 1, order, PolynomialFamily::Trimmed)
    }

    pub fn raviart_thomas(dimension: usize, conventional_order: u32) -> Result<Self, FeecError> {
        let codimension_one = dimension.checked_sub(1).ok_or(FeecError::Parameters)?;
        let order = conventional_order
            .checked_add(1)
            .ok_or(FeecError::Parameters)?;
        Self::new(dimension, codimension_one, order, PolynomialFamily::Trimmed)
    }

    pub fn bdm(dimension: usize, order: u32) -> Result<Self, FeecError> {
        let codimension_one = dimension.checked_sub(1).ok_or(FeecError::Parameters)?;
        Self::new(dimension, codimension_one, order, PolynomialFamily::Full)
    }

    pub fn shape_functions(&self) -> &[ReferenceForm] {
        &self.basis
    }

    pub fn degrees_of_freedom(&self, form: &ReferenceForm) -> Result<Vec<BigRational>, FeecError> {
        if form.shape() != (self.dimension, self.degree) {
            return Err(FeecError::Parameters);
        }
        self.moments.iter().map(|m| m.apply(form)).collect()
    }

    pub fn interpolate(&self, form: &ReferenceForm) -> Result<ReferenceForm, FeecError> {
        let mut result = ReferenceForm::zero(self.dimension, self.degree);
        for (dof, shape) in self.degrees_of_freedom(form)?.iter().zip(&self.basis) {
            result.add_scaled(shape, dof)?;
        }
        Ok(result)
    }
}

#[derive(Clone, Debug)]
struct Moment {
    face: Vec<usize>,
    test: ReferenceForm,
}

impl Moment {
    fn apply(&self, form: &ReferenceForm) -> Result<BigRational, FeecError> {
        form.trace(&self.face)?.wedge(&self.test)?.integrate()
    }
}

fn moments(
    dimension: usize,
    degree: usize,
    order: i64,
    family: PolynomialFamily,
) -> Result<Vec<Moment>, FeecError> {
    let mut moments = Vec::new();
    for face_degree in degree..=dimension {
        let base_order = order + degree as i64 - face_degree as i64;
        let (test_family, test_order) = match family {
            PolynomialFamily::Full => (PolynomialFamily::Trimmed, base_order),
            PolynomialFamily::Trimmed => (PolynomialFamily::Full, base_order - 1),
        };
        let tests = polynomial_basis(face_degree, face_degree - degree, test_order, test_family)?;
        for vertex_mask in blades(dimension + 1, face_degree + 1) {
            let face: Vec<_> = (0..=dimension)
                .filter(|v| vertex_mask & (1 << v) != 0)
                .collect();
            moments.extend(tests.iter().cloned().map(|test| Moment {
                face: face.clone(),
                test,
            }));
        }
    }
    Ok(moments)
}

fn dual_basis(
    dimension: usize,
    degree: usize,
    polynomials: &[ReferenceForm],
    moments: &[Moment],
) -> Result<Vec<ReferenceForm>, FeecError> {
    assert_eq!(
        polynomials.len(),
        moments.len(),
        "the FEEC moments are unisolvent"
    );
    let n = moments.len();
    let mut entries = Vec::with_capacity(n * n);
    for moment in moments {
        for polynomial in polynomials {
            entries.push(RationalFunction::from(moment.apply(polynomial)?));
        }
    }
    let inverse = RationalFunctionMatrix::new(n, n, entries)?.inverse()?;
    let mut basis = Vec::with_capacity(n);
    for j in 0..n {
        let mut shape = ReferenceForm::zero(dimension, degree);
        for (i, polynomial) in polynomials.iter().enumerate() {
            shape.add_scaled(polynomial, &inverse[(i, j)].as_rational().unwrap())?;
        }
        basis.push(shape);
    }
    Ok(basis)
}

fn polynomial_basis(
    dimension: usize,
    degree: usize,
    order: i64,
    family: PolynomialFamily,
) -> Result<Vec<ReferenceForm>, FeecError> {
    if order < 0 {
        return Ok(Vec::new());
    }
    let trimmed = family == PolynomialFamily::Trimmed && degree != 0;
    let max_full_order = order - i64::from(trimmed);
    let mut basis = Vec::new();
    for total in 0..=max_full_order {
        for powers in monomial_powers(dimension, total as u32) {
            let coefficient = monomial(&powers)?;
            for mask in blades(dimension, degree) {
                basis.push(ReferenceForm::from_coefficients(
                    dimension,
                    degree,
                    [(mask, coefficient.clone())],
                )?);
            }
        }
    }
    if trimmed && order > 0 && degree < dimension {
        append_koszul_basis(dimension, degree, (order - 1) as u32, &mut basis)?;
    }
    Ok(basis)
}

fn append_koszul_basis(
    dimension: usize,
    degree: usize,
    total: u32,
    basis: &mut Vec<ReferenceForm>,
) -> Result<(), FeecError> {
    for powers in monomial_powers(dimension, total) {
        let coefficient = monomial(&powers)?;
        let active = powers
            .iter()
            .enumerate()
            .fold(0_u8, |mask, (i, &e)| mask | (u8::from(e != 0) << i));
        for mask in blades(dimension, degree + 1) {
            // Within multidegree β, contraction of wedges containing the first active
            // index gives independent leading wedges omitting that index.
            if (mask | active).trailing_zeros() != mask.trailing_zeros() {
                continue;
            }
            let coefficients = (0..dimension)
                .filter(|i| mask & (1 << i) != 0)
                .enumerate()
                .map(|(position, i)| {
                    let x = Expr::symbol(coordinate(i).name()) * coefficient.clone();
                    (
                        mask ^ (1 << i),
                        if position.is_multiple_of(2) { x } else { -x },
                    )
                });
            basis.push(ReferenceForm::from_coefficients(
                dimension,
                degree,
                coefficients,
            )?);
        }
    }
    Ok(())
}

fn blades(dimension: usize, degree: usize) -> impl Iterator<Item = u8> {
    (0_u8..1 << dimension).filter(move |mask| mask.count_ones() as usize == degree)
}

fn monomial_powers(dimension: usize, total: u32) -> Vec<Vec<u32>> {
    if dimension == 0 {
        return if total == 0 {
            vec![Vec::new()]
        } else {
            Vec::new()
        };
    }
    (0..=total)
        .flat_map(|first| {
            monomial_powers(dimension - 1, total - first)
                .into_iter()
                .map(move |tail| std::iter::once(first).chain(tail).collect())
        })
        .collect()
}

fn monomial(powers: &[u32]) -> Result<Expr, FeecError> {
    powers
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e != 0)
        .try_fold(Expr::integer(1), |p, (i, &e)| {
            Ok(p * Expr::pow(Expr::symbol(coordinate(i).name()), e as i64)?)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::numeric::discretize::feec::whitney_form;

    #[test]
    fn edge_face_and_bdm_moments_are_kronecker_dual() {
        for (element, expected) in [
            (FeecElement::nedelec(3, 1), 6),
            (FeecElement::raviart_thomas(3, 0), 4),
            (FeecElement::bdm(3, 1), 12),
            (FeecElement::nedelec(2, 2), 8),
            (FeecElement::raviart_thomas(2, 1), 8),
            (FeecElement::bdm(2, 2), 12),
        ] {
            let element = element.unwrap();
            assert_eq!(element.shape_functions().len(), expected);
            for (i, shape) in element.shape_functions().iter().enumerate() {
                let dofs = element.degrees_of_freedom(shape).unwrap();
                let exact: Vec<_> = (0..expected)
                    .map(|j| BigRational::from_integer(u8::from(i == j).into()))
                    .collect();
                assert_eq!(dofs, exact);
            }
        }
        let edge = FeecElement::nedelec(3, 1).unwrap();
        assert!(
            edge.interpolate(&whitney_form(3, &[0, 2]).unwrap())
                .unwrap()
                .equivalent(&whitney_form(3, &[0, 2]).unwrap())
        );
    }

    #[test]
    fn trimmed_moment_projection_commutes_with_d_in_triangle_and_tetrahedron() {
        for n in [2, 3] {
            for k in 0..n {
                let p = FeecElement::new(n, k, 2, PolynomialFamily::Trimmed).unwrap();
                let dp = FeecElement::new(n, k + 1, 2, PolynomialFamily::Trimmed).unwrap();
                let coefficient = Expr::pow(Expr::symbol("x1"), 3).unwrap()
                    + Expr::pow(Expr::symbol("x2"), 3).unwrap();
                let test =
                    ReferenceForm::from_coefficients(n, k, [((1 << k) - 1, coefficient)]).unwrap();
                let lhs = p.interpolate(&test).unwrap().exterior_derivative().unwrap();
                let rhs = dp
                    .interpolate(&test.exterior_derivative().unwrap())
                    .unwrap();
                assert!(lhs.equivalent(&rhs), "dimension {n}, degree {k}");
            }
        }
    }

    #[test]
    fn trimmed_reference_de_rham_complex_is_exact() {
        for order in [1, 2] {
            let elements = (0..=3)
                .map(|k| FeecElement::new(3, k, order, PolynomialFamily::Trimmed).unwrap())
                .collect::<Vec<_>>();
            let mut incoming = 1; // Constants inject into the scalar polynomial space.
            for pair in elements.windows(2) {
                let source = &pair[0];
                let target = &pair[1];
                let derivative_columns = source
                    .shape_functions()
                    .iter()
                    .map(|shape| {
                        let derivative = shape.exterior_derivative().unwrap();
                        assert!(
                            target
                                .interpolate(&derivative)
                                .unwrap()
                                .equivalent(&derivative)
                        );
                        target.degrees_of_freedom(&derivative).unwrap()
                    })
                    .collect::<Vec<_>>();
                let (m, n) = (
                    target.shape_functions().len(),
                    source.shape_functions().len(),
                );
                let entries = (0..m)
                    .flat_map(|i| {
                        derivative_columns
                            .iter()
                            .map(move |d| RationalFunction::from(d[i].clone()))
                    })
                    .collect();
                let rank = RationalFunctionMatrix::new(m, n, entries)
                    .unwrap()
                    .rank()
                    .unwrap();
                assert_eq!(n - rank, incoming);
                incoming = rank;
            }
            assert_eq!(incoming, elements[3].shape_functions().len());
        }
    }
}
