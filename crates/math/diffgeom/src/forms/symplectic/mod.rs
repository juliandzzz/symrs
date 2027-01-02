//! Exact local symplectic, Poisson, and contact calculations in real coordinate charts.
//! Identities are certified on the returned common domain, with smoothness on that
//! domain assumed. These APIs do not infer domains, find charts, or construct global quotients.

use symrs::{DomainCondition, Expr, ExprError, Symbol};
use thiserror::Error;

use super::{DifferentialForm, FormError, Terms};
use crate::GeometryError;
use crate::metric::{Chart, FieldBlock};
use crate::scalar::{bridge_error, is_zero, negate, normalize, partial};

mod chart_map;
mod poisson;
mod reduction;

pub use chart_map::ChartMap;
pub use poisson::PoissonBivector;
pub use reduction::{LocalQuotient, LocalReduction, MomentMap};

/// Failure to certify a local geometric structure or map.
#[derive(Debug, Error)]
pub enum SymplecticError {
    #[error(transparent)]
    Form(#[from] FormError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error("expected a form of degree {expected}, got {actual}")]
    FormDegree { expected: isize, actual: isize },
    #[error("symplectic coordinates must have even dimension, got {0}")]
    SymplecticDimension(usize),
    #[error("contact coordinates must have odd dimension, got {0}")]
    ContactDimension(usize),
    #[error("could not certify that the symplectic form is closed")]
    NotClosed,
    #[error("the symplectic top exterior power vanishes identically")]
    DegenerateSymplecticForm,
    #[error("the contact volume form vanishes identically")]
    DegenerateContactForm,
    #[error("could not certify the Poisson Jacobi identity at indices ({0}, {1}, {2})")]
    Jacobi(usize, usize, usize),
    #[error("the two forms were not certified equal under pullback")]
    PullbackMismatch,
    #[error("coordinate {0:?} would be treated as a parameter in a different chart")]
    CoordinateCapture(Symbol),
    #[error("a domain restriction is identically violated")]
    EmptyDomain,
    #[error("the moment map target must have a homogeneous linear Lie–Poisson bivector")]
    NotLiePoisson,
    #[error("could not certify infinitesimal equivariance at indices ({0}, {1})")]
    NotEquivariant(usize, usize),
    #[error("a moment level must be independent of coordinate {0:?}")]
    CoordinateDependentLevel(Symbol),
    #[error("the level chart must have dimension {expected}, got {actual}")]
    LevelDimension { expected: usize, actual: usize },
    #[error("could not certify that the level map has the specified moment value at index {0}")]
    LevelMismatch(usize),
    #[error("could not certify that the moment map is regular along the level chart")]
    NonregularLevel,
    #[error("could not certify that the level map is an immersion")]
    NotImmersion,
    #[error("could not certify that the quotient projection is a submersion")]
    NotSubmersion,
    #[error("could not certify that the restricted form descends through the quotient projection")]
    NoDescent,
}

type Result<T> = std::result::Result<T, SymplecticError>;

impl From<ExprError> for SymplecticError {
    fn from(error: ExprError) -> Self {
        GeometryError::from(error).into()
    }
}

/// A closed two-form, nondegenerate on its recorded domain.
#[derive(Clone, Debug)]
pub struct SymplecticForm {
    form: DifferentialForm,
    poisson: PoissonBivector,
}

impl SymplecticForm {
    /// Certifies closure and restricts to the locus where the top wedge power is nonzero.
    ///
    /// # Errors
    /// Rejects the wrong degree or dimension, unproved closure, an identically
    /// degenerate form, or failure of exact symbolic arithmetic.
    pub fn new(mut form: DifferentialForm) -> Result<Self> {
        require_degree(&form, 2)?;
        let dimension = even_dimension(form.chart())?;
        let derivative = form.exterior_derivative()?;
        if !derivative.is_zero() {
            return Err(SymplecticError::NotClosed);
        }
        form.domain.extend(derivative.domain);
        let block = FieldBlock::new(&skew_rows(&form, None)?)?;
        let det = block
            .nonzero_determinant()
            .ok_or(SymplecticError::DegenerateSymplecticForm)?;
        let mut terms = form.accumulator();
        terms.include(restrict_nonzero(det).domain_conditions());
        let (inverse, bridge) = block.inverse()?;
        for i in 0..dimension {
            symrs::check_cancelled().map_err(GeometryError::from)?;
            for j in i + 1..dimension {
                if !inverse[(i, j)].is_zero() {
                    let entry = bridge.restore(&inverse[(i, j)]).map_err(bridge_error)?;
                    terms.push(vec![i, j], negate(entry));
                }
            }
        }
        let components = terms.finish(form.chart.clone(), 2)?;
        check_domain(&components.domain)?;
        form.domain = components.domain.clone();
        let poisson = PoissonBivector::from_verified_components(components);
        Ok(Self { form, poisson })
    }

    /// Constructs Σ dqᵢ ∧ dpᵢ for coordinates ordered `(q₁,…,qₙ,p₁,…,pₙ)`.
    ///
    /// # Errors
    /// Returns an error for an odd-dimensional chart.
    pub fn canonical(chart: Chart) -> Result<Self> {
        let form = poisson::canonical_components(chart)?;
        let poisson = PoissonBivector::from_verified_components(form.clone());
        Ok(Self { form, poisson })
    }

    /// The two-form with its common regular-domain restrictions.
    pub fn form(&self) -> &DifferentialForm {
        &self.form
    }

    /// The Poisson bivector Π = −Ω⁻¹ for Ωᵢⱼ = ω(∂ᵢ, ∂ⱼ).
    pub fn poisson_bivector(&self) -> &PoissonBivector {
        &self.poisson
    }

    /// Returns the coordinate components of X_H defined by i_X ω = dH.
    ///
    /// # Errors
    /// Returns an error for a proven domain violation or exact symbolic failure.
    pub fn hamiltonian_vector_field(&self, hamiltonian: &Expr) -> Result<Vec<Expr>> {
        let gradient = gradient(hamiltonian, self.form.chart())?;
        let vector = self.poisson.sharp(&gradient)?;
        let domain: std::collections::BTreeSet<_> =
            vector.iter().flat_map(Expr::domain_conditions).collect();
        check_domain(domain)?;
        Ok(vector)
    }
}

/// A one-form α satisfying α ∧ (dα)ⁿ ≠ 0 on its recorded domain.
#[derive(Clone, Debug)]
pub struct ContactForm {
    form: DifferentialForm,
    reeb: Vec<Expr>,
}

impl ContactForm {
    /// Certifies the contact condition and computes the unique Reeb vector field.
    ///
    /// # Errors
    /// Rejects the wrong degree, even dimension, an identically vanishing contact
    /// volume, or failure of exact symbolic arithmetic.
    pub fn new(mut form: DifferentialForm) -> Result<Self> {
        require_degree(&form, 1)?;
        let dimension = form.chart().dimension();
        if dimension.is_multiple_of(2) {
            return Err(SymplecticError::ContactDimension(dimension));
        }
        let derivative = form.exterior_derivative()?;
        let (det, reeb) = contact_solution(&form, &derivative)?;
        form.domain.extend(derivative.domain);
        form.domain
            .extend(restrict_nonzero(det).domain_conditions().iter().cloned());
        form.domain.extend(
            reeb.iter()
                .flat_map(|value| value.domain_conditions().iter().cloned()),
        );
        check_domain(&form.domain)?;
        let reeb = reeb.into_iter().map(|value| form.guard(value)).collect();
        Ok(Self { form, reeb })
    }

    /// The contact one-form with its common regular-domain restrictions.
    pub fn form(&self) -> &DifferentialForm {
        &self.form
    }

    /// The coordinate components of R, normalized by α(R) = 1 and i_R dα = 0.
    pub fn reeb_vector_field(&self) -> &[Expr] {
        &self.reeb
    }
}

// A coordinate in the radical of dα fixes the Reeb direction if the
// complementary minor is invertible. Expanding the bordered determinant
// along that row and column eliminates all other (often variable) αᵢ.
fn contact_solution(
    alpha: &DifferentialForm,
    derivative: &DifferentialForm,
) -> Result<(Expr, Vec<Expr>)> {
    let dimension = alpha.chart().dimension();
    let mut rows = skew_rows(derivative, Some(alpha))?;
    if let Some(axis) = rows[..dimension]
        .iter()
        .position(|row| row[..dimension].iter().all(is_zero))
    {
        let scale = normalize(rows[axis][dimension].clone())?;
        if is_zero(&scale) {
            return Err(SymplecticError::DegenerateContactForm);
        }
        rows.pop();
        rows.swap_remove(axis);
        for row in &mut rows {
            symrs::check_cancelled().map_err(GeometryError::from)?;
            row.pop();
            row.swap_remove(axis);
        }
        let minor = crate::metric::determinant(&rows)?;
        if is_zero(&minor) {
            return Err(SymplecticError::DegenerateContactForm);
        }
        let mut reeb = vec![Expr::integer(0); dimension];
        reeb[axis] = Expr::pow(scale.clone(), -1)?;
        return Ok((Expr::pow(scale, 2)? * minor, reeb));
    }
    let block = FieldBlock::new(&rows)?;
    let det = block
        .nonzero_determinant()
        .ok_or(SymplecticError::DegenerateContactForm)?;
    // The last column of −[[dα, α], [−αᵀ, 0]]⁻¹ solves dα R = 0, αᵀR = 1.
    let (inverse, bridge) = block.inverse()?;
    let mut reeb = Vec::with_capacity(dimension);
    for i in 0..dimension {
        let entry = bridge
            .restore(&inverse[(i, dimension)])
            .map_err(bridge_error)?;
        reeb.push(normalize(negate(entry))?);
    }
    Ok((det, reeb))
}

// det Ω = Pf(Ω)². Working with the skew matrix avoids intermediate wedge powers.
fn skew_rows(
    two_form: &DifferentialForm,
    border: Option<&DifferentialForm>,
) -> Result<Vec<Vec<Expr>>> {
    let dimension = two_form.chart.dimension();
    let size = dimension
        .checked_add(usize::from(border.is_some()))
        .ok_or(GeometryError::SizeOverflow)?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(size).map_err(GeometryError::from)?;
    for _ in 0..size {
        symrs::check_cancelled().map_err(GeometryError::from)?;
        rows.push(vec![Expr::integer(0); size]);
    }
    for (axes, value) in two_form.terms() {
        let (i, j) = (axes[0], axes[1]);
        rows[i][j] = value.clone();
        rows[j][i] = negate(value.clone());
    }
    if let Some(alpha) = border {
        for (axes, value) in alpha.terms() {
            rows[axes[0]][dimension] = value.clone();
            rows[dimension][axes[0]] = negate(value.clone());
        }
    }
    Ok(rows)
}

fn require_degree(form: &DifferentialForm, expected: isize) -> Result<()> {
    if form.degree() != expected {
        return Err(SymplecticError::FormDegree {
            expected,
            actual: form.degree(),
        });
    }
    Ok(())
}

fn even_dimension(chart: &Chart) -> Result<usize> {
    let dimension = chart.dimension();
    if !dimension.is_multiple_of(2) {
        return Err(SymplecticError::SymplecticDimension(dimension));
    }
    Ok(dimension)
}

fn require_count(expected: usize, actual: usize) -> Result<()> {
    if expected != actual {
        return Err(GeometryError::Shape { expected, actual }.into());
    }
    Ok(())
}

fn gradient(value: &Expr, chart: &Chart) -> Result<Vec<Expr>> {
    chart
        .coordinates()
        .iter()
        .map(|coordinate| {
            let derivative = partial(value, coordinate)?;
            Ok(derivative.with_conditions(value.domain_conditions().iter().cloned()))
        })
        .collect()
}

fn difference(left: Expr, right: Expr) -> Result<Expr> {
    Ok(normalize(Expr::add([left, negate(right)]))?)
}

fn restrict_nonzero(value: Expr) -> Expr {
    if value.as_rational().is_some() {
        value
    } else {
        value.with_domain_condition(DomainCondition::NonZero(value.without_conditions()))
    }
}

fn check_domain<'a>(domain: impl IntoIterator<Item = &'a DomainCondition>) -> Result<()> {
    for condition in domain {
        if let DomainCondition::NonZero(value) = condition
            && is_zero(&normalize(value.clone())?)
        {
            return Err(SymplecticError::EmptyDomain);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use symrs::{DomainCondition, Expr, Symbol};

    use super::*;

    #[test]
    fn canonical_hamiltonian_vector_field_satisfies_interior_equation_and_bracket_sign() {
        let coordinates = chart(["q", "p"]);
        let omega = SymplecticForm::canonical(coordinates.clone()).unwrap();
        let [q, p] = symbols(["q", "p"]);
        let h = scaled(Expr::add([power(q.clone(), 2), power(p.clone(), 2)]), 1, 2);
        let vector = omega.hamiltonian_vector_field(&h).unwrap();
        assert_eq!(vector, [p.clone(), negate(q.clone())]);
        let dh = DifferentialForm::new(coordinates.clone(), 0, [(vec![], h.clone())])
            .unwrap()
            .exterior_derivative()
            .unwrap();
        assert_eq!(omega.form().interior_product(&vector).unwrap(), dh);
        let poisson = PoissonBivector::canonical(coordinates).unwrap();
        assert_eq!(poisson.bracket(&q, &h).unwrap(), p);
        assert_eq!(poisson.bracket(&q, &q).unwrap(), Expr::integer(0));
    }

    #[test]
    fn variable_symplectic_inverse_satisfies_hamiltonian_equation_on_regular_locus() {
        let coordinates = chart(["x", "y", "z", "w"]);
        let [x, _, z, w] = symbols(["x", "y", "z", "w"]);
        let omega = SymplecticForm::new(form(
            coordinates.clone(),
            2,
            [
                (vec![0, 1], Expr::integer(1)),
                (vec![0, 2], x.clone()),
                (vec![1, 3], Expr::integer(1)),
                (vec![2, 3], Expr::integer(1)),
            ],
        ))
        .unwrap();
        let h = Expr::mul([z, w]);
        let vector = omega.hamiltonian_vector_field(&h).unwrap();
        let contraction = omega.form().interior_product(&vector).unwrap();
        let dh = form(coordinates, 0, [(vec![], h)])
            .exterior_derivative()
            .unwrap();
        for i in 0..4 {
            assert_same_value(
                &contraction.coefficient(&[i]).unwrap(),
                &dh.coefficient(&[i]).unwrap(),
            );
        }
        let coefficient = omega.poisson_bivector().component(0, 1).unwrap();
        assert_same_value(
            &coefficient,
            &power(Expr::add([Expr::integer(1), negate(x)]), -1),
        );
        assert!(
            coefficient
                .domain_conditions()
                .iter()
                .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
        );
    }

    #[test]
    fn six_dimensional_pfaffian_inverse_agrees_with_canonical_brackets() {
        let coordinates = chart(["q1", "q2", "q3", "p1", "p2", "p3"]);
        let canonical = SymplecticForm::canonical(coordinates).unwrap();
        let general = SymplecticForm::new(canonical.form().clone()).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(
                    general.poisson_bivector().component(i, j).unwrap(),
                    canonical.poisson_bivector().component(i, j).unwrap()
                );
            }
        }
    }

    #[test]
    fn symplectic_constructor_rejects_wrong_degree_odd_dimension_nonclosure_and_degeneracy() {
        let coordinates = chart(["x", "y", "z", "w"]);
        let [z] = symbols(["z"]);
        assert!(matches!(
            SymplecticForm::new(form(coordinates.clone(), 2, [(vec![0, 1], z)])),
            Err(SymplecticError::NotClosed)
        ));
        assert!(matches!(
            SymplecticForm::new(form(
                coordinates.clone(),
                2,
                [(vec![0, 1], Expr::integer(1))]
            )),
            Err(SymplecticError::DegenerateSymplecticForm)
        ));
        assert!(matches!(
            SymplecticForm::new(DifferentialForm::zero(coordinates, 1)),
            Err(SymplecticError::FormDegree { .. })
        ));
        assert!(matches!(
            SymplecticForm::canonical(chart(["x", "y", "z"])),
            Err(SymplecticError::SymplecticDimension(3))
        ));
    }

    #[test]
    fn so3_has_cyclic_brackets_and_quadratic_casimir() {
        let pi = PoissonBivector::so3(chart(["x", "y", "z"])).unwrap();
        let [x, y, z] = symbols(["x", "y", "z"]);
        let casimir = Expr::add([
            power(x.clone(), 2),
            power(y.clone(), 2),
            power(z.clone(), 2),
        ]);
        for (a, b, c) in [(&x, &y, &z), (&y, &z, &x), (&z, &x, &y)] {
            assert_eq!(pi.bracket(a, b).unwrap(), *c);
            assert_eq!(pi.bracket(&casimir, a).unwrap(), Expr::integer(0));
        }
    }

    #[test]
    fn general_jacobi_normalizes_nontrivial_cancellation_and_rejects_a_non_poisson_tensor() {
        let coordinates = chart(["x", "y", "z"]);
        let [x, y, z] = symbols(["x", "y", "z"]);
        let factor = Expr::add([x.clone(), y.clone()]);
        let pi = PoissonBivector::new(
            coordinates.clone(),
            [
                ([0, 1], Expr::mul([z.clone(), factor.clone()])),
                ([1, 2], Expr::mul([x.clone(), factor.clone()])),
                ([2, 0], Expr::mul([y.clone(), factor.clone()])),
            ],
        )
        .unwrap();
        assert_same_value(&pi.bracket(&x, &y).unwrap(), &Expr::mul([z, factor]));
        assert!(matches!(
            PoissonBivector::new(coordinates.clone(), [([0, 1], x), ([0, 2], y)]),
            Err(SymplecticError::Jacobi(0, 1, 2))
        ));
        assert!(matches!(
            PoissonBivector::new(coordinates, [([0, 4], Expr::integer(1))]),
            Err(SymplecticError::Form(FormError::Geometry(
                GeometryError::Index { .. }
            )))
        ));
    }

    #[test]
    fn nonlinear_darboux_pullback_preserves_the_chart_restriction() {
        let target = chart(["x", "y"]);
        let source = chart(["q", "p"]);
        let [x, q, p] = symbols(["x", "q", "p"]);
        let omega = SymplecticForm::new(form(target.clone(), 2, [(vec![0, 1], x)])).unwrap();
        let map = ChartMap::new(
            source.clone(),
            target.clone(),
            vec![q.clone(), Expr::mul([p.clone(), power(q.clone(), -1)])],
        )
        .unwrap();
        let pulled = map
            .certify_darboux(&omega)
            .unwrap()
            .coefficient(&[0, 1])
            .unwrap();
        assert!(
            pulled
                .domain_conditions()
                .contains(&DomainCondition::NonZero(q.clone()))
        );
        assert_eq!(
            pulled.as_rational().unwrap(),
            Expr::integer(1).as_rational().unwrap()
        );
        let wrong = ChartMap::new(source, target, vec![p, q]).unwrap();
        assert!(matches!(
            wrong.certify_darboux(&omega),
            Err(SymplecticError::PullbackMismatch)
        ));
    }

    #[test]
    fn pullback_is_simultaneous_and_checks_roles_and_even_canceled_domain_restrictions() {
        let coordinates = chart(["x", "y"]);
        let [x, y, u] = symbols(["x", "y", "u"]);
        let swap = ChartMap::new(
            coordinates.clone(),
            coordinates.clone(),
            vec![y.clone(), x.clone()],
        )
        .unwrap();
        assert_eq!(swap.pullback_scalar(&x).unwrap(), y);
        let source = chart(["u"]);
        assert!(matches!(
            ChartMap::new(
                source.clone(),
                coordinates.clone(),
                vec![x.clone(), u.clone()]
            ),
            Err(SymplecticError::CoordinateCapture(_))
        ));
        let inclusion = ChartMap::new(
            source,
            coordinates.clone(),
            vec![Expr::integer(0), u.clone()],
        )
        .unwrap();
        assert!(matches!(
            inclusion.pullback_scalar(&u),
            Err(SymplecticError::CoordinateCapture(_))
        ));
        let zero = form(
            coordinates,
            2,
            [(
                vec![0, 1],
                Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x)),
            )],
        );
        assert!(zero.is_zero());
        assert!(matches!(
            inclusion.pullback(&zero),
            Err(SymplecticError::EmptyDomain)
        ));
    }

    #[test]
    fn contact_reeb_is_exact_for_a_nonconstant_multiple_and_in_dimension_one() {
        let [x, y] = symbols(["x", "y"]);
        let contact = ContactForm::new(form(
            chart(["x", "y", "z"]),
            1,
            [
                (vec![2], x.clone()),
                (vec![0], negate(Expr::mul([x.clone(), y]))),
            ],
        ))
        .unwrap();
        let reeb = contact.reeb_vector_field();
        assert_same_value(&reeb[0], &Expr::integer(0));
        assert_same_value(&reeb[1], &negate(power(x.clone(), -2)));
        assert_same_value(&reeb[2], &power(x, -1));
        assert!(
            reeb.iter()
                .all(|entry| !entry.domain_conditions().is_empty())
        );
        let contraction = contact
            .form()
            .interior_product(reeb)
            .unwrap()
            .coefficient(&[])
            .unwrap();
        assert_same_value(&contraction, &Expr::integer(1));
        assert!(
            contact
                .form()
                .exterior_derivative()
                .unwrap()
                .interior_product(reeb)
                .unwrap()
                .is_zero()
        );
        let contact =
            ContactForm::new(form(chart(["t"]), 1, [(vec![0], Expr::integer(2))])).unwrap();
        assert_eq!(
            contact.reeb_vector_field(),
            &[Expr::rational(1, 2).unwrap()]
        );
    }

    #[test]
    fn coordinate_radical_preserves_both_contact_factors() {
        let [a, b, x] = symbols(["a", "b", "x"]);
        let contact = ContactForm::new(form(
            chart(["x", "t", "y"]),
            1,
            [(vec![1], a.clone()), (vec![2], &b * &x)],
        ))
        .unwrap();
        let reeb = contact.reeb_vector_field();
        assert_same_value(&reeb[1], &power(a.clone(), -1));
        assert!(reeb[1].contains_symbol(b.as_symbol().unwrap()));
        assert!(
            contact
                .form()
                .exterior_derivative()
                .unwrap()
                .interior_product(reeb)
                .unwrap()
                .is_zero()
        );
        assert!(matches!(
            ContactForm::new(form(chart(["x", "t", "y"]), 1, [(vec![2], x)])),
            Err(SymplecticError::DegenerateContactForm)
        ));
        assert!(matches!(
            ContactForm::new(form(chart(["x", "t", "y"]), 1, [(vec![0], a)])),
            Err(SymplecticError::DegenerateContactForm)
        ));
    }

    #[test]
    fn contact_rejects_noncontact_volume_and_even_dimension() {
        assert!(matches!(
            ContactForm::new(form(
                chart(["x", "y", "z"]),
                1,
                [(vec![2], Expr::integer(1))]
            )),
            Err(SymplecticError::DegenerateContactForm)
        ));
        assert!(matches!(
            ContactForm::new(form(chart(["x", "y"]), 1, [(vec![0], Expr::integer(1))])),
            Err(SymplecticError::ContactDimension(2))
        ));
    }

    #[test]
    fn local_reduction_certifies_noncentral_level_of_affine_lie_poisson_target() {
        let ambient = chart(["q1", "q2", "p1", "p2"]);
        let [q1, p1, u, v] = symbols(["q1", "p1", "u", "v"]);
        let target =
            PoissonBivector::new(chart(["j1", "j2"]), [([0, 1], Expr::symbol("j2"))]).unwrap();
        let j = MomentMap::new(
            SymplecticForm::canonical(ambient.clone()).unwrap(),
            &target,
            vec![Expr::mul([q1, p1.clone()]), p1],
        )
        .unwrap();
        let level = chart(["u", "v"]);
        let inclusion = ChartMap::new(
            level.clone(),
            ambient,
            vec![Expr::integer(0), u.clone(), Expr::integer(1), v.clone()],
        )
        .unwrap();
        let reduced_chart = chart(["a", "b"]);
        let projection = ChartMap::new(level, reduced_chart.clone(), vec![u, v]).unwrap();
        let reduced_form = SymplecticForm::canonical(reduced_chart).unwrap();
        let result = j
            .reduce_local(
                &[Expr::integer(0), Expr::integer(1)],
                &inclusion,
                LocalQuotient::Chart {
                    projection: &projection,
                    reduced_form: &reduced_form,
                },
            )
            .unwrap();
        assert_eq!(
            result.level_form().coefficient(&[0, 1]).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(result.regular_minor(), &Expr::integer(1));
        assert_eq!(result.projection_minor(), Some(&Expr::integer(1)));
        assert!(matches!(
            j.reduce_local(
                &[Expr::integer(0), Expr::integer(1)],
                &inclusion,
                LocalQuotient::Point
            ),
            Err(SymplecticError::NoDescent)
        ));
    }

    #[test]
    fn regular_level_and_descent_checks_reject_bad_inputs_and_keep_symbolic_pivots() {
        let ambient = chart(["q1", "q2", "p1", "p2"]);
        let level = chart(["t", "u", "v"]);
        let [t, u, v, k, p1] = symbols(["t", "u", "v", "k", "p1"]);
        let target = PoissonBivector::new(chart(["j"]), []).unwrap();
        let moment = MomentMap::new(
            SymplecticForm::canonical(ambient.clone()).unwrap(),
            &target,
            vec![power(p1, 2)],
        )
        .unwrap();
        let include = |first, momentum| {
            ChartMap::new(
                level.clone(),
                ambient.clone(),
                vec![first, u.clone(), momentum, v.clone()],
            )
            .unwrap()
        };
        let inclusion = include(t.clone(), k.clone());
        let quotient_chart = chart(["a", "b"]);
        let reduced_form = SymplecticForm::canonical(quotient_chart.clone()).unwrap();
        let quotient_map = |coordinates| {
            ChartMap::new(level.clone(), quotient_chart.clone(), coordinates).unwrap()
        };
        let good = quotient_map(vec![u.clone(), v.clone()]);
        let candidate = |projection| LocalQuotient::Chart {
            projection,
            reduced_form: &reduced_form,
        };
        let square = power(k.clone(), 2);
        let result = moment
            .reduce_local(std::slice::from_ref(&square), &inclusion, candidate(&good))
            .unwrap();
        let minor = scaled(k.clone(), 2, 1);
        assert_same_value(result.regular_minor(), &minor);
        assert!(
            result
                .domain_conditions()
                .any(|guard| guard == &DomainCondition::NonZero(k.clone()))
        );
        assert_eq!(result.immersion_minor(), &Expr::integer(1));
        assert_same_value(
            &result.level_form().coefficient(&[1, 2]).unwrap(),
            &Expr::integer(1),
        );
        assert!(matches!(
            moment.reduce_local(&[Expr::integer(0)], &inclusion, candidate(&good)),
            Err(SymplecticError::LevelMismatch(0))
        ));
        assert!(matches!(
            moment.reduce_local(std::slice::from_ref(&t), &inclusion, candidate(&good)),
            Err(SymplecticError::CoordinateDependentLevel(_))
        ));
        assert!(matches!(
            moment.reduce_local(
                &[Expr::integer(0)],
                &include(t, Expr::integer(0)),
                candidate(&good)
            ),
            Err(SymplecticError::NonregularLevel)
        ));
        assert!(matches!(
            moment.reduce_local(
                std::slice::from_ref(&square),
                &include(Expr::integer(0), k),
                candidate(&good)
            ),
            Err(SymplecticError::NotImmersion)
        ));
        let bad_projection = quotient_map(vec![u.clone(), u.clone()]);
        assert!(matches!(
            moment.reduce_local(
                std::slice::from_ref(&square),
                &inclusion,
                candidate(&bad_projection)
            ),
            Err(SymplecticError::NotSubmersion)
        ));
        let reversed = quotient_map(vec![v, u]);
        assert!(matches!(
            moment.reduce_local(&[square], &inclusion, candidate(&reversed)),
            Err(SymplecticError::NoDescent)
        ));
    }

    #[test]
    fn moment_map_rejects_wrong_equivariance_and_nonlinear_target_and_reduces_to_point() {
        let ambient = chart(["q", "p"]);
        let omega = SymplecticForm::canonical(ambient.clone()).unwrap();
        let [q, p, t] = symbols(["q", "p", "t"]);
        let abelian_two = PoissonBivector::new(chart(["a", "b"]), []).unwrap();
        assert!(matches!(
            MomentMap::new(omega.clone(), &abelian_two, vec![q, p.clone()]),
            Err(SymplecticError::NotEquivariant(0, 1))
        ));
        let nonlinear =
            PoissonBivector::new(chart(["a", "b"]), [([0, 1], power(Expr::symbol("b"), 2))])
                .unwrap();
        assert!(matches!(
            MomentMap::new(omega.clone(), &nonlinear, vec![p.clone(), p.clone()]),
            Err(SymplecticError::NotLiePoisson)
        ));
        let target = PoissonBivector::new(chart(["a"]), []).unwrap();
        let j = MomentMap::new(omega, &target, vec![p]).unwrap();
        let inclusion = ChartMap::new(chart(["t"]), ambient, vec![t, Expr::integer(7)]).unwrap();
        let result = j
            .reduce_local(&[Expr::integer(7)], &inclusion, LocalQuotient::Point)
            .unwrap();
        assert!(result.level_form().is_zero());
        assert_eq!(result.projection_minor(), None);
    }

    fn chart<const N: usize>(names: [&str; N]) -> Chart {
        Chart::new(names.into_iter().map(Symbol::new).collect()).unwrap()
    }

    fn symbols<const N: usize>(names: [&str; N]) -> [Expr; N] {
        names.map(Expr::symbol)
    }

    fn power(expr: Expr, exponent: i32) -> Expr {
        Expr::pow(expr, exponent).unwrap()
    }

    fn scaled(expr: Expr, numerator: i64, denominator: i64) -> Expr {
        Expr::mul([expr, Expr::rational(numerator, denominator).unwrap()])
    }

    fn form<const N: usize>(
        chart: Chart,
        degree: isize,
        terms: [(Vec<usize>, Expr); N],
    ) -> DifferentialForm {
        DifferentialForm::new(chart, degree, terms).unwrap()
    }

    fn assert_same_value(left: &Expr, right: &Expr) {
        assert!(
            is_zero(&difference(left.clone(), right.clone()).unwrap()),
            "{left:?} != {right:?}"
        );
    }
}
