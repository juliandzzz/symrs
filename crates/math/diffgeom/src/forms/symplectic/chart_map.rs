use std::collections::{BTreeSet, HashMap};

use symrs::{DomainCondition, Expr, Symbol, free_symbols, substitute};

use crate::metric::{Chart, determinant};
use crate::scalar::{check_expression, is_zero, negate, normalize, real_coordinate};

use super::{
    DifferentialForm, PoissonBivector, Result, SymplecticError, SymplecticForm, Terms,
    check_domain, difference, gradient, require_count, restrict_nonzero,
};

/// A local coordinate map, specified by one source expression per target coordinate.
/// Parameters may be symbolic but must not be used as coordinates in the other chart.
#[derive(Clone, Debug)]
pub struct ChartMap {
    source: Chart,
    target: Chart,
    replacements: HashMap<Expr, Expr>,
    jacobian: Vec<Vec<Expr>>,
    domain: BTreeSet<DomainCondition>,
}

impl ChartMap {
    /// Constructs a map and differentiates its coordinate expressions exactly.
    ///
    /// # Errors
    /// Rejects the wrong number of expressions, destination-only coordinates in
    /// expressions, a proven domain violation, or symbolic arithmetic failure.
    pub fn new(source: Chart, target: Chart, coordinates: Vec<Expr>) -> Result<Self> {
        require_count(target.dimension(), coordinates.len())?;
        let coordinates = coordinates
            .iter()
            .map(real_coordinate)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut jacobian = Vec::with_capacity(coordinates.len());
        let mut domain = BTreeSet::new();
        for value in &coordinates {
            check_coordinate_roles(value, &target, &source)?;
            let row = gradient(value, &source)?;
            domain.extend(
                row.iter()
                    .flat_map(|entry| entry.domain_conditions().iter().cloned()),
            );
            jacobian.push(row);
        }
        check_domain(&domain)?;
        let replacements = target
            .coordinates()
            .iter()
            .cloned()
            .map(Expr::from)
            .zip(coordinates)
            .collect();
        Ok(Self {
            source,
            target,
            replacements,
            jacobian,
            domain,
        })
    }

    /// The domain chart.
    pub fn source(&self) -> &Chart {
        &self.source
    }

    /// The codomain chart.
    pub fn target(&self) -> &Chart {
        &self.target
    }

    /// Pulls a target scalar back by simultaneous coordinate substitution.
    ///
    /// # Errors
    /// Rejects an ambiguous coordinate role, a proven domain violation, or exact
    /// symbolic arithmetic failure.
    pub fn pullback_scalar(&self, value: &Expr) -> Result<Expr> {
        let result = self
            .substitute_scalar(value)?
            .with_conditions(self.domain.iter().cloned());
        check_domain(result.domain_conditions())?;
        Ok(result)
    }

    /// Pulls a differential form back using the Jacobian minors of the map.
    ///
    /// # Errors
    /// Rejects a wrong target chart, an ambiguous coordinate role, a proven domain
    /// violation, or exact symbolic arithmetic failure.
    pub fn pullback(&self, form: &DifferentialForm) -> Result<DifferentialForm> {
        form.require_chart(self.target())?;
        let pulled_domain = self.substitute_scalar(&form.guard(Expr::integer(0)))?;
        let mut terms = Terms::default();
        terms.include(pulled_domain.domain_conditions());
        terms.domain.extend(self.domain.iter().cloned());
        if let Ok(degree) = usize::try_from(form.degree()) {
            for (target_axes, value) in form.terms() {
                let coefficient = self.substitute_scalar(value)?;
                let rows = target_axes
                    .iter()
                    .map(|&axis| self.jacobian[axis].as_slice());
                for source_axes in axis_subsets(self.source.dimension(), degree) {
                    let det = minor(rows.clone(), &source_axes)?;
                    terms.push(source_axes, Expr::mul([coefficient.clone(), det]));
                }
            }
        }
        let pulled = terms.finish(self.source.clone(), form.degree())?;
        check_domain(&pulled.domain)?;
        Ok(pulled)
    }

    /// Certifies F*target = source, returning the pullback on the common domain.
    ///
    /// # Errors
    /// If either chart or degree mismatches, the pullback is undefined, or
    /// equality cannot be certified by exact normalization.
    pub fn certify_pullback(
        &self,
        target: &DifferentialForm,
        source: &DifferentialForm,
    ) -> Result<DifferentialForm> {
        source.require_chart(self.source())?;
        if source.degree() != target.degree() {
            return Err(SymplecticError::FormDegree {
                expected: target.degree(),
                actual: source.degree(),
            });
        }
        let pulled = self.pullback(target)?;
        certify_equal_forms(pulled, source, SymplecticError::PullbackMismatch)
    }

    /// Certifies that the map gives local Darboux coordinates with the canonical
    /// `(q₁,…,qₙ,p₁,…,pₙ)` source ordering. Nondegeneracy of the certified
    /// pullback in equal dimensions implies local invertibility.
    ///
    /// # Errors
    /// Returns an error for mismatched dimensions, the wrong target chart, or a
    /// pullback not certified equal to the canonical form.
    pub fn certify_darboux(&self, target: &SymplecticForm) -> Result<DifferentialForm> {
        require_count(self.target.dimension(), self.source.dimension())?;
        let canonical = SymplecticForm::canonical(self.source.clone())?;
        self.certify_pullback(target.form(), canonical.form())
    }

    pub(super) fn certify_poisson_map(
        &self,
        source: &PoissonBivector,
        target: &PoissonBivector,
    ) -> Result<BTreeSet<DomainCondition>> {
        let mut domain = self.domain.clone();
        domain.extend(source.domain_conditions().cloned());
        let target_domain = Expr::integer(0).with_conditions(target.domain_conditions().cloned());
        let target_domain = self.substitute_scalar(&target_domain)?;
        domain.extend(target_domain.domain_conditions().iter().cloned());
        for (i, di) in self.jacobian.iter().enumerate() {
            for (j, dj) in self.jacobian.iter().enumerate().skip(i + 1) {
                let bracket = source.bracket_gradients(di, dj)?;
                let target_component = self.substitute_scalar(&target.component(i, j)?)?;
                let residual = difference(bracket, target_component)?;
                if !is_zero(&residual) {
                    return Err(SymplecticError::NotEquivariant(i, j));
                }
                domain.extend(residual.domain_conditions().iter().cloned());
            }
        }
        check_domain(&domain)?;
        Ok(domain)
    }

    pub(super) fn certify_regular_fiber(
        &self,
        value: &[Expr],
        inclusion: &ChartMap,
        ambient: &DifferentialForm,
        domain: &BTreeSet<DomainCondition>,
    ) -> Result<(DifferentialForm, Expr, Expr)> {
        ambient.require_chart(&inclusion.target)?;
        let moment_dimension = self.target.dimension();
        require_count(moment_dimension, value.len())?;
        let level_dimension = inclusion.source.dimension();
        let ambient_dimension = self.source.dimension();
        if level_dimension + moment_dimension != ambient_dimension {
            return Err(SymplecticError::LevelDimension {
                expected: ambient_dimension.saturating_sub(moment_dimension),
                actual: level_dimension,
            });
        }
        let mut form = inclusion.pullback(ambient)?;
        let map_domain = Expr::integer(0).with_conditions(domain.iter().cloned());
        let pulled_domain = inclusion.substitute_scalar(&map_domain)?;
        form.domain
            .extend(pulled_domain.domain_conditions().iter().cloned());
        self.certify_fiber_value(value, inclusion, &mut form)?;
        let regular_minor = full_row_rank_minor(
            &inclusion.substitute_jacobian(&self.jacobian)?,
            SymplecticError::NonregularLevel,
        )?;
        let immersion_minor = full_row_rank_minor(
            &inclusion.transposed_jacobian(),
            SymplecticError::NotImmersion,
        )?;
        form.domain
            .extend(regular_minor.domain_conditions().iter().cloned());
        form.domain
            .extend(immersion_minor.domain_conditions().iter().cloned());
        check_domain(&form.domain)?;
        Ok((form, regular_minor, immersion_minor))
    }

    pub(super) fn certify_quotient(
        &self,
        level_form: DifferentialForm,
        reduced: &SymplecticForm,
    ) -> Result<(DifferentialForm, Expr)> {
        level_form.require_chart(&self.source)?;
        reduced.form().require_chart(&self.target)?;
        let projection_minor = full_row_rank_minor(&self.jacobian, SymplecticError::NotSubmersion)?;
        let descended = self.pullback(reduced.form())?;
        let mut level_form =
            certify_equal_forms(level_form, &descended, SymplecticError::NoDescent)?;
        level_form
            .domain
            .extend(projection_minor.domain_conditions().iter().cloned());
        check_domain(&level_form.domain)?;
        Ok((level_form, projection_minor))
    }

    fn certify_fiber_value(
        &self,
        value: &[Expr],
        inclusion: &ChartMap,
        form: &mut DifferentialForm,
    ) -> Result<()> {
        for (i, (coordinate, entry)) in self
            .target
            .coordinates()
            .iter()
            .cloned()
            .zip(value)
            .enumerate()
        {
            check_expression(entry)?;
            if let Some(coordinate) = free_symbols(entry).into_iter().find(|symbol| {
                self.source.coordinates().contains(symbol)
                    || inclusion.source.coordinates().contains(symbol)
            }) {
                return Err(SymplecticError::CoordinateDependentLevel(coordinate));
            }
            let pulled =
                inclusion.substitute_scalar(&self.replacements[&Expr::from(coordinate)])?;
            let residual = difference(pulled, entry.clone())?;
            if !is_zero(&residual) {
                return Err(SymplecticError::LevelMismatch(i));
            }
            form.domain
                .extend(residual.domain_conditions().iter().cloned());
        }
        Ok(())
    }

    fn substitute_jacobian(&self, jacobian: &[Vec<Expr>]) -> Result<Vec<Vec<Expr>>> {
        jacobian
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| self.substitute_scalar(entry))
                    .collect()
            })
            .collect()
    }

    fn transposed_jacobian(&self) -> Vec<Vec<Expr>> {
        (0..self.source.dimension())
            .map(|axis| self.jacobian.iter().map(|row| row[axis].clone()).collect())
            .collect()
    }

    fn substitute_scalar(&self, value: &Expr) -> Result<Expr> {
        check_expression(value)?;
        check_coordinate_roles(value, &self.source, &self.target)?;
        Ok(normalize(substitute(value, &self.replacements)?)?)
    }
}

fn certify_equal_forms(
    mut pulled: DifferentialForm,
    expected: &DifferentialForm,
    mismatch: SymplecticError,
) -> Result<DifferentialForm> {
    let mut residual = pulled.accumulator();
    residual.include_form_domain(expected);
    for (axes, value) in pulled.terms() {
        residual.push(axes.to_vec(), value.clone());
    }
    for (axes, value) in expected.terms() {
        residual.push(axes.to_vec(), negate(value.clone()));
    }
    let residual = residual.finish(pulled.chart().clone(), pulled.degree())?;
    if !residual.is_zero() {
        return Err(mismatch);
    }
    pulled.domain = residual.domain;
    check_domain(&pulled.domain)?;
    Ok(pulled)
}

fn axis_subsets(dimension: usize, order: usize) -> impl Iterator<Item = Vec<usize>> {
    (0..1_usize << dimension)
        .filter(move |mask| mask.count_ones() as usize == order)
        .map(move |mask| {
            (0..dimension)
                .filter(|axis| mask & (1 << axis) != 0)
                .collect()
        })
}

fn minor<'a>(rows: impl IntoIterator<Item = &'a [Expr]>, columns: &[usize]) -> Result<Expr> {
    let square = rows
        .into_iter()
        .map(|row| columns.iter().map(|&j| row[j].clone()).collect())
        .collect::<Vec<_>>();
    Ok(determinant(&square)?)
}

fn full_row_rank_minor(jacobian: &[Vec<Expr>], failure: SymplecticError) -> Result<Expr> {
    for columns in axis_subsets(jacobian[0].len(), jacobian.len()) {
        let determinant = minor(jacobian.iter().map(Vec::as_slice), &columns)?;
        if !is_zero(&determinant) {
            return Ok(restrict_nonzero(determinant));
        }
    }
    Err(failure)
}

fn check_coordinate_roles(expr: &Expr, other: &Chart, intended: &Chart) -> Result<()> {
    if let Some(symbol) = free_symbols(expr).into_iter().find(|symbol: &Symbol| {
        other.coordinates().contains(symbol) && !intended.coordinates().contains(symbol)
    }) {
        return Err(SymplecticError::CoordinateCapture(symbol));
    }
    Ok(())
}
