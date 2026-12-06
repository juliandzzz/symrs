use symrs::{DomainCondition, Expr, free_symbols};

use crate::metric::Chart;
use crate::scalar::{is_zero, negate, normalize};

use super::{
    DifferentialForm, Result, SymplecticError, Terms, check_domain, difference, even_dimension,
    gradient, require_count,
};

/// An alternating contravariant two-tensor with certified Jacobi identity.
/// The bracket convention is {f,g} = dfᵀ Π dg.
#[derive(Clone, Debug)]
pub struct PoissonBivector {
    // The same sparse alternating coefficient layout as exterior forms;
    // the containing type, not the layout, determines variance.
    components: DifferentialForm,
}

impl PoissonBivector {
    /// Constructs a bivector from signed wedge components; repeated components are added.
    ///
    /// # Errors
    /// Rejects invalid indices, an unproved coordinate Jacobi component, or symbolic errors.
    pub fn new(chart: Chart, terms: impl IntoIterator<Item = ([usize; 2], Expr)>) -> Result<Self> {
        let mut components = DifferentialForm::new(
            chart,
            2,
            terms
                .into_iter()
                .map(|(axes, value)| (axes.to_vec(), value)),
        )?;
        check_jacobi(&mut components)?;
        check_domain(&components.domain)?;
        Ok(Self { components })
    }

    /// The canonical bivector for coordinates ordered `(q₁,…,qₙ,p₁,…,pₙ)`.
    ///
    /// # Errors
    /// Returns an error for an odd-dimensional chart.
    pub fn canonical(chart: Chart) -> Result<Self> {
        Ok(Self::from_verified_components(canonical_components(chart)?))
    }

    /// The so(3) Lie–Poisson bivector: {x,y}=z, {y,z}=x, {z,x}=y.
    ///
    /// # Errors
    /// Returns an error if the chart does not have three coordinates.
    pub fn so3(chart: Chart) -> Result<Self> {
        require_count(3, chart.dimension())?;
        let coordinates = chart.coordinates();
        let mut terms = Terms::default();
        terms.push(vec![0, 1], Expr::from(coordinates[2].clone()));
        terms.push(vec![1, 2], Expr::from(coordinates[0].clone()));
        terms.push(vec![0, 2], negate(Expr::from(coordinates[1].clone())));
        Ok(Self::from_verified_components(terms.finish(chart, 2)?))
    }

    /// The chart whose coordinate vectors define the components.
    pub fn chart(&self) -> &Chart {
        self.components.chart()
    }

    /// The common domain on which Jacobi was certified.
    pub fn domain_conditions(&self) -> impl ExactSizeIterator<Item = &DomainCondition> {
        self.components.domain.iter()
    }

    /// Returns Πⁱʲ, with antisymmetry and domain restrictions included.
    ///
    /// # Errors
    /// Returns an error for an out-of-chart index.
    pub fn component(&self, i: usize, j: usize) -> Result<Expr> {
        Ok(self.components.coefficient(&[i, j])?)
    }

    /// Computes the exact local Poisson bracket {f,g}.
    ///
    /// # Errors
    /// Returns an error for a proven domain violation or exact symbolic failure.
    pub fn bracket(&self, f: &Expr, g: &Expr) -> Result<Expr> {
        let value =
            self.bracket_gradients(&gradient(f, self.chart())?, &gradient(g, self.chart())?)?;
        check_domain(value.domain_conditions())?;
        Ok(value)
    }

    pub(super) fn from_verified_components(components: DifferentialForm) -> Self {
        Self { components }
    }

    pub(super) fn bracket_gradients(&self, df: &[Expr], dg: &[Expr]) -> Result<Expr> {
        let value = self
            .components
            .evaluate_two(df, dg)
            .with_conditions(gradient_domain(df).chain(gradient_domain(dg)));
        Ok(normalize(value)?)
    }

    pub(super) fn sharp(&self, gradient: &[Expr]) -> Result<Vec<Expr>> {
        let mut sums = vec![Vec::new(); self.chart().dimension()];
        for (axes, value) in self.components.terms() {
            let (i, j) = (axes[0], axes[1]);
            sums[i].push(Expr::mul([value.clone(), gradient[j].clone()]));
            sums[j].push(negate(Expr::mul([value.clone(), gradient[i].clone()])));
        }
        sums.into_iter()
            .map(|terms| {
                let value = self
                    .components
                    .guard(Expr::add(terms))
                    .with_conditions(gradient_domain(gradient));
                Ok(normalize(value)?)
            })
            .collect()
    }

    pub(super) fn require_linear(&self) -> Result<()> {
        let chart = self.chart();
        let is_coordinate_dependent = |value: &Expr| {
            free_symbols(value)
                .iter()
                .any(|symbol| chart.coordinates().contains(symbol))
        };
        if is_coordinate_dependent(&self.components.guard(Expr::integer(0))) {
            return Err(SymplecticError::NotLiePoisson);
        }
        for (_, value) in self.components.terms() {
            let derivatives = gradient(value, chart)?;
            if derivatives.iter().any(is_coordinate_dependent) {
                return Err(SymplecticError::NotLiePoisson);
            }
            let euler =
                Expr::add(chart.coordinates().iter().cloned().zip(derivatives).map(
                    |(coordinate, derivative)| Expr::mul([Expr::from(coordinate), derivative]),
                ));
            if !is_zero(&difference(value.clone(), euler)?) {
                return Err(SymplecticError::NotLiePoisson);
            }
        }
        Ok(())
    }
}

pub(super) fn canonical_components(chart: Chart) -> Result<DifferentialForm> {
    let order = even_dimension(&chart)? / 2;
    let mut result = Terms::default();
    for i in 0..order {
        result.push(vec![i, i + order], Expr::integer(1));
    }
    Ok(result.finish(chart, 2)?)
}

fn check_jacobi(components: &mut DifferentialForm) -> Result<()> {
    let chart = components.chart();
    let dimension = chart.dimension();
    if dimension < 3 {
        return Ok(());
    }
    let mut matrix = vec![vec![Expr::integer(0); dimension]; dimension];
    let mut derivatives = vec![vec![vec![Expr::integer(0); dimension]; dimension]; dimension];
    let mut domain = components.domain.clone();
    for (axes, value) in components.terms() {
        let (i, j) = (axes[0], axes[1]);
        let grad = gradient(value, chart)?;
        domain.extend(gradient_domain(&grad));
        derivatives[j][i] = grad.iter().cloned().map(negate).collect();
        derivatives[i][j] = grad;
        matrix[i][j] = value.clone();
        matrix[j][i] = negate(value.clone());
    }
    for i in 0..dimension {
        for j in i + 1..dimension {
            for k in j + 1..dimension {
                let terms = [(i, j, k), (j, k, i), (k, i, j)]
                    .into_iter()
                    .flat_map(|(a, b, c)| {
                        matrix[a]
                            .iter()
                            .zip(&derivatives[b][c])
                            .map(|(entry, derivative)| {
                                Expr::mul([entry.clone(), derivative.clone()])
                            })
                    });
                let jacobi = normalize(Expr::add(terms))?;
                if !is_zero(&jacobi) {
                    return Err(SymplecticError::Jacobi(i, j, k));
                }
                domain.extend(jacobi.domain_conditions().iter().cloned());
            }
        }
    }
    components.domain = domain;
    Ok(())
}

fn gradient_domain(gradient: &[Expr]) -> impl Iterator<Item = DomainCondition> + '_ {
    gradient
        .iter()
        .flat_map(|value| value.domain_conditions().iter().cloned())
}
