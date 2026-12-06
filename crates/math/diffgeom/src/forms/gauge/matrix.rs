use std::collections::BTreeSet;

use symrs::{DomainCondition, ExactConstant, Expr, ExprView, RewriteRule, rewrite_bottom_up};

use super::super::{Chart, DifferentialForm, FormError, Terms, signed, wedge_blades};
use super::GaugeError;
use crate::GeometryError;
use crate::scalar::{check_expression, is_zero, normalize};

/// A square matrix of homogeneous forms in a common chart.
///
/// The wedge product composes matrix indices in order. Matrix rank is
/// independent of chart dimension and is bounded at 16 for exact computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixForm {
    rows: Vec<Vec<DifferentialForm>>,
}

impl MatrixForm {
    /// Checks the matrix shape, common chart and common exterior degree.
    pub fn new(rows: Vec<Vec<DifferentialForm>>) -> Result<Self, GaugeError> {
        check_shape(&rows)?;
        let first = &rows[0][0];
        for entry in rows.iter().flatten().skip(1) {
            first.require_chart(entry.chart())?;
            check_degree(first.degree(), entry.degree())?;
        }
        let rows = rows
            .into_iter()
            .map(|row| row.into_iter().map(reduce_form).collect())
            .collect::<Result<_, _>>()?;
        Ok(Self { rows })
    }

    /// Constructs a degree-zero matrix from scalar functions.
    pub fn from_functions(chart: Chart, rows: Vec<Vec<Expr>>) -> Result<Self, GaugeError> {
        check_shape(&rows)?;
        let forms = rows
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|value| {
                        check_expression(&value)?;
                        scalar_form(&chart, value)
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { rows: forms })
    }

    pub fn chart(&self) -> &Chart {
        self.rows[0][0].chart()
    }

    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    pub fn degree(&self) -> isize {
        self.rows[0][0].degree()
    }

    pub fn entry(&self, row: usize, column: usize) -> Result<&DifferentialForm, GaugeError> {
        for index in [row, column] {
            if index >= self.rank() {
                return Err(GeometryError::Index {
                    index,
                    dimension: self.rank(),
                }
                .into());
            }
        }
        Ok(&self.rows[row][column])
    }

    /// Returns the union of restrictions of all entries, including canceled entries.
    pub fn domain_conditions(&self) -> impl Iterator<Item = &DomainCondition> {
        self.rows
            .iter()
            .flatten()
            .flat_map(|form| &form.domain)
            .collect::<BTreeSet<_>>()
            .into_iter()
    }

    /// Whether all entries vanish on the matrix form’s retained domain.
    pub fn is_zero(&self) -> bool {
        self.rows.iter().flatten().all(DifferentialForm::is_zero)
    }

    pub fn add(&self, other: &Self) -> Result<Self, GaugeError> {
        self.combine(other, false)
    }

    pub fn subtract(&self, other: &Self) -> Result<Self, GaugeError> {
        self.combine(other, true)
    }

    /// Computes `(X ∧ Y)ᵢⱼ = Σₖ Xᵢₖ ∧ Yₖⱼ`.
    pub fn wedge(&self, other: &Self) -> Result<Self, GaugeError> {
        self.require_compatible(other)?;
        let degree = self
            .degree()
            .checked_add(other.degree())
            .ok_or(FormError::DegreeOverflow)?;
        self.build(|i, j| {
            let mut terms = Terms::default();
            for k in 0..self.rank() {
                let left = &self.rows[i][k];
                let right = &other.rows[k][j];
                terms.include_form_domain(left);
                terms.include_form_domain(right);
                for (a, x) in left.terms() {
                    for (b, y) in right.terms() {
                        if let Some((axes, odd)) = wedge_blades(a, b) {
                            terms.push(axes, signed(Expr::mul([x.clone(), y.clone()]), odd));
                        }
                    }
                }
            }
            finish_form(terms, self.chart(), degree)
        })
    }

    pub fn exterior_derivative(&self) -> Result<Self, GaugeError> {
        self.build(|i, j| reduce_form(self.rows[i][j].exterior_derivative()?))
    }

    /// Takes the matrix trace as a scalar form on the domain of the entire matrix.
    pub fn trace(&self) -> Result<DifferentialForm, GaugeError> {
        let mut terms = Terms::default();
        terms.domain.extend(self.domain_conditions().cloned());
        let one = Expr::integer(1);
        for (i, row) in self.rows.iter().enumerate() {
            terms.push_scaled_form(&row[i], &one);
        }
        finish_form(terms, self.chart(), self.degree())
    }

    pub(super) fn transposed(&self, conjugate: impl Fn(&Expr) -> Expr) -> Result<Self, GaugeError> {
        self.build(|i, j| {
            let form = &self.rows[j][i];
            let mut terms = form.accumulator();
            for (basis, coefficient) in form.terms() {
                terms.push(basis.to_vec(), conjugate(coefficient));
            }
            finish_form(terms, self.chart(), self.degree())
        })
    }

    pub(super) fn diagonal_scalar(&self, value: &Expr) -> Result<Self, GaugeError> {
        self.build(|i, j| {
            if i == j {
                scalar_form(self.chart(), value.clone())
            } else {
                Ok(DifferentialForm::zero(self.chart().clone(), 0))
            }
        })
    }

    pub(super) fn scale(&self, factor: &Expr) -> Result<Self, GaugeError> {
        self.build(|i, j| scale_form(&self.rows[i][j], factor))
    }

    pub(super) fn with_domain(mut self, domain: &BTreeSet<DomainCondition>) -> Self {
        for form in self.rows.iter_mut().flatten() {
            form.domain.extend(domain.iter().cloned());
        }
        self
    }

    pub(super) fn require_compatible(&self, other: &Self) -> Result<(), GaugeError> {
        self.rows[0][0].require_chart(other.chart())?;
        if self.rank() != other.rank() {
            return Err(GeometryError::Shape {
                expected: self.rank(),
                actual: other.rank(),
            }
            .into());
        }
        Ok(())
    }

    fn combine(&self, other: &Self, subtract: bool) -> Result<Self, GaugeError> {
        self.require_compatible(other)?;
        check_degree(self.degree(), other.degree())?;
        let sign = Expr::integer(if subtract { -1 } else { 1 });
        self.build(|i, j| {
            let mut terms = Terms::default();
            terms.push_scaled_form(&self.rows[i][j], &Expr::integer(1));
            terms.push_scaled_form(&other.rows[i][j], &sign);
            finish_form(terms, self.chart(), self.degree())
        })
    }

    fn build(
        &self,
        entry: impl Fn(usize, usize) -> Result<DifferentialForm, GaugeError>,
    ) -> Result<Self, GaugeError> {
        let rows = (0..self.rank())
            .map(|i| (0..self.rank()).map(|j| entry(i, j)).collect())
            .collect::<Result<_, _>>()?;
        Ok(Self { rows })
    }
}

pub(super) fn check_degree(expected: isize, actual: isize) -> Result<(), GaugeError> {
    if expected != actual {
        return Err(FormError::DegreeMismatch {
            left: expected,
            right: actual,
        }
        .into());
    }
    Ok(())
}

pub(super) fn scalar_form(chart: &Chart, value: Expr) -> Result<DifferentialForm, GaugeError> {
    let mut terms = Terms::default();
    terms.push(Vec::new(), value);
    finish_form(terms, chart, 0)
}

pub(super) fn scale_form(
    form: &DifferentialForm,
    factor: &Expr,
) -> Result<DifferentialForm, GaugeError> {
    let mut terms = Terms::default();
    terms.push_scaled_form(form, factor);
    finish_form(terms, form.chart(), form.degree())
}

pub(super) fn finish_form(
    terms: Terms,
    chart: &Chart,
    degree: isize,
) -> Result<DifferentialForm, GaugeError> {
    reduce_form(terms.finish(chart.clone(), degree)?)
}

pub(super) fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn check_shape<T>(rows: &[Vec<T>]) -> Result<(), GaugeError> {
    const MAX_MATRIX_RANK: usize = 16;
    let rank = rows.len();
    if rank == 0 {
        return Err(GaugeError::EmptyMatrix);
    }
    if rank > MAX_MATRIX_RANK {
        return Err(GeometryError::Limit {
            resource: "matrix form rank",
            limit: MAX_MATRIX_RANK,
        }
        .into());
    }
    if let Some(row) = rows.iter().find(|row| row.len() != rank) {
        return Err(GeometryError::Shape {
            expected: rank,
            actual: row.len(),
        }
        .into());
    }
    Ok(())
}

fn reduce_form(mut form: DifferentialForm) -> Result<DifferentialForm, GaugeError> {
    for coefficient in form.terms.values_mut() {
        let mut contains_i = false;

        coefficient.visit_unique(|node| contains_i |= is_imaginary_unit(node));
        if contains_i {
            let reduced =
                rewrite_bottom_up(coefficient, &ImaginaryPowers).map_err(GeometryError::from)?;
            if reduced != *coefficient {
                *coefficient = normalize(reduced)?;
                form.domain
                    .extend(coefficient.domain_conditions().iter().cloned());
            }
        }
    }
    form.terms.retain(|_, coefficient| !is_zero(coefficient));
    Ok(form)
}

fn is_imaginary_unit(expression: &Expr) -> bool {
    matches!(expression.view(), ExprView::Function { function, args: [] } if function.name() == "I")
}

// The scalar normalizer treats opaque constants as atoms. The matrix coefficient
// field specializes the exact constant I by I² = −1 (never the symbol named I).
struct ImaginaryPowers;

impl RewriteRule for ImaginaryPowers {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Pow { base, exponent } = expression.view() else {
            return None;
        };
        if !is_imaginary_unit(base) {
            return None;
        }
        let residue = (exponent % 4_u8 + 4_u8) % 4_u8;
        Some(if residue == 0.into() {
            Expr::integer(1)
        } else if residue == 1.into() {
            imaginary_unit()
        } else if residue == 2.into() {
            Expr::integer(-1)
        } else {
            signed(imaginary_unit(), true)
        })
    }
}
