use symrs::simplification::{complex_im, complex_re};
use symrs::{Assumptions, SymbolicExprMatrix};
use symrs_core::{ExactConstant, Expr, ExprView};

use super::{Entries, LindbladError, Scalar};

#[derive(Clone, Debug)]
pub(super) struct Cartesian {
    real: Expr,
    imaginary: Expr,
}

impl Cartesian {
    pub(super) fn new(real: Expr, imaginary: Expr) -> Self {
        Self { real, imaginary }
    }

    pub(super) fn parts(&self) -> (&Expr, &Expr) {
        (&self.real, &self.imaginary)
    }

    pub(super) fn read_matrix(
        matrix: &SymbolicExprMatrix,
        assumptions: Option<&Assumptions>,
    ) -> Result<Entries<Self>, LindbladError> {
        symrs_core::check_cancelled()?;
        super::check_storage::<((usize, usize), Self)>(matrix.stored_entries(), 1)?;
        let mut entries = Entries::new();
        for (row, column, value) in matrix.iter_stored() {
            symrs_core::check_cancelled()?;
            let scalar = Self::new(
                complex_re(value, assumptions),
                complex_im(value, assumptions),
            );
            if !scalar.is_zero() {
                entries.insert((row, column), scalar);
            }
        }
        Ok(entries)
    }

    pub(super) fn to_expr(&self) -> Expr {
        Expr::add([
            self.real.clone(),
            Expr::mul([
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                self.imaginary.clone(),
            ]),
        ])
    }
}

impl Scalar for Cartesian {
    type Rate = Expr;

    fn is_zero(&self) -> bool {
        self.real.is_zero() && self.imaginary.is_zero()
    }

    fn sum(values: impl IntoIterator<Item = Self>) -> Self {
        let (real, imaginary): (Vec<_>, Vec<_>) = values
            .into_iter()
            .map(|value| (value.real, value.imaginary))
            .unzip();
        Self {
            real: Expr::add(real),
            imaginary: Expr::add(imaginary),
        }
    }

    fn conjugate(&self) -> Self {
        Self {
            real: self.real.clone(),
            imaginary: scale(&self.imaginary, &Expr::integer(-1)),
        }
    }

    fn mul_conj(&self, other: &Self) -> Self {
        Self {
            real: Expr::add([
                Expr::mul([self.real.clone(), other.real.clone()]),
                Expr::mul([self.imaginary.clone(), other.imaginary.clone()]),
            ]),
            imaginary: Expr::add([
                Expr::mul([self.imaginary.clone(), other.real.clone()]),
                Expr::mul([
                    Expr::integer(-1),
                    self.real.clone(),
                    other.imaginary.clone(),
                ]),
            ]),
        }
    }

    fn minus_i(&self) -> Self {
        Self {
            real: self.imaginary.clone(),
            imaginary: scale(&self.real, &Expr::integer(-1)),
        }
    }

    fn minus_half(self) -> Self {
        self.weight(&Expr::rational(-1, 2).expect("two is nonzero"))
    }

    fn weight(self, rate: &Self::Rate) -> Self {
        Self {
            real: scale(&self.real, rate),
            imaginary: scale(&self.imaginary, rate),
        }
    }

    fn same_value(&self, other: &Self) -> bool {
        // Source restrictions are retained in the generator’s matrix-wide domain.
        self.real.without_conditions() == other.real.without_conditions()
            && self.imaginary.without_conditions() == other.imaginary.without_conditions()
    }
}

fn scale(value: &Expr, factor: &Expr) -> Expr {
    // Distribute real scales so the trace gain/loss terms collect together.
    if let ExprView::Add(terms) = value.view() {
        Expr::add(
            terms
                .iter()
                .map(|term| Expr::mul([factor.clone(), term.clone()])),
        )
        .with_conditions(value.domain_conditions().iter().cloned())
    } else {
        Expr::mul([factor.clone(), value.clone()])
    }
}
