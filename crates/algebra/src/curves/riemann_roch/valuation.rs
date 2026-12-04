use super::coordinates::Coordinates;
use super::jet::LocalChart;
use super::model::RiemannRochCurve;
use super::nullspace::check_shape;
use super::place::Place;
use crate::RationalFunction;
use crate::curves::CurveError;

impl RiemannRochCurve {
    /// Returns the valuation at a closed place, positive for a zero and
    /// negative for a pole. `None` denotes the identically zero function.
    /// If the first nonzero term is beyond the jet limit, returns `LimitExceeded`.
    pub fn valuation(
        &self,
        function: &RationalFunction,
        place: &Place,
    ) -> Result<Option<i64>, CurveError> {
        let ramification = self.ramification_at(place)?;
        let Some([numerator, denominator]) = self.valuation_inputs(function)? else {
            return Ok(None);
        };
        let infinity = place.projection_value().is_none();
        let chart = self.local_chart(place);
        let pole_weight = if infinity { ramification as i128 } else { 0 };
        let n = self.polynomial_order(&chart, &numerator, pole_weight)?;
        let d = self.polynomial_order(&chart, &denominator, pole_weight)?;
        i64::try_from(n - d)
            .map(Some)
            .map_err(|_| CurveError::LimitExceeded("curve valuation"))
    }

    fn polynomial_order(
        &self,
        chart: &LocalChart<'_>,
        polynomial: &Coordinates,
        pole_weight: i128,
    ) -> Result<i128, CurveError> {
        let (exponents, coefficients): (Vec<_>, Vec<_>) = polynomial.terms().unzip();
        let degree = if pole_weight == 0 {
            0
        } else {
            exponents
                .iter()
                .map(|[i, j]| i + j * self.y_weight)
                .max()
                .expect("nonzero polynomial")
        };
        let limit = self.limits.max_jet_order;
        let mut order = limit.min(1);
        while order != 0 {
            check_shape(exponents.len(), order, self.limits.max_matrix_entries)?;
            let columns = chart.columns(&exponents, degree, order)?;
            let field = columns[0][0].field();
            let scalars: Vec<_> = coefficients
                .iter()
                .map(|&coefficient| field.from_rational(coefficient.clone()))
                .collect();
            for n in 0..order {
                let mut value = field.zero();
                for (column, scalar) in columns.iter().zip(&scalars) {
                    value = column[n]
                        .mul(scalar)
                        .and_then(|term| value.add(&term))
                        .map_err(|_| CurveError::Arithmetic("curve valuation jet"))?;
                }
                if !value.is_zero() {
                    return Ok(n as i128 - degree as i128 * pole_weight);
                }
            }
            if order == limit {
                break;
            }
            order = order.saturating_mul(2).min(limit);
        }
        Err(CurveError::LimitExceeded("curve valuation jet order"))
    }
}
