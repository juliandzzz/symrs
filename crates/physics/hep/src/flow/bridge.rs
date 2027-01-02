//! Multiprecision continuation of master integrals derived from graphs or IBP families.
//!
//! If HyperInt reports an obstructed integration order, [`MpFeynmanFlow::from_graph`]
//! is an explicit numerical alternative. It needs a master basis and boundary data for
//! the dimensionally regulated family; a fixed-dimensional graph period is not a
//! boundary vector for that family.

use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use crate::graph::{FeynmanGraph, GraphIbpError};
use crate::ibp::{IntegralFamily, IntegralId, Propagator, SeedBounds};

use super::amflow::AuxiliaryMassFlow;
use super::{
    DifferentialEquationSystem, EvaluationOptions, FlowError, MpBoundarySeed, MpIntegralEvaluator,
    MpTransportedValues,
};

/// Settings for deriving and continuing a one-parameter family connection.
#[derive(Clone, Debug)]
pub struct MpFlowSettings {
    /// The kinematic or auxiliary squared-mass coordinate.
    pub parameter: Symbol,
    /// The regulator symbol in `d = 4 - 2*epsilon`.
    pub epsilon: Symbol,
    /// Seed bounds for the exact IBP elimination.
    pub bounds: SeedBounds,
    /// Fractional-bit precision of the supplied seed and all destinations.
    pub precision: BinaryPrecision,
    /// Numerical continuation and regulator truncation settings.
    pub evaluation: EvaluationOptions,
}

/// An error converting a graph to an IBP family or constructing its numerical flow.
#[derive(Debug, Error)]
pub enum GraphFlowError {
    #[error(transparent)]
    Graph(#[from] GraphIbpError),
    #[error(transparent)]
    Flow(#[from] FlowError),
}

/// A compiled one-parameter flow with the master ordering of its IBP family.
pub struct MpFeynmanFlow {
    basis: Vec<IntegralId>,
    evaluator: MpIntegralEvaluator,
}

impl MpFeynmanFlow {
    /// Routes a loop graph, derives its IBP connection, and compiles the MP evaluator.
    ///
    /// `gram`, `completion`, and `dimension` follow [`FeynmanGraph::to_ibp_family`].
    /// In particular the indices in `basis` refer to the routed edge order followed
    /// by the numerator completion lines. Returns `None` for a scaleless graph.
    /// The caller can select this route after HyperInt has returned an obstruction;
    /// reducing the graph to an IBP family does not require linear reducibility.
    pub fn from_graph(
        graph: &FeynmanGraph,
        gram: Vec<Vec<Expr>>,
        completion: Vec<Propagator>,
        dimension: Symbol,
        basis: &[IntegralId],
        settings: MpFlowSettings,
    ) -> Result<Option<Self>, GraphFlowError> {
        let Some(family) = graph.to_ibp_family(gram, completion, dimension)? else {
            return Ok(None);
        };
        Ok(Some(Self::from_family(&family, basis, settings)?))
    }

    /// Derives and compiles a connection for the supplied IBP master basis.
    ///
    /// The basis must span the reduced master space and follow the conventions of
    /// [`DifferentialEquationSystem::from_family`]. Fix all other physical scales
    /// in the family before construction.
    pub fn from_family(
        family: &IntegralFamily,
        basis: &[IntegralId],
        settings: MpFlowSettings,
    ) -> Result<Self, FlowError> {
        let system = DifferentialEquationSystem::from_family(
            family,
            basis,
            settings.parameter,
            settings.epsilon,
            settings.bounds,
        )?;
        Self::compile(&system, basis, settings.precision, settings.evaluation)
    }

    /// Derives and compiles a flow in the auxiliary squared mass `z`.
    ///
    /// Construct the family with its physical propagator masses already shifted
    /// to `m² + z` and fixed external kinematics, as in
    /// [`AuxiliaryMassFlow::from_shifted_family`]. Supply a boundary at finite `z`
    /// to [`Self::evaluate`]. The physical destination is `z = 0` when the
    /// connection is regular there; this method does not compute a singular limit
    /// or generate large-mass boundary data.
    pub fn from_shifted_family(
        family: &IntegralFamily,
        basis: &[IntegralId],
        settings: MpFlowSettings,
    ) -> Result<Self, FlowError> {
        let auxiliary = AuxiliaryMassFlow::from_shifted_family(
            family,
            basis,
            settings.parameter,
            settings.epsilon,
            settings.bounds,
        )?;
        Self::compile(
            auxiliary.system(),
            basis,
            settings.precision,
            settings.evaluation,
        )
    }

    /// The order of integral values in seeds, results, and error estimates.
    pub fn basis(&self) -> &[IntegralId] {
        &self.basis
    }

    /// Continues a caller-supplied Laurent boundary at a regular point.
    ///
    /// The seed must use the flow coordinate, branch, precision, and master ordering
    /// of the requested continuation. Returns values and per-master absolute error
    /// estimates (not rigorous bounds).
    pub fn evaluate(
        &self,
        seed: &MpBoundarySeed,
        destination: &HighPrecisionComplex,
    ) -> Result<(MpTransportedValues, Vec<HighPrecisionReal>), FlowError> {
        self.evaluator.evaluate(seed, destination)
    }

    /// Continues one regular boundary independently to destinations in input order.
    pub fn evaluate_many(
        &self,
        seed: &MpBoundarySeed,
        destinations: &[HighPrecisionComplex],
    ) -> Result<Vec<(MpTransportedValues, Vec<HighPrecisionReal>)>, FlowError> {
        self.evaluator.evaluate_many(seed, destinations)
    }

    fn compile(
        system: &DifferentialEquationSystem,
        basis: &[IntegralId],
        precision: BinaryPrecision,
        evaluation: EvaluationOptions,
    ) -> Result<Self, FlowError> {
        Ok(Self {
            basis: basis.to_vec(),
            evaluator: MpIntegralEvaluator::new(system, precision, evaluation)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use symrs_algebra::RationalFunction;

    use crate::flow::MpLaurentSeries;
    use crate::hyperlog::fubini::LinearOrder;
    use crate::hyperlog::integrate::{
        GraphPeriodOptions, IntegrationError, integrate_graph_period_with,
    };

    use super::*;

    #[test]
    fn obstructed_bubble_graph_continues_masters() {
        let graph = FeynmanGraph::equal_mass_bubble(
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), Expr::symbol("rho")]),
        );
        assert!(matches!(
            integrate_graph_period_with(
                &graph,
                &GraphPeriodOptions {
                    dimension: 2,
                    ..GraphPeriodOptions::default()
                }
            ),
            Err(IntegrationError::ObstructedOrder(
                LinearOrder::Obstructed { .. }
            ))
        ));

        let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        let settings = settings("rho");
        let p = settings.precision;
        let flow = MpFeynmanFlow::from_graph(
            &graph,
            graph.external_gram(None).unwrap(),
            Vec::new(),
            Symbol::new("d"),
            &basis,
            settings,
        )
        .unwrap()
        .expect("the massive bubble is not scaleless");
        assert_eq!(flow.basis(), &basis);

        let tadpole = tadpole_reference(&real(1, p));
        let start = real(2, p);
        let seed = MpBoundarySeed::new(
            HighPrecisionComplex::from_real(start.clone()),
            vec![tadpole.clone(), bubble_reference(&start)],
        )
        .unwrap();
        let destinations = [5, 1].map(|rho| HighPrecisionComplex::from_real(real(rho, p)));
        let results = flow.evaluate_many(&seed, &destinations).unwrap();
        assert_eq!(results.len(), destinations.len());
        for ((values, errors), destination) in results.iter().zip(destinations) {
            assert_eq!(errors.len(), basis.len());
            assert_series_close(&values[0], &tadpole);
            assert_series_close(&values[1], &bubble_reference(destination.real()));
        }
    }

    #[test]
    fn auxiliary_mass_tadpole_reaches_physical_mass() {
        let settings = settings("z");
        let p = settings.precision;
        let mass = RationalFunction::one()
            .add(&RationalFunction::variable(settings.parameter.clone()))
            .unwrap();
        let family = IntegralFamily::massive_tadpole(mass).unwrap();
        let basis = [IntegralId::new(vec![1])];
        let flow = MpFeynmanFlow::from_shifted_family(&family, &basis, settings).unwrap();
        let seed = MpBoundarySeed::new(
            HighPrecisionComplex::from_real(real(1, p)),
            vec![tadpole_reference(&real(2, p))],
        )
        .unwrap();
        let (values, _) = flow
            .evaluate(&seed, &HighPrecisionComplex::zero(p))
            .unwrap();
        assert_series_close(&values[0], &tadpole_reference(&real(1, p)));
    }

    #[test]
    fn scaleless_graph_has_no_flow() {
        let graph = FeynmanGraph::tadpole(Expr::integer(0));
        assert!(
            MpFeynmanFlow::from_graph(
                &graph,
                Vec::new(),
                Vec::new(),
                Symbol::new("d"),
                &[IntegralId::new(vec![1])],
                settings("rho"),
            )
            .unwrap()
            .is_none()
        );
    }

    fn settings(parameter: &str) -> MpFlowSettings {
        MpFlowSettings {
            parameter: Symbol::new(parameter),
            epsilon: Symbol::new("eps"),
            bounds: SeedBounds::default(),
            precision: BinaryPrecision::new(96).unwrap(),
            evaluation: EvaluationOptions {
                epsilon_order: 0,
                ..EvaluationOptions::default()
            },
        }
    }

    fn tadpole_reference(mass: &HighPrecisionReal) -> MpLaurentSeries {
        // Γ(ε) (m²)^(1−ε) / (1−ε).
        let p = mass.precision();
        let finite = real(1, p)
            .checked_sub(&euler_gamma(p))
            .unwrap()
            .checked_sub(&mass.ln().unwrap())
            .unwrap()
            .checked_mul(mass)
            .unwrap();
        laurent([mass.clone(), finite])
    }

    fn bubble_reference(rho: &HighPrecisionReal) -> MpLaurentSeries {
        // Γ(ε) ∫₀¹ (1 + ρ x(1−x))^(−ε) dx, with ρ = −p².
        let p = rho.precision();
        let one = real(1, p);
        let r = rho
            .checked_div(&rho.checked_add(&real(4, p)).unwrap())
            .unwrap()
            .sqrt()
            .unwrap();
        let mean_log = one
            .checked_add(&r)
            .unwrap()
            .checked_div(&one.checked_sub(&r).unwrap())
            .unwrap()
            .ln()
            .unwrap()
            .checked_div(&r)
            .unwrap()
            .checked_sub(&real(2, p))
            .unwrap();
        laurent([
            one,
            euler_gamma(p).checked_add(&mean_log).unwrap().negated(),
        ])
    }

    fn laurent(coefficients: [HighPrecisionReal; 2]) -> MpLaurentSeries {
        MpLaurentSeries::new(-1, coefficients.map(HighPrecisionComplex::from_real).into()).unwrap()
    }

    fn real(value: i64, precision: BinaryPrecision) -> HighPrecisionReal {
        HighPrecisionReal::from_integer(&value.into(), precision).unwrap()
    }

    fn euler_gamma(precision: BinaryPrecision) -> HighPrecisionReal {
        let numerator = "5772156649015328606065120900824024310421593359399"
            .parse()
            .unwrap();
        let value = BigRational::new(numerator, BigInt::from(10).pow(49));
        HighPrecisionReal::from_rational(&value, precision).unwrap()
    }

    fn assert_series_close(actual: &MpLaurentSeries, expected: &MpLaurentSeries) {
        let tolerance = HighPrecisionReal::from_f64(2_f64.powi(-70), actual.precision()).unwrap();
        assert_eq!(actual.min_power(), expected.min_power());
        assert_eq!(actual.max_power(), expected.max_power());
        for (actual, expected) in actual.coefficients().iter().zip(expected.coefficients()) {
            let difference = actual.checked_sub(expected).unwrap();
            assert!(difference.real().abs().compare(&tolerance).unwrap().is_lt());
            assert!(difference.imaginary().is_zero());
        }
    }
}
