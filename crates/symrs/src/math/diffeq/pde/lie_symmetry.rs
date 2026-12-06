//! Lie point prolongations and infinitesimal invariance on scalar jets.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::Zero;

use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprView, Symbol, differentiate, substitute};

use super::analysis::{PdeAnalysisError, bounded, neg, normal_form, zero};
use super::jet::{
    JetAxis, JetCoordinate, JetFrame, JetSpace, SolvedJetEquation, coordinates_through,
};

/// Infinitesimal generator `xi*d_x + tau*d_t + eta*d_u`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiePointSymmetry {
    infinitesimals: [Expr; 3],
}

/// The prolongation of a point generator, with coefficients through the
/// requested jet order. The mixed jet `u_xt` occurs only once.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LieProlongation {
    jet: JetSpace,
    coefficients: ProlongedCoefficients,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ProlongedCoefficients {
    independent: [Expr; 2],
    dependent: Vec<Expr>,
    order: u8,
}

impl LiePointSymmetry {
    /// Constructs a candidate generator. Prolongation checks that its
    /// coefficients depend only on `x,t,u` and free parameters.
    pub fn new(xi: Expr, tau: Expr, eta: Expr) -> Self {
        Self {
            infinitesimals: [xi, tau, eta],
        }
    }

    /// Returns the coefficients ordered as `(xi,tau,eta)`.
    pub fn infinitesimals(&self) -> [&Expr; 3] {
        self.infinitesimals.each_ref()
    }

    /// Computes `pr^(order) X` using the total derivative recurrence.
    /// Orders zero, one, and two are supported.
    pub fn prolong(&self, jet: &JetSpace, order: u8) -> Result<LieProlongation, PdeAnalysisError> {
        let coefficients = self.prolonged_coefficients(jet, order)?;
        Ok(LieProlongation {
            jet: jet.clone(),
            coefficients,
        })
    }

    /// Returns `pr^(n) X(Delta)` restricted to `Delta = 0`, without
    /// imposing higher-order differential consequences.
    pub fn invariance_residual(
        &self,
        equation: &SolvedJetEquation,
    ) -> Result<Expr, PdeAnalysisError> {
        let prolonged = self.prolonged_coefficients(equation, equation.order())?;
        equation.restrict(&prolonged.apply(equation, &equation.residual())?)
    }

    /// An exact zero invariance residual certifies infinitesimal invariance.
    /// A nonzero residual means no invariance was established by this check.
    pub fn is_symmetry(&self, equation: &SolvedJetEquation) -> Result<bool, PdeAnalysisError> {
        Ok(zero(&self.invariance_residual(equation)?))
    }

    fn prolonged_coefficients(
        &self,
        jet: &impl JetFrame,
        order: u8,
    ) -> Result<ProlongedCoefficients, PdeAnalysisError> {
        if order > 2 {
            return Err(PdeAnalysisError::InvalidJetOrder);
        }
        bounded(&self.infinitesimals())?;
        for coefficient in self.infinitesimals() {
            jet.validate_order(coefficient, 0)?;
        }
        let [xi, tau, eta] = &self.infinitesimals;
        let mut dependent = vec![eta.clone()];
        if order >= 1 {
            let dx = [
                jet.total_derivative(xi, JetAxis::X)?,
                jet.total_derivative(tau, JetAxis::X)?,
            ];
            let dt = [
                jet.total_derivative(xi, JetAxis::T)?,
                jet.total_derivative(tau, JetAxis::T)?,
            ];
            use JetCoordinate::{Ut, Utt, Ux, Uxt, Uxx};
            let eta_x = extend(jet, eta, JetAxis::X, [Ux, Ut], &dx)?;
            let eta_t = extend(jet, eta, JetAxis::T, [Ux, Ut], &dt)?;
            dependent.extend([eta_x, eta_t]);
            if order == 2 {
                let eta_x = &dependent[Ux as usize];
                let eta_t = &dependent[Ut as usize];
                let second = [
                    extend(jet, eta_x, JetAxis::X, [Uxx, Uxt], &dx)?,
                    extend(jet, eta_x, JetAxis::T, [Uxx, Uxt], &dt)?,
                    extend(jet, eta_t, JetAxis::T, [Uxt, Utt], &dt)?,
                ];
                dependent.extend(second);
            }
        }
        Ok(ProlongedCoefficients {
            independent: [xi.clone(), tau.clone()],
            dependent,
            order,
        })
    }

    /// Reduces the PDE using a supplied similarity coordinate and profile.
    /// `section` gives `(x(z),t(z))` where `z(x,t)=z` and `factor=1`.
    /// The reduction certifies infinitesimal invariance, the invariant-surface
    /// equation, and `PDE residual on ansatz = factor(x,t) * ODE residual`.
    /// The returned domain includes nonvanishing `amplitude` and `factor`.
    pub fn reduce_invariant_profile(
        &self,
        equation: &SolvedJetEquation,
        ansatz: &SimilarityAnsatz,
        section: [Expr; 2],
        factor: Expr,
    ) -> Result<SimilarityReduction, PdeAnalysisError> {
        let jet = equation;
        let residual = equation.residual();
        validate_reduction(
            jet,
            self.infinitesimals(),
            &residual,
            ansatz,
            &section,
            &factor,
        )?;
        let invariance = certify_zero(
            self.invariance_residual(equation)?,
            "generator is not a PDE symmetry",
        )?;
        let lifted = ansatz.lift(jet, equation.order())?;
        let invariance = substitute(&invariance, &lifted)?;
        let [invariant, surface] = self.profile_tangency(jet, ansatz, &lifted)?;
        let on_profile = normal_form(substitute(&residual, &lifted)?)?;
        let (ode, section_variable, section_factor) =
            section_ode(jet, ansatz, section, &factor, &on_profile)?;
        let z = Expr::symbol(ansatz.profile_symbols[0].name());
        let reinstated = substitute(&ode, &HashMap::from([(z, ansatz.variable.clone())]))?;
        let identity = certify_zero(
            Expr::add([on_profile, neg(Expr::mul([factor.clone(), reinstated]))]),
            "reduced residual depends on a second independent variable",
        )?;
        let mut domain: BTreeSet<_> = [
            invariance,
            invariant,
            surface,
            section_variable,
            section_factor,
            identity,
        ]
        .iter()
        .flat_map(Expr::domain_conditions)
        .cloned()
        .collect();
        for expression in [&ansatz.amplitude, &factor] {
            if expression.as_rational().is_none() {
                domain.insert(DomainCondition::NonZero(expression.clone()));
            }
        }
        Ok(SimilarityReduction {
            ansatz: ansatz.clone(),
            ode,
            domain,
        })
    }

    /// Derives and certifies the traveling-wave variable `z = x - xi*t/tau`
    /// for a translation with constant `xi`, nonzero constant `tau`, and `eta=0`.
    pub fn traveling_wave_reduction(
        &self,
        equation: &SolvedJetEquation,
        profile_symbols: [Symbol; 4],
    ) -> Result<SimilarityReduction, PdeAnalysisError> {
        let [xi, tau, eta] = self.infinitesimals();
        let jet = equation;
        bounded(&[xi, tau, eta])?;
        if !zero(eta)
            || zero(tau)
            || [xi, tau].into_iter().any(|expression| {
                expression
                    .free_symbols_iter()
                    .any(|symbol| jet.all_symbols().any(|s| s == symbol))
            })
        {
            return Err(PdeAnalysisError::Unsupported(
                "traveling-wave reduction requires a constant translation with nonzero tau",
            ));
        }
        let x = Expr::symbol(jet.independent(JetAxis::X).name());
        let t = Expr::symbol(jet.independent(JetAxis::T).name());
        let velocity = Expr::mul([xi.clone(), Expr::pow(tau.clone(), -1)?]);
        let variable = Expr::add([x, neg(Expr::mul([velocity, t]))]);
        let z = Expr::symbol(profile_symbols[0].name());
        let ansatz = SimilarityAnsatz::new(
            profile_symbols,
            variable,
            Expr::integer(1),
            Expr::integer(0),
        )?;
        self.reduce_invariant_profile(equation, &ansatz, [z, Expr::integer(0)], Expr::integer(1))
    }

    /// Derives `z=x*t^(-w_x/w_t)` and `u=t^(w_u/w_t)*F(z)` on `t>0`
    /// from a diagonal dilation with rational weights and nonzero `w_t`.
    /// Pass the result to [`Self::reduce_invariant_profile`] to certify an ODE.
    pub fn scaling_profile(
        &self,
        equation: &SolvedJetEquation,
        profile_symbols: [Symbol; 4],
    ) -> Result<SimilarityAnsatz, PdeAnalysisError> {
        let x = equation.independent(JetAxis::X);
        let t = equation.independent(JetAxis::T);
        let u = equation.coordinate_symbol(JetCoordinate::U);
        let [xi, tau, eta] = self.infinitesimals();
        let x_weight = dilation_weight(xi, x)?;
        let t_weight = dilation_weight(tau, t)?;
        let u_weight = dilation_weight(eta, u)?;
        if t_weight.is_zero() {
            return Err(PdeAnalysisError::Unsupported(
                "diagonal dilation has zero temporal weight",
            ));
        }
        let t = Expr::symbol(t.name());
        let positive_time = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [t.clone()]);
        let variable = Expr::mul([
            Expr::symbol(x.name()),
            time_power(&t, -x_weight / &t_weight)?,
        ])
        .with_domain_condition(positive_time);
        let amplitude = time_power(&t, u_weight / t_weight)?;
        SimilarityAnsatz::new(profile_symbols, variable, amplitude, Expr::integer(0))
    }

    fn profile_tangency(
        &self,
        jet: &impl JetFrame,
        ansatz: &SimilarityAnsatz,
        lifted: &HashMap<Expr, Expr>,
    ) -> Result<[Expr; 2], PdeAnalysisError> {
        let [xi, tau, eta] = self.infinitesimals();
        let [dx, dt] = [JetAxis::X, JetAxis::T]
            .map(|axis| differentiate(&ansatz.variable, jet.independent(axis)));
        let invariant = Expr::add([Expr::mul([xi.clone(), dx?]), Expr::mul([tau.clone(), dt?])]);
        let invariant = certify_zero(
            substitute(&invariant, lifted)?,
            "similarity variable is not invariant",
        )?;
        let surface = Expr::add([
            eta.clone(),
            neg(Expr::mul([xi.clone(), jet.coordinate(JetCoordinate::Ux)])),
            neg(Expr::mul([tau.clone(), jet.coordinate(JetCoordinate::Ut)])),
        ]);
        let surface = certify_zero(
            substitute(&surface, lifted)?,
            "profile graph is not invariant",
        )?;
        Ok([invariant, surface])
    }
}

impl LieProlongation {
    /// The prolonged coefficient on a dependent jet, if within the order.
    pub fn coefficient(&self, coordinate: JetCoordinate) -> Option<&Expr> {
        self.coefficients.dependent.get(coordinate as usize)
    }

    /// Applies this prolonged vector field to a free-jet expression.
    pub fn apply(&self, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.coefficients.apply(&self.jet, expression)
    }
}

impl ProlongedCoefficients {
    fn apply(&self, jet: &impl JetFrame, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        let symbols = jet.validate_order(expression, self.order)?;
        let mut terms = Vec::new();
        for (axis, coefficient) in [JetAxis::X, JetAxis::T].into_iter().zip(&self.independent) {
            let symbol = jet.independent(axis);
            if !zero(coefficient) && symbols.contains(symbol) {
                terms.push(Expr::mul([
                    coefficient.clone(),
                    differentiate(expression, symbol)?,
                ]));
            }
        }
        for (coordinate, coefficient) in coordinates_through(self.order).zip(&self.dependent) {
            let symbol = jet.coordinate_symbol(coordinate);
            if !zero(coefficient) && symbols.contains(symbol) {
                terms.push(Expr::mul([
                    coefficient.clone(),
                    differentiate(expression, symbol)?,
                ]));
            }
        }
        let result = Expr::add(terms).with_conditions(
            expression
                .domain_conditions()
                .iter()
                .chain(
                    self.independent
                        .iter()
                        .chain(&self.dependent)
                        .flat_map(Expr::domain_conditions),
                )
                .cloned(),
        );
        normal_form(result)
    }
}

fn extend(
    jet: &impl JetFrame,
    coefficient: &Expr,
    axis: JetAxis,
    coordinates: [JetCoordinate; 2],
    derivatives: &[Expr; 2],
) -> Result<Expr, PdeAnalysisError> {
    let [ux, ut] = coordinates.map(|c| jet.coordinate(c));
    normal_form(Expr::add([
        jet.total_derivative(coefficient, axis)?,
        neg(Expr::mul([ux, derivatives[0].clone()])),
        neg(Expr::mul([ut, derivatives[1].clone()])),
    ]))
}

/// A separated profile ansatz `u = offset(x,t) + amplitude(x,t) * F(z(x,t))`.
/// The four profile symbols stand for `z`, `F`, `F'`, and `F''`, respectively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimilarityAnsatz {
    profile_symbols: [Symbol; 4],
    variable: Expr,
    amplitude: Expr,
    offset: Expr,
}

/// An ODE residual with a certified invariant-graph ansatz and a local domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimilarityReduction {
    ansatz: SimilarityAnsatz,
    ode: Expr,
    domain: BTreeSet<DomainCondition>,
}

impl SimilarityAnsatz {
    /// Constructs the ansatz from distinct formal profile symbols. The
    /// reduction checks their disjointness from the PDE and its jet symbols.
    pub fn new(
        profile_symbols: [Symbol; 4],
        variable: Expr,
        amplitude: Expr,
        offset: Expr,
    ) -> Result<Self, PdeAnalysisError> {
        bounded(&[&variable, &amplitude, &offset])?;
        if profile_symbols.iter().collect::<BTreeSet<_>>().len() != profile_symbols.len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        Ok(Self {
            profile_symbols,
            variable: real_similarity_powers(&variable)?,
            amplitude: real_similarity_powers(&amplitude)?,
            offset: real_similarity_powers(&offset)?,
        })
    }

    /// Returns `z(x,t)`, the invariant independent variable.
    pub fn variable(&self) -> &Expr {
        &self.variable
    }

    /// Returns the profile symbols in order `(z, F, F', F'')`.
    pub fn profile_symbols(&self) -> &[Symbol; 4] {
        &self.profile_symbols
    }

    /// Returns the exact profile expression in terms of the formal value `F`.
    pub fn graph(&self) -> Expr {
        Expr::add([
            self.offset.clone(),
            Expr::mul([
                self.amplitude.clone(),
                Expr::symbol(self.profile_symbols[1].name()),
            ]),
        ])
    }

    fn lift(
        &self,
        jet: &impl JetFrame,
        order: u8,
    ) -> Result<HashMap<Expr, Expr>, PdeAnalysisError> {
        use JetCoordinate::*;
        let graph = self.graph();
        let x = jet.independent(JetAxis::X);
        let t = jet.independent(JetAxis::T);
        let dx = self.profile_derivative(&graph, x)?;
        let dt = self.profile_derivative(&graph, t)?;
        let mut derivatives = vec![graph, dx, dt];
        if order == 2 {
            let xx = self.profile_derivative(&derivatives[Ux as usize], x)?;
            let xt = self.profile_derivative(&derivatives[Ux as usize], t)?;
            let tt = self.profile_derivative(&derivatives[Ut as usize], t)?;
            derivatives.extend([xx, xt, tt]);
        }
        Ok(coordinates_through(order)
            .map(|c| jet.coordinate(c))
            .zip(derivatives)
            .collect())
    }

    fn profile_derivative(
        &self,
        expression: &Expr,
        coordinate: &Symbol,
    ) -> Result<Expr, PdeAnalysisError> {
        let [_, f, df, ddf] = &self.profile_symbols;
        normal_form(Expr::add([
            differentiate(expression, coordinate)?,
            Expr::mul([
                differentiate(&self.variable, coordinate)?,
                Expr::add([
                    Expr::mul([Expr::symbol(df.name()), differentiate(expression, f)?]),
                    Expr::mul([Expr::symbol(ddf.name()), differentiate(expression, df)?]),
                ]),
            ]),
        ]))
    }
}

fn real_similarity_powers(expression: &Expr) -> Result<Expr, PdeAnalysisError> {
    let mut powers = Vec::new();
    expression.visit_unique(|node| {
        if let ExprView::Function { function, args } = node.view() {
            let (base, exponent) = match (function.name(), args) {
                ("sqrt", [base]) => (base, Some(BigRational::new(1.into(), 2.into()))),
                ("principal_power", [base, exponent]) => (base, exponent.as_rational().cloned()),
                _ => return,
            };
            if let Some(exponent) = exponent
                && base.as_symbol().is_some()
            {
                powers.push((node.clone(), base.clone(), exponent));
            }
        }
    });
    let replacements = powers
        .into_iter()
        .map(|(node, base, exponent)| {
            // Principal complex and exact real powers agree on the positive-real branch.
            let real = Expr::pow_rational(base.clone(), exponent)?.with_domain_condition(
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [base]),
            );
            Ok((
                node.clone(),
                real.with_conditions(node.domain_conditions().iter().cloned()),
            ))
        })
        .collect::<Result<HashMap<_, _>, crate::ExprError>>()?;
    Ok(substitute(expression, &replacements)?)
}

impl SimilarityReduction {
    /// Returns the certified ansatz, including the independent variable.
    pub fn ansatz(&self) -> &SimilarityAnsatz {
        &self.ansatz
    }

    /// Returns the left-minus-right ODE expression in the formal profile symbols.
    pub fn ode_residual(&self) -> &Expr {
        &self.ode
    }

    /// Conditions under which the residual identity and graph are certified.
    pub fn domain_conditions(&self) -> impl Iterator<Item = &DomainCondition> {
        self.domain.iter()
    }
}

fn dilation_weight(
    expression: &Expr,
    coordinate: &Symbol,
) -> Result<BigRational, PdeAnalysisError> {
    bounded(&[expression])?;
    let rate = normal_form(differentiate(expression, coordinate)?)?;
    let Some(weight) = rate
        .as_rational()
        .filter(|_| rate.domain_conditions().is_empty())
    else {
        return Err(PdeAnalysisError::Unsupported(
            "dilation weight is not a rational constant",
        ));
    };
    let remainder = normal_form(Expr::add([
        expression.clone(),
        neg(Expr::mul([Expr::symbol(coordinate.name()), rate.clone()])),
    ]))?;
    if !zero(&remainder) {
        return Err(PdeAnalysisError::Unsupported("dilation is not diagonal"));
    }
    Ok(weight.clone())
}

fn time_power(time: &Expr, exponent: BigRational) -> Result<Expr, PdeAnalysisError> {
    if exponent.is_zero() {
        return Ok(Expr::integer(1));
    }
    Ok(Expr::pow_rational(time.clone(), exponent)?)
}

fn validate_reduction(
    jet: &impl JetFrame,
    infinitesimals: [&Expr; 3],
    residual: &Expr,
    ansatz: &SimilarityAnsatz,
    section: &[Expr; 2],
    factor: &Expr,
) -> Result<(), PdeAnalysisError> {
    let profile = &ansatz.profile_symbols;
    if jet.all_symbols().any(|s| profile.contains(s)) {
        return Err(PdeAnalysisError::InvalidCoordinates);
    }
    let base = [&ansatz.variable, &ansatz.amplitude, &ansatz.offset, factor];
    bounded(&[
        infinitesimals[0],
        infinitesimals[1],
        infinitesimals[2],
        residual,
        base[0],
        base[1],
        base[2],
        base[3],
        &section[0],
        &section[1],
    ])?;
    for expression in base {
        let symbols = jet.validate_order(expression, 0)?;
        if symbols.contains(jet.coordinate_symbol(JetCoordinate::U))
            || profile.iter().any(|s| symbols.contains(s))
        {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
    }
    for expression in infinitesimals.into_iter().chain([residual]) {
        if expression
            .free_symbols_iter()
            .any(|symbol| profile.contains(symbol))
        {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
    }
    for expression in section {
        if expression
            .free_symbols_iter()
            .any(|symbol| jet.all_symbols().chain(&profile[1..]).any(|s| s == symbol))
        {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
    }
    if zero(&normal_form(factor.clone())?) || zero(&normal_form(ansatz.amplitude.clone())?) {
        return Err(PdeAnalysisError::Unsupported(
            "zero profile amplitude or residual factor",
        ));
    }
    Ok(())
}

fn section_ode(
    jet: &impl JetFrame,
    ansatz: &SimilarityAnsatz,
    section: [Expr; 2],
    factor: &Expr,
    on_profile: &Expr,
) -> Result<(Expr, Expr, Expr), PdeAnalysisError> {
    let symbols = [JetAxis::X, JetAxis::T].map(|axis| Expr::symbol(jet.independent(axis).name()));
    let map: HashMap<_, _> = symbols.into_iter().zip(section).collect();
    let z = Expr::symbol(ansatz.profile_symbols[0].name());
    let variable = certify_zero(
        Expr::add([substitute(&ansatz.variable, &map)?, neg(z)]),
        "section does not preserve z",
    )?;
    let unity = certify_zero(
        Expr::add([substitute(factor, &map)?, Expr::integer(-1)]),
        "factor is not one on section",
    )?;
    let ode = normal_form(substitute(on_profile, &map)?)?;
    Ok((ode, variable, unity))
}

fn certify_zero(expression: Expr, label: &'static str) -> Result<Expr, PdeAnalysisError> {
    let residual = normal_form(expression)?;
    if !zero(&residual) {
        return Err(PdeAnalysisError::VerificationFailed(label));
    }
    Ok(residual)
}
