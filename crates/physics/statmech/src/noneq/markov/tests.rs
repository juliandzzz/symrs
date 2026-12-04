use symrs_core::Expr;

use super::*;

#[test]
fn one_way_stationary_law_and_generator_are_exact() -> Result<(), MarkovError> {
    let chain = chain(3, &[(0, 1, 2, 0), (1, 2, 3, 0), (2, 0, 5, 0)])?;
    let law = chain.stationary_distribution()?;
    assert_eq!(law, [rational(15, 31), rational(10, 31), rational(6, 31)]);
    assert_stationarity(&chain, &law)?;
    assert_eq!(chain.detailed_balance(), DetailedBalance::Violated);
    assert!(matches!(
        chain.schnakenberg(),
        Err(MarkovError::IrreversibleChannel { channel: 0 })
    ));
    assert!(matches!(
        chain.entropy_production(&law),
        Err(MarkovError::IrreversibleChannel { channel: 0 })
    ));
    Ok(())
}

#[test]
fn symbolic_gth_satisfies_normalization_and_every_balance_equation()
-> Result<(), Box<dyn std::error::Error>> {
    use symrs_algebra::RationalFunction;

    let ring = MarkovRing::new(vec![
        [Expr::symbol("u0"), Expr::symbol("w0")],
        [Expr::symbol("u1"), Expr::symbol("w1")],
        [Expr::symbol("u2"), Expr::symbol("w2")],
    ])?;
    let chain = ring.chain();
    let law = chain.stationary_distribution()?;
    let q = chain.generator()?;
    let normalization = Expr::add(law.iter().cloned()) - 1;
    assert!(RationalFunction::from_expr_algebraic(&normalization)?.is_zero());
    for i in 0..chain.states() {
        let terms = law
            .iter()
            .enumerate()
            .map(|(j, p)| q.entry(j, i).map(|rate| p * rate))
            .collect::<Result<Vec<_>, _>>()?;
        assert!(RationalFunction::from_expr_algebraic(&Expr::add(terms))?.is_zero());
    }
    Ok(())
}

#[test]
fn boundary_validation_and_single_state() -> Result<(), MarkovError> {
    assert!(matches!(chain(0, &[]), Err(MarkovError::EmptyChain)));
    assert!(matches!(
        chain(2, &[(0, 2, 1, 1)]),
        Err(MarkovError::InvalidState { .. })
    ));
    assert!(matches!(
        chain(2, &[(0, 0, 1, 1)]),
        Err(MarkovError::SelfJump)
    ));
    assert!(matches!(
        chain(2, &[(0, 1, 0, 0)]),
        Err(MarkovError::EmptyChannel)
    ));
    assert!(matches!(
        chain(2, &[(0, 1, 1, -1)]),
        Err(MarkovError::NegativeRate)
    ));
    assert!(matches!(
        chain(2, &[(0, 1, 1, 0)]),
        Err(MarkovError::Reducible)
    ));
    let chain = chain(1, &[])?;
    assert!(chain.cycle_basis().is_empty());
    assert_eq!(chain.detailed_balance(), DetailedBalance::Satisfied);
    assert_eq!(chain.stationary_distribution()?, [int(1)]);
    assert_eq!(chain.stationary_entropy_production()?.total(), &int(0));
    assert!(matches!(
        chain.entropy_production(&[int(2)]),
        Err(MarkovError::UnnormalizedProbabilities)
    ));
    assert!(matches!(
        chain.entropy_production(&[int(0)]),
        Err(MarkovError::NonPositiveProbability { .. })
    ));
    Ok(())
}

#[test]
fn symbolic_rates_carry_guards_without_guessing_detailed_balance() -> Result<(), MarkovError> {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let single = JumpChannel::new(0, 1, a.clone(), b.clone())?;
    let opposite_rates = JumpChannel::new(1, 0, b.clone(), a.clone())?;
    let balanced = MarkovChain::new(2, vec![single.clone(), opposite_rates])?;
    assert_eq!(balanced.detailed_balance(), DetailedBalance::Satisfied);
    let condition = |rate| DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [rate]);
    let law = balanced.stationary_distribution()?;
    assert!(law[0].domain_conditions().contains(&condition(a.clone())));
    assert!(law[1].domain_conditions().contains(&condition(b)));
    let other = JumpChannel::new(1, 0, a, Expr::integer(1))?;
    let chain = MarkovChain::new(2, vec![single, other])?;
    assert_eq!(chain.detailed_balance(), DetailedBalance::Undetermined);
    let p = Expr::symbol("p");
    let q = Expr::symbol("q");
    let entropy = chain.entropy_production(&[p.clone(), q.clone()])?;
    for name in [
        REAL_POSITIVE_DOMAIN_PREDICATE,
        NORMALIZED_PROBABILITIES_DOMAIN_PREDICATE,
    ] {
        assert!(entropy.total().domain_conditions().iter().any(|c| matches!(c, DomainCondition::Predicate { name: found, .. } if found.as_ref() == name)));
    }
    Ok(())
}

#[test]
fn cycle_currents_reconstruct_each_stationary_channel_flow() -> Result<(), MarkovError> {
    let chain = chain(
        5,
        &[
            (0, 1, 2, 1),
            (2, 0, 5, 3),
            (2, 3, 7, 2),
            (3, 4, 3, 2),
            (1, 4, 2, 3),
            (3, 1, 4, 1),
            (0, 1, 2, 2),
            (3, 4, 1, 4),
        ],
    )?;
    let law = chain.stationary_distribution()?;
    assert_stationarity(&chain, &law)?;
    let terms = chain.schnakenberg()?;
    assert_eq!(terms.len(), chain.channels().len() + 1 - chain.states());
    let mut reconstructed = vec![int(0); chain.channels().len()];
    for term in &terms {
        let mut vertices = Vec::new();
        let mut ratio = int(1);
        for step in term.cycle().steps() {
            let channel = &chain.channels()[step.channel()];
            let (mut from, mut to) = channel.endpoints();
            let (mut forward, mut reverse) = channel.rates();
            let direction = if step.is_forward() {
                1
            } else {
                std::mem::swap(&mut from, &mut to);
                std::mem::swap(&mut forward, &mut reverse);
                -1
            };
            if let Some(&vertex) = vertices.last() {
                assert_eq!(vertex, from);
            } else {
                vertices.push(from);
            }
            vertices.push(to);
            ratio *= forward.div(reverse)?;
            reconstructed[step.channel()] =
                &reconstructed[step.channel()] + direction * term.current();
        }
        assert_eq!(vertices.first(), vertices.last());
        assert_eq!(term.affinity(), &log_positive(ratio));
    }
    for (edge, current) in chain.channels().iter().zip(reconstructed) {
        let (from, to) = edge.endpoints();
        let (forward, reverse) = edge.rates();
        assert_eq!(&law[from] * forward - &law[to] * reverse, current);
    }
    Ok(())
}

#[test]
fn stationary_parallel_cycle_has_positive_entropy_despite_aggregate_balance()
-> Result<(), MarkovError> {
    let ring = ring(&[(3, 1), (2, 1)])?;
    let network = ring.chain();
    let law = network.stationary_distribution()?;
    assert_eq!(law, [rational(3, 7), rational(4, 7)]);
    let generator = network.generator()?;
    assert_eq!(
        &law[0] * generator.entry(0, 1)?,
        &law[1] * generator.entry(1, 0)?
    );
    assert_eq!(network.detailed_balance(), DetailedBalance::Violated);
    let entropy = network.stationary_entropy_production()?;
    let expected = rational(5, 7) * Expr::apply("log", [int(6)]);
    assert_eq!(entropy.total(), &expected);
    assert_eq!(entropy.medium(), &expected);
    assert_eq!(entropy.adiabatic(), &expected);
    assert_eq!(entropy.nonadiabatic(), &int(0));
    assert_eq!(entropy.system(), &int(0));
    Ok(())
}

#[test]
fn relaxation_entropy_has_no_housekeeping_component() -> Result<(), MarkovError> {
    let chain = chain(2, &[(0, 1, 2, 1)])?;
    let entropy = chain.entropy_production(&[rational(1, 2), rational(1, 2)])?;
    let expected = rational(1, 2) * Expr::apply("log", [int(2)]);
    assert_eq!(entropy.total(), &expected);
    assert_eq!(entropy.medium(), &expected);
    assert_eq!(entropy.nonadiabatic(), &expected);
    assert_eq!(entropy.adiabatic(), &int(0));
    assert_eq!(entropy.system(), &int(0));
    Ok(())
}

#[test]
fn general_tilt_handles_jump_and_sojourn_weights_without_tilting_escape() -> Result<(), MarkovError>
{
    let ring = ring(&[(3, 1), (2, 1)])?;
    let chain = ring.chain();
    let z = Expr::symbol("z");
    let increments = [[int(1), int(2)], [int(-1), int(0)]];
    let sojourn = [int(0), int(5)];
    let tilted = chain.tilted_generator(&z, &increments, Some(&sojourn))?;
    assert_eq!(tilted.entry(0, 1)?, 3 * Expr::apply("exp", [z.clone()]) + 1);
    assert_eq!(
        tilted.entry(1, 0)?,
        Expr::apply("exp", [2 * &z]) + 2 * Expr::apply("exp", [-&z])
    );
    assert_eq!(tilted.entry(0, 0)?, int(-4));
    assert_eq!(tilted.entry(1, 1)?, 5 * z - 3);
    assert_eq!(
        chain.tilted_generator(&int(0), &increments, Some(&sojourn))?,
        chain.generator()?
    );
    assert!(matches!(
        chain.tilted_generator(&int(0), &[], None),
        Err(MarkovError::WrongLength { .. })
    ));
    Ok(())
}

#[test]
fn tilted_ring_polynomial_matches_an_independent_determinant_and_gc_reflection()
-> Result<(), MarkovError> {
    for ring in [ring(&[(3, 1), (2, 4)])?, ring(&[(2, 3), (5, 7), (11, 13)])?] {
        let n = ring.chain().states();
        let x = rational(2, 3);
        let reflected = ring.reflected_fugacity(&x)?;
        let coefficients = ring.characteristic_polynomial(&x)?;
        assert_eq!(coefficients, ring.characteristic_polynomial(&reflected)?);
        assert_eq!(
            ring.scgf_at_fugacity(&x)?,
            ring.scgf_at_fugacity(&reflected)?
        );
        let mut matrix = vec![vec![int(0); n]; n];
        for (index, edge) in ring.chain().channels().iter().enumerate() {
            let (from, to) = edge.endpoints();
            let (u, w) = edge.rates();
            let (u_tilted, w_tilted) = if index == 0 {
                (u * &x, w.div(&x)?)
            } else {
                (u.clone(), w.clone())
            };
            matrix[from][to] = &matrix[from][to] - u_tilted;
            matrix[to][from] = &matrix[to][from] - w_tilted;
            matrix[from][from] = &matrix[from][from] + u;
            matrix[to][to] = &matrix[to][to] + w;
        }
        for shifted in 0..=n {
            let z = Expr::integer(shifted);
            let eval = coefficients
                .iter()
                .rev()
                .fold(int(0), |sum, term| sum * &z + term);
            let mut shifted_matrix = matrix.clone();
            for (i, row) in shifted_matrix.iter_mut().enumerate() {
                row[i] = &row[i] + &z;
            }
            assert_eq!(determinant(&shifted_matrix), eval);
        }
    }
    Ok(())
}

#[test]
fn exact_scgf_and_rate_match_uniform_ring_oracle_for_both_sizes() -> Result<(), MarkovError> {
    for n in [2, 3] {
        let ring = ring(&vec![(3, 1); n as usize])?;
        let x = Expr::pow(int(2), n)?;
        let ell = rational(5, 2);
        assert_spectral_value(&ring.scgf_at_fugacity(&x)?, &ell)?;
        let j = rational(11, 2 * n);
        let plus = ring.legendre_rate(&j)?;
        let minus = ring.legendre_rate(&(-&j))?;
        assert_spectral_value(plus.saddle_scgf(), &ell)?;
        assert_eq!(plus.saddle_scgf(), minus.saddle_scgf());
        assert_eq!(plus.fugacity_expression(&ell)?, x);
        let x_minus = ring.reflected_fugacity(&x)?;
        assert_eq!(minus.fugacity_expression(&ell)?, x_minus);
        let positive_rate = &j * Expr::apply("log", [x]) - &ell;
        assert_eq!(plus.rate_expression(&ell)?, positive_rate);
        assert_eq!(
            minus.rate_expression(&ell)?,
            -&j * Expr::apply("log", [x_minus]) - &ell
        );
        let typical = ring.legendre_rate(&rational(2, n))?;
        assert_spectral_value(typical.saddle_scgf(), &int(0))?;
        assert_eq!(typical.fugacity_expression(&int(0))?, int(1));
        assert_eq!(typical.rate_expression(&int(0))?, int(0));
        if n == 2 {
            assert_eq!(plus.closed_form()?, Some(positive_rate));
        } else {
            assert_eq!(plus.closed_form()?, None);
        }
    }
    Ok(())
}

fn assert_spectral_value(value: &RingSpectralValue, expected: &Expr) -> Result<(), MarkovError> {
    match value {
        RingSpectralValue::ClosedForm(expr) => assert_eq!(expr, expected),
        RingSpectralValue::LargestRealRoot(root) => {
            let isolated = root.isolate()?;
            isolated.verify_certificate()?;
            let expected = symrs::math::solving::real_algebraic::RealAlgebraic::from_rational(
                expected.as_rational().expect("rational fixture").clone(),
            )?;
            assert!(isolated.equals(&expected)?);
        }
    }
    Ok(())
}

fn assert_stationarity(chain: &MarkovChain, law: &[Expr]) -> Result<(), MarkovError> {
    let q = chain.generator()?;
    assert_eq!(Expr::add(law.iter().cloned()), int(1));
    for i in 0..chain.states() {
        let row: Vec<_> = (0..chain.states())
            .map(|j| q.entry(i, j))
            .collect::<Result<_, _>>()?;
        let column: Vec<_> = (0..chain.states())
            .map(|j| q.entry(j, i))
            .collect::<Result<_, _>>()?;
        assert_eq!(Expr::add(row), int(0));
        assert_eq!(
            Expr::add(law.iter().zip(column).map(|(p, q)| p * q)),
            int(0)
        );
    }
    Ok(())
}

fn determinant(m: &[Vec<Expr>]) -> Expr {
    if m.len() == 2 {
        return &m[0][0] * &m[1][1] - &m[0][1] * &m[1][0];
    }
    Expr::add((0..3).map(|j| {
        let k = (j + 1) % 3;
        let l = (j + 2) % 3;
        &m[0][j] * (&m[1][k] * &m[2][l] - &m[1][l] * &m[2][k])
    }))
}

fn int(value: i64) -> Expr {
    Expr::integer(value)
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero fixture denominator")
}

fn chain(states: usize, channels: &[(usize, usize, i64, i64)]) -> Result<MarkovChain, MarkovError> {
    let channels = channels
        .iter()
        .map(|&(from, to, u, w)| JumpChannel::new(from, to, int(u), int(w)))
        .collect::<Result<_, _>>()?;
    MarkovChain::new(states, channels)
}

fn ring(rates: &[(i64, i64)]) -> Result<MarkovRing, MarkovError> {
    MarkovRing::new(rates.iter().map(|&(u, w)| [int(u), int(w)]).collect())
}
