//! Momentum-space certificates and raw no-raising IBP relations.

use symrs_algebra::{RationalFunction, SparseMatrixError, SparseMatrixResource, Symbol};
use symrs_hep::ibp::{
    IbpPolynomial, IbpSystem, IbpSyzygy, IntegralFamily, Propagator, ScalarProduct, SeedBounds,
    SyzygyError, SyzygyIbpGenerator,
};

use super::fixtures::{assert_rational_eq, rational, sub};

#[test]
fn finds_a_nontrivial_tangent_rotation_on_the_mass_shell() {
    let (family, mass, _) = tadpole_with_external_momentum(false);
    let zero_degree = SyzygyIbpGenerator::new(&family, 0b01, 0).unwrap();
    assert!(zero_degree.vector_fields().is_empty());

    let generator = SyzygyIbpGenerator::new(&family, 0b01, 1).unwrap();
    assert_eq!(generator.vector_fields().len(), 3);
    let [x, t] = [variable("z_tadpole"), variable("z_isp")];
    let loop_squared = x.add(&mass).unwrap();
    for field in generator.vector_fields() {
        let [a, b] = coefficients(field, &[&x, &t]);
        let derivative = a
            .mul(&loop_squared)
            .unwrap()
            .add(&b.mul(&t).unwrap())
            .unwrap();
        let cofactor = evaluate(field.cofactor(0).unwrap(), &[&x, &t]);
        assert_rational_eq(
            &rational(2, 1).mul(&derivative).unwrap(),
            &x.mul(&cofactor).unwrap(),
            "v·∂(l² - m²) = f(l² - m²)",
        );
        assert!(field.cofactor(1).is_none());
    }
    assert!(
        generator.vector_fields().iter().any(|field| {
            field.cofactor(0).unwrap().is_empty()
                && field
                    .coefficients()
                    .filter(|(_, poly)| poly.keys().any(|powers| powers[0] == 0))
                    .count()
                    == 2
        }),
        "a tangent vector must survive on D_0 = 0 without a factor of D_0"
    );
}

#[test]
fn protects_a_dependent_propagator_but_can_raise_an_unselected_one() {
    let (family, mass, s) = tadpole_with_external_momentum(true);
    let generator = SyzygyIbpGenerator::new(&family, 0b100, 1).unwrap();
    let [x, t] = [variable("z_tadpole"), variable("z_isp")];
    let l_dot_shift = sub(&x.add(&mass).unwrap(), &t);
    let p_dot_shift = sub(&t, &s);
    let dependent = sub(&x.add(&s).unwrap(), &rational(2, 1).mul(&t).unwrap());
    for field in generator.vector_fields() {
        let [a, b] = coefficients(field, &[&x, &t]);
        let derivative = a
            .mul(&l_dot_shift)
            .unwrap()
            .add(&b.mul(&p_dot_shift).unwrap())
            .unwrap();
        let cofactor = evaluate(field.cofactor(2).unwrap(), &[&x, &t]);
        assert_rational_eq(
            &rational(2, 1).mul(&derivative).unwrap(),
            &dependent.mul(&cofactor).unwrap(),
            "v·∂((l - p)² - m²) = f((l - p)² - m²)",
        );
        assert!(field.cofactor(0).is_none());
    }

    let seed = family.integral(&[1, 0, 2]).unwrap();
    let rows = generator.identities(&seed).unwrap();
    assert!(
        rows.iter()
            .flat_map(|row| row.keys())
            .all(|id| id.powers()[2] <= 2)
    );
    assert!(
        rows.iter()
            .flat_map(|row| row.keys())
            .any(|id| id.powers()[0] == 2)
    );
}

#[test]
fn raw_relations_preserve_line_labels_even_with_a_declared_swap() {
    let s = variable("s");
    let one = RationalFunction::one();
    let family = IntegralFamily::builder(1, vec![vec![s]])
        .base_propagator(Propagator::massless(
            vec![one.clone()],
            vec![RationalFunction::zero()],
        ))
        .base_propagator(Propagator::massless(vec![one.clone()], vec![one.neg()]))
        .symmetry(vec![1, 0])
        .build()
        .unwrap();
    let seed = family.integral(&[3, 1]).unwrap();
    assert_ne!(family.canonical(&seed), seed);
    let generator = SyzygyIbpGenerator::new(&family, 0b10, 1).unwrap();
    let rows = generator.identities(&seed).unwrap();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .flat_map(|row| row.keys())
            .all(|id| id.powers()[1] <= 1)
    );
    assert!(
        rows.iter()
            .flat_map(|row| row.keys())
            .any(|id| family.canonical(id).powers()[1] > 1)
    );
}

#[test]
fn certifies_simultaneous_tangency_in_two_loop_momentum_coordinates() {
    let mass = variable("m2");
    let one = RationalFunction::one();
    let zero = RationalFunction::zero();
    let family = IntegralFamily::builder(2, vec![])
        .base_propagator(Propagator::new(
            vec![one.clone(), zero.clone()],
            vec![],
            mass.clone(),
        ))
        .base_propagator(Propagator::new(vec![zero, one], vec![], mass.clone()))
        .base_scalar_product(ScalarProduct::loop_loop(0, 1))
        .build()
        .unwrap();
    let [x, y, t] = [
        variable("z_first"),
        variable("z_second"),
        variable("z_mixed"),
    ];
    let coords = [&x, &y, &t];
    let generator = SyzygyIbpGenerator::new(&family, 0b011, 1).unwrap();
    assert!(!generator.vector_fields().is_empty());
    for field in generator.vector_fields() {
        let [a, b, c, d] = coefficients(field, &coords);
        let first = a
            .mul(&x.add(&mass).unwrap())
            .unwrap()
            .add(&b.mul(&t).unwrap())
            .unwrap();
        let second = c
            .mul(&t)
            .unwrap()
            .add(&d.mul(&y.add(&mass).unwrap()).unwrap())
            .unwrap();
        for (line, derivative) in [first, second].iter().enumerate() {
            let cofactor = evaluate(field.cofactor(line).unwrap(), &coords);
            assert_rational_eq(
                &rational(2, 1).mul(derivative).unwrap(),
                &coords[line].mul(&cofactor).unwrap(),
                "v·∂(l_i² - m²) = f_i(l_i² - m²)",
            );
        }
    }
    let seed = family.integral(&[2, 3, -1]).unwrap();
    let rows = generator.identities(&seed).unwrap();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .flat_map(|row| row.keys())
            .all(|id| id.power(0) <= 2 && id.power(1) <= 3)
    );
}

#[test]
fn syzygy_relations_reduce_a_massive_dot_and_an_odd_numerator() {
    let (family, mass, _) = tadpole_with_external_momentum(false);
    let generator = SyzygyIbpGenerator::new(&family, 0b01, 1).unwrap();
    let master = family.integral(&[1, 0]).unwrap();
    let dotted = family.integral(&[2, 0]).unwrap();
    let odd = family.integral(&[2, -1]).unwrap();
    let targets = [dotted.clone(), odd.clone()];
    let system = IbpSystem::generate_syzygy(
        &generator,
        &targets,
        SeedBounds::new(2, 1).with_max_seeds(100),
    )
    .unwrap();
    let result = system.reduce_direct(&targets).unwrap();
    let dimension = RationalFunction::variable(family.dimension());
    let expected = sub(&dimension, &rational(2, 1))
        .div(&rational(2, 1).mul(&mass).unwrap())
        .unwrap();
    assert!(result.stats.certified);
    assert_eq!(result.masters.as_slice(), std::slice::from_ref(&master));
    assert_rational_eq(
        &result.solutions[&dotted][&master],
        &expected,
        "tadpole dot",
    );
    assert!(
        result.solutions[&odd].is_empty(),
        "an odd l·p numerator integrates to zero"
    );
}

#[test]
fn rejects_invalid_protection_and_unreasonably_large_ansatzes() {
    let (family, _, _) = tadpole_with_external_momentum(false);
    for mask in [0b10, 0b100] {
        assert!(
            matches!(SyzygyIbpGenerator::new(&family, mask, 1), Err(SyzygyError::InvalidMask(found)) if found == mask)
        );
    }
    assert!(matches!(
        SyzygyIbpGenerator::new(&family, 0b01, u32::MAX),
        Err(SyzygyError::Sparse(SparseMatrixError::ResourceLimit {
            resource: SparseMatrixResource::Columns,
            ..
        }))
    ));
}

fn tadpole_with_external_momentum(
    dependent: bool,
) -> (IntegralFamily, RationalFunction, RationalFunction) {
    let mass = variable("m2");
    let s = variable("s");
    let one = RationalFunction::one();
    let mut builder = IntegralFamily::builder(1, vec![vec![s.clone()]])
        .base_propagator(Propagator::new(
            vec![one.clone()],
            vec![RationalFunction::zero()],
            mass.clone(),
        ))
        .base_scalar_product(ScalarProduct::loop_external(0, 0));
    if dependent {
        builder = builder.propagator(Propagator::new(
            vec![one.clone()],
            vec![one.neg()],
            mass.clone(),
        ));
    }
    (builder.build().unwrap(), mass, s)
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}

fn coefficients<const N: usize>(
    field: &IbpSyzygy,
    coords: &[&RationalFunction],
) -> [RationalFunction; N] {
    let mut result = std::array::from_fn(|_| RationalFunction::zero());
    for (direction, poly) in field.coefficients() {
        result[direction] = evaluate(poly, coords);
    }
    result
}

fn evaluate(poly: &IbpPolynomial, coords: &[&RationalFunction]) -> RationalFunction {
    let mut result = RationalFunction::zero();
    for (powers, coefficient) in poly {
        let mut term = coefficient.clone();
        for (&power, coord) in powers.iter().zip(coords) {
            term = term.mul(&coord.pow(power).unwrap()).unwrap();
        }
        result = result.add(&term).unwrap();
    }
    result
}
