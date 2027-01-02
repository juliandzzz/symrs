//! Matches the exactly supported UFO tensor/phase conventions to the tree amplitude rules.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::Expr;

use super::super::{ColorRepresentation as Color, InteractionVertex, Particle, Spin, Statistics};
use super::declarations::Declarations;
use super::expressions::{
    Coefficient, Phase, atom, coefficient, component, negative, subtract, tensor,
};
use super::syntax::formula;
use super::{UfoImportError, UfoImportReport, UfoUnsupportedVertex, UfoVertex};

pub(super) fn lower(
    declarations: &Declarations,
) -> Result<(Vec<InteractionVertex>, UfoImportReport), UfoImportError> {
    let parameter_names = declarations
        .parameters
        .data
        .values()
        .map(|p| (p.name.as_str(), p.kind))
        .collect();
    for (_, site, parameter) in declarations.parameters.iter() {
        coefficient(site, &formula(site, &parameter.value)?, &parameter_names)?;
    }
    let coefficients = declarations
        .couplings
        .iter()
        .map(|(binding, site, entry)| {
            Ok((
                binding,
                coefficient(site, &formula(site, &entry.value)?, &parameter_names)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, UfoImportError>>()?;
    let tensors = declarations
        .lorentz
        .iter()
        .map(|(binding, site, entry)| {
            Ok((binding, tensor(site, &formula(site, &entry.structure)?)?))
        })
        .collect::<Result<BTreeMap<_, _>, UfoImportError>>()?;
    let mut report = UfoImportReport::default();
    let rules = declarations
        .vertices
        .iter()
        .map(|(_, site, vertex)| {
            let colors = vertex
                .color
                .iter()
                .map(|color| tensor(site, &formula(site, color)?))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(lower_vertex(
                vertex,
                &declarations.particles.fields,
                &tensors,
                &colors,
                &coefficients,
                &mut report,
            ))
        })
        .collect::<Result<Vec<_>, UfoImportError>>()?;
    Ok((rules, report))
}

fn lower_vertex(
    vertex: &UfoVertex,
    fields: &BTreeMap<String, Particle>,
    lorentz: &BTreeMap<&str, Expr>,
    colors: &[Expr],
    coefficients: &BTreeMap<&str, Option<Coefficient>>,
    report: &mut UfoImportReport,
) -> InteractionVertex {
    let legs: Vec<_> = vertex
        .particles
        .iter()
        .map(|binding| &fields[binding])
        .collect();
    let tensors = vertex
        .lorentz
        .iter()
        .map(|binding| &lorentz[binding.as_str()])
        .collect::<Vec<_>>();
    let terms = vertex
        .couplings
        .iter()
        .map(|(&(c, l), binding)| {
            (
                &colors[c],
                tensors[l],
                coefficients[binding.as_str()].as_ref(),
            )
        })
        .collect::<Vec<_>>();
    let supported = lower_terms(&legs, &terms);
    let (lorentz_factor, color_factor, coupling) = match supported {
        Ok((lorentz, color, value)) => (head(lorentz), head(color), value),
        Err(reason) => {
            report.unsupported.push(UfoUnsupportedVertex {
                vertex: vertex.name.clone(),
                reason: reason.into(),
            });
            // Keep the topology; an unfamiliar head makes amplitude assembly fail closed.
            (
                Expr::apply("unsupported_ufo_vertex", [Expr::symbol(&vertex.name)]),
                Expr::integer(1),
                Expr::integer(1),
            )
        }
    };
    InteractionVertex {
        particles: legs.iter().map(|field| field.name.clone()).collect(),
        coupling,
        lorentz_factor,
        color_factor,
    }
}

fn lower_terms(
    legs: &[&Particle],
    terms: &[(&Expr, &Expr, Option<&Coefficient>)],
) -> Result<(&'static str, &'static str, Expr), &'static str> {
    let is_gluon =
        |p: &&Particle| p.spin == Spin::Vector && p.color == Color::Adjoint && p.mass.is_zero();
    if legs.iter().all(is_gluon) {
        return lower_gluons(legs.len(), terms);
    }
    let [first, rest @ ..] = terms else {
        unreachable!("coupling map is nonempty")
    };
    // Only terms with identical color and Lorentz tensors may share one separable rule.
    let (color, lorentz, _) = *first;
    if rest.iter().any(|&(c, l, _)| c != color || l != lorentz) {
        return Err("nonseparable color/Lorentz coupling matrix");
    }
    let slots = |predicate: fn(&Particle) -> bool| {
        legs.iter()
            .enumerate()
            .filter_map(|(i, p)| predicate(p).then_some((i + 1) as i32))
            .collect::<Vec<_>>()
    };
    let vectors = slots(|p| p.spin == Spin::Vector);
    let spinors = slots(|p| p.spin == Spin::Fermion);
    let colored = slots(|p| p.color != Color::Singlet);
    let (lorentz_head, color_head) = if let ([v], [a, b]) = (vectors.as_slice(), spinors.as_slice())
    {
        if legs.len() != 3 {
            return Err("nonminimal fermion-vector tensor");
        }
        let (p, anti) = match (
            legs[*a as usize - 1].pdg.signum(),
            legs[*b as usize - 1].pdg.signum(),
        ) {
            (1, -1) => (*a, *b),
            (-1, 1) => (*b, *a),
            _ => return Err("ambiguous fermion flow in the UFO tensor"),
        };
        let lorentz_head = if *lorentz == atom("Gamma", [*v, p, anti]) {
            "gamma"
        } else if *lorentz == Expr::mul([atom("Gamma", [*v, p, -1]), atom("ProjM", [-1, anti])]) {
            "gamma_left"
        } else {
            return Err("unsupported fermion-vector Lorentz tensor");
        };
        let color_head = if colored.is_empty() && *color == Expr::integer(1) {
            "1"
        } else if legs[p as usize - 1].color == Color::Fundamental
            && legs[anti as usize - 1].color == Color::AntiFundamental
        {
            match legs[*v as usize - 1].color {
                Color::Singlet if *color == atom("Identity", [p, anti]) => "color_delta",
                Color::Adjoint if lorentz_head == "gamma" && *color == atom("T", [*v, p, anti]) => {
                    "generator"
                }
                _ => return Err("unsupported fermion-vector color tensor"),
            }
        } else {
            return Err("unsupported fermion-vector color tensor");
        };
        (lorentz_head, color_head)
    } else if legs.iter().all(|p| p.statistics == Statistics::Boson)
        && colored.is_empty()
        && *color == Expr::integer(1)
    {
        match vectors.as_slice() {
            [] if *lorentz == Expr::integer(1) => ("1", "1"),
            [a, b] if *lorentz == atom("Metric", [*a, *b]) => ("metric", "1"),
            _ => return Err("unsupported bosonic Lorentz tensor"),
        }
    } else {
        return Err("unsupported color/Lorentz tensor");
    };
    let coefficients = terms
        .iter()
        .map(|&(_, _, coeff)| component(coeff, Phase::Imaginary))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((lorentz_head, color_head, Expr::add(coefficients)))
}

fn lower_gluons(
    valence: usize,
    terms: &[(&Expr, &Expr, Option<&Coefficient>)],
) -> Result<(&'static str, &'static str, Expr), &'static str> {
    match (valence, terms) {
        (3, [(color, lorentz, value)]) => {
            let color_sign = tensor_sign(color, &atom("f", [1, 2, 3]))
                .ok_or("unsupported cubic gluon color tensor")?;
            let kinetic = Expr::add([(1, 2, 3), (2, 3, 1), (3, 1, 2)].into_iter().map(
                |(a, b, c)| {
                    Expr::mul([
                        atom("Metric", [a, b]),
                        subtract(atom("P", [c, a]), atom("P", [c, b])),
                    ])
                },
            ));
            // Expr does not distribute products over sums. Match the expanded UFO polynomial.
            let kinetic = expand_tensor_sum(kinetic);
            let lorentz_sign =
                tensor_sign(lorentz, &kinetic).ok_or("unsupported cubic gluon Lorentz tensor")?;
            let coefficient = component(*value, Phase::Real)?;
            Ok((
                "vector3",
                "structure_constant",
                Expr::mul([Expr::integer(color_sign * lorentz_sign), coefficient]),
            ))
        }
        (4, [_, _, _]) => {
            let mut coefficient = None;
            let mut used = BTreeSet::new();
            for [a, b, c, d] in [[1, 2, 3, 4], [1, 3, 2, 4], [1, 4, 2, 3]] {
                let color = Expr::mul([atom("f", [a, b, -1]), atom("f", [c, d, -1])]);
                let lorentz = subtract(
                    Expr::mul([atom("Metric", [a, d]), atom("Metric", [b, c])]),
                    Expr::mul([atom("Metric", [a, c]), atom("Metric", [b, d])]),
                );
                let Some((index, sign, term)) =
                    terms.iter().enumerate().find_map(|(i, &(c, l, term))| {
                        Some((i, tensor_sign(c, &color)? * tensor_sign(l, &lorentz)?, term))
                    })
                else {
                    return Err("unsupported correlated quartic gluon tensors");
                };
                let value = Expr::mul([Expr::integer(sign), component(term, Phase::Imaginary)?]);
                if !used.insert(index)
                    || coefficient
                        .as_ref()
                        .is_some_and(|existing| existing != &value)
                {
                    return Err("inconsistent correlated quartic gluon couplings");
                }
                coefficient = Some(value);
            }
            Ok((
                "yang_mills4",
                "yang_mills4_color",
                coefficient.expect("three terms"),
            ))
        }
        _ => Err("unsupported gluon vertex valence or coupling matrix"),
    }
}

fn tensor_sign(value: &Expr, expected: &Expr) -> Option<i32> {
    if value == expected {
        Some(1)
    } else if *value == expand_tensor_sum(negative(expected.clone())) {
        Some(-1)
    } else {
        None
    }
}

fn head(name: &str) -> Expr {
    if name == "1" {
        Expr::integer(1)
    } else {
        Expr::symbol(name)
    }
}

fn expand_tensor_sum(expr: Expr) -> Expr {
    // Only used on the fixed, small reference tensors, never on untrusted input.
    symrs_core::expand(&expr).expect("fixed reference tensor polynomial")
}
