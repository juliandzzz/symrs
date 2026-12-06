use super::exact::Exact;
use super::geometry::{CubicElement, Quaternion};

#[derive(Clone, Debug)]
pub(super) struct Irrep {
    pub(super) name: &'static str,
    pub(super) dimension: u8,
    pub(super) values: Vec<Exact>,
}

impl Irrep {
    fn new(name: &'static str, dimension: u8, values: impl Iterator<Item = Exact>) -> Self {
        Self {
            name,
            dimension,
            values: values.collect(),
        }
    }
}

pub(super) fn characters(
    elements: &[CubicElement],
    rest: bool,
    double: bool,
) -> (&'static str, Vec<Irrep>) {
    if rest {
        return (
            if double { "O_h^D" } else { "O_h" },
            octahedral(elements, double),
        );
    }
    let proper_order = elements.iter().filter(|e| !e.inverted).count() / if double { 2 } else { 1 };
    match proper_order {
        4 => (
            if double { "Dic4" } else { "D4" },
            dicyclic(elements, 4, double),
        ),
        3 => (
            if double { "Dic3" } else { "D3" },
            dicyclic(elements, 3, double),
        ),
        2 => (
            if double { "Dic2" } else { "D2" },
            dicyclic(elements, 2, double),
        ),
        1 => {
            let mirror = elements.iter().any(|e| e.inverted);
            let name = match elements.len() {
                1 => "C1",
                2 => "C2",
                4 => "C4",
                _ => unreachable!("cyclic stabilizer"),
            };
            (name, cyclic(elements, mirror, double))
        }
        _ => unreachable!("cubic momentum stabilizer"),
    }
}

fn octahedral(elements: &[CubicElement], double: bool) -> Vec<Irrep> {
    let labels = [
        ("A1g", "A1u", 1),
        ("A2g", "A2u", 1),
        ("Eg", "Eu", 2),
        ("T1g", "T1u", 3),
        ("T2g", "T2u", 3),
        ("G1g", "G1u", 2),
        ("G2g", "G2u", 2),
        ("Hg", "Hu", 4),
    ];
    let rows = elements
        .iter()
        .copied()
        .map(octahedral_column)
        .collect::<Vec<_>>();
    labels
        .into_iter()
        .take(if double { 8 } else { 5 })
        .enumerate()
        .flat_map(|(i, (g, u, d))| {
            [(g, 1), (u, -1)].map(|(name, parity)| {
                Irrep::new(
                    name,
                    d,
                    rows.iter().zip(elements).map(|(row, element)| {
                        if element.inverted {
                            row[i].scale(parity, 1)
                        } else {
                            row[i].clone()
                        }
                    }),
                )
            })
        })
        .collect()
}

fn octahedral_column(element: CubicElement) -> [Exact; 8] {
    let rotation = element.q.rotation();
    let permutation = rotation.map(|row| {
        row.into_iter()
            .position(|entry| entry != 0)
            .expect("signed permutation")
    });
    let inversions = (0..3)
        .flat_map(|i| (i + 1..3).map(move |j| (i, j)))
        .filter(|&(i, j)| permutation[i] > permutation[j])
        .count();
    // The sign of the S4 permutation of the body diagonals equals the sign of the coordinate-axis permutation.
    let sign = if inversions % 2 == 0 { 1 } else { -1 };
    let fixed_axes = permutation
        .into_iter()
        .enumerate()
        .filter(|&(i, j)| i == j)
        .count() as i8;
    let vector_trace = rotation[0][0] + rotation[1][1] + rotation[2][2];
    let t = element.q.twice_scalar();
    let t_squared = &t * &t;
    [
        Exact::integer(1),
        Exact::integer(sign),
        Exact::integer(fixed_axes - 1),
        Exact::integer(vector_trace),
        Exact::integer(vector_trace * sign),
        t.clone(),
        t.scale(sign, 1),
        &t * &t_squared - t.scale(2, 1),
    ]
}

fn dicyclic(elements: &[CubicElement], n: u8, double: bool) -> Vec<Irrep> {
    // a is a positive-scalar lift of the 2π/n rotation (canonical lift for n=2).
    let a = elements
        .iter()
        .find(|e| !e.inverted && e.q == e.q.canonical() && e.q.twice_scalar() == twice_cos(n, 1))
        .expect("principal-axis rotation")
        .q;
    let x = *elements
        .iter()
        .find(|e| e.inverted)
        .expect("mirror generator");
    let coordinates = dicyclic_coordinates(elements, a, x, n, double);
    let mut result = Vec::new();
    for (name, eigen_a, sign_x) in [
        ("A1", 1_i8, 1_i8),
        ("A2", 1, -1),
        ("B1", -1, 1),
        ("B2", -1, -1),
    ] {
        let spinorial = !n.is_multiple_of(2) && eigen_a == -1;
        if double || !spinorial {
            result.push(Irrep::new(
                name,
                1,
                coordinates.iter().map(|&(k, mirror)| {
                    let sign = eigen_a.pow(k.into());
                    if mirror {
                        Exact::term(if spinorial { 2 } else { 0 }, sign * sign_x, 1)
                    } else {
                        Exact::integer(sign)
                    }
                }),
            ));
        }
    }
    for k in 1..n {
        if double || k % 2 == 0 {
            let name = match (n, k) {
                (2 | 3, 1) => "G",
                (4, 1) => "G1",
                (_, 2) => "E2",
                (4, 3) => "G2",
                _ => unreachable!("dicyclic irrep index"),
            };
            result.push(Irrep::new(
                name,
                2,
                coordinates.iter().map(|&(m, mirror)| {
                    if mirror {
                        Exact::default()
                    } else {
                        twice_cos(n, k * m)
                    }
                }),
            ));
        }
    }
    result
}

fn dicyclic_coordinates(
    elements: &[CubicElement],
    a: Quaternion,
    x: CubicElement,
    n: u8,
    double: bool,
) -> Vec<(u8, bool)> {
    let mut q = Quaternion::IDENTITY;
    let mut powers = Vec::new();
    for k in 0..if double { 2 * n } else { n } {
        let proper = CubicElement { q, inverted: false };
        for element in [proper, proper.multiply(x)] {
            let lift = if double {
                element.q
            } else {
                element.q.canonical()
            };
            powers.push((CubicElement { q: lift, ..element }, k));
        }
        q = q.multiply(a);
    }
    elements
        .iter()
        .map(|element| {
            let (_, k) = powers
                .iter()
                .find(|(e, _)| e == element)
                .expect("generated stabilizer");
            (*k, element.inverted)
        })
        .collect()
}

fn twice_cos(n: u8, k: u8) -> Exact {
    match (n, k % (2 * n)) {
        (2, k) => Exact::integer([2, 0, -2, 0][usize::from(k)]),
        (3, k) => Exact::integer([2, 1, -1, -2, -1, 1][usize::from(k)]),
        (4, 1 | 7) => Exact::term(1, 1, 1),
        (4, 3 | 5) => Exact::term(1, -1, 1),
        (4, k) => Exact::integer([2, 0, 0, 0, -2, 0, 0, 0][usize::from(k)]),
        _ => unreachable!("dicyclic rotation order"),
    }
}

fn cyclic(elements: &[CubicElement], mirror: bool, double: bool) -> Vec<Irrep> {
    let labels: &[(&str, usize)] = match (mirror, double) {
        (true, true) => &[("A1", 0), ("A2", 2), ("F1", 1), ("F2", 3)],
        (true, false) => &[("A1", 0), ("A2", 2)],
        (false, true) => &[("A", 0), ("G", 1)],
        (false, false) => &[("A", 0)],
    };
    let mirror_lift = elements.iter().find(|e| e.inverted).map(|e| e.q);
    labels
        .iter()
        .map(|&(name, k)| {
            Irrep::new(
                name,
                1,
                elements.iter().map(|e| {
                    if mirror {
                        let power = match mirror_lift {
                            Some(q) if e.q == q && e.inverted => 1,
                            Some(_) if e.inverted => 3,
                            _ if e.q == Quaternion::IDENTITY => 0,
                            _ => 2,
                        };
                        let m = (power * k) % 4;
                        Exact::term(
                            if m % 2 == 0 { 0 } else { 2 },
                            if m < 2 { 1 } else { -1 },
                            1,
                        )
                    } else {
                        Exact::integer(if k == 1 && e.q != Quaternion::IDENTITY {
                            -1
                        } else {
                            1
                        })
                    }
                }),
            )
        })
        .collect()
}
