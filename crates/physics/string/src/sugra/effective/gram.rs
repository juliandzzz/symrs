use num_rational::BigRational;
use symrs_core::Expr;

/// Four-gluon factor `t8(F₁,F₂,F₃,F₄)`, as a polynomial in scalar products.
/// Each input is `(k,e)` with `F = k∧e` (no Fourier `i`). The callback must
/// implement a symmetric bilinear dot product in the desired signature; it may
/// supply formal symbols or impose momentum conservation and on-shell conditions.
/// For coordinate basis covectors `(dxᵃ,dxᵇ)` on all four legs, divide the result
/// by `2⁴` to obtain the individual contravariant `t8` tensor component.
pub fn t8_gluon_kinematic<V>(fields: [(&V, &V); 4], dot: impl Fn(&V, &V) -> Expr) -> Expr {
    gram_contraction(&fields.map(|(k, e)| [k, e]), &dot)
}

/// Four-graviton `t8 t8 R⁴` for modes `(k,e,f)` with `h = (e⊗f + f⊗e)/2`.
/// Uses the same Fourier and linearized-curvature convention as `linearized_riemann`;
/// no Fourier phase, gravitational coupling or action coefficient is included.
pub fn t8_graviton_kinematic<V>(modes: [(&V, &V, &V); 4], dot: impl Fn(&V, &V) -> Expr) -> Expr {
    // Each R is 1/4 [(k∧e)⊗(k∧f) + (k∧f)⊗(k∧e)]. The simultaneous
    // exchange of the two t8 factors pairs complementary choices.
    let terms = (0..8).map(|flips| {
        let fields = |other: bool| {
            std::array::from_fn(|i| {
                let (k, e, f) = modes[i];
                [
                    k,
                    if ((flips >> i) & 1 == 1) ^ other {
                        f
                    } else {
                        e
                    },
                ]
            })
        };
        gram_contraction(&fields(false), &dot) * gram_contraction(&fields(true), &dot)
    });
    Expr::from_normalized_rational(BigRational::new(1.into(), 128.into())) * Expr::add(terms)
}

fn gram_contraction<V>(fields: &[[&V; 2]; 4], dot: &impl Fn(&V, &V) -> Expr) -> Expr {
    let gram: [[Expr; 8]; 8] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let (a, b) = (i.min(j), i.max(j));
            dot(fields[a / 2][a % 2], fields[b / 2][b % 2])
        })
    });
    let four = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 2, 3, 1]].map(|cycle| trace_cycle(&gram, cycle));
    let pairs = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]]
        .map(|[a, b, c, d]| trace_cycle(&gram, [a, b]) * trace_cycle(&gram, [c, d]));
    Expr::integer(8) * Expr::add(four) - Expr::integer(2) * Expr::add(pairs)
}

fn trace_cycle<const N: usize>(gram: &[[Expr; 8]; 8], cycle: [usize; N]) -> Expr {
    Expr::add((0_u32..(1 << N)).map(|orientation| {
        let slot = |i: usize| ((orientation >> i) & 1) as usize;
        let edges = (0..N).map(|i| {
            let j = (i + 1) % N;
            gram[2 * cycle[i] + (slot(i) ^ 1)][2 * cycle[j] + slot(j)].clone()
        });
        let trace = Expr::mul(edges);
        if orientation.count_ones().is_multiple_of(2) {
            trace
        } else {
            -trace
        }
    }))
}
