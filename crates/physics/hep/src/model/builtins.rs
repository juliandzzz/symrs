use super::{ColorRepresentation as Color, InteractionVertex, Model, Particle, Spin, Statistics};
use symrs_core::Expr;

impl Model {
    /// One real scalar with a cubic self-interaction.
    pub fn phi3() -> Self {
        Self::from_builtin("phi³", scalar(false))
    }

    /// One real scalar with independent cubic and quartic interactions.
    pub fn phi_3_4() -> Self {
        Self::from_builtin("phi³ + phi⁴", scalar(true))
    }

    /// QED with an electron and a muon, with symbolic masses.
    pub fn qed() -> Self {
        let mut rules = Rules::default();
        rules.photon();
        for (pair, pdg, mass) in [(("e-", "e+"), 11, "m_e"), (("mu-", "mu+"), 13, "m_mu")] {
            rules.charged_fermion(pair, pdg, Color::Singlet, mass, Expr::symbol("e"));
        }
        Self::from_builtin("QED", rules)
    }

    /// Covariant-gauge QCD with one generic quark flavor and an adjoint ghost.
    pub fn qcd() -> Self {
        let mut rules = Rules::default();
        rules.gluon_sector();
        rules.fermion(("q", "q~"), 1, Color::Fundamental, Expr::symbol("m_q"));
        rules.quark_gluon("q", "q~");
        Self::from_builtin("QCD", rules)
    }

    /// The physical-field SM core (unitary electroweak and covariant QCD gauges).
    /// Tensor rule heads encode chiral and non-Abelian structures symbolically.
    pub fn standard_model() -> Self {
        let mut rules = Rules::default();
        rules.photon();
        rules.gluon_sector();
        rules.electroweak_bosons();
        rules.standard_fermions();
        Self::from_builtin("Standard Model", rules)
    }

    fn from_builtin(name: &str, rules: Rules) -> Self {
        Self::new(name, rules.particles, rules.vertices).expect("built-in model is consistent")
    }
}

fn scalar(quartic: bool) -> Rules {
    let mut rules = Rules::default();
    rules.field(
        ("phi", "phi"),
        0,
        Spin::Scalar,
        Statistics::Boson,
        Color::Singlet,
        Expr::symbol("m_phi"),
    );
    rules.vertex(&["phi"; 3], Expr::symbol("g_3"), "1", "1");
    if quartic {
        rules.vertex(&["phi"; 4], Expr::symbol("g_4"), "1", "1");
    }
    rules
}

#[derive(Default)]
struct Rules {
    particles: Vec<Particle>,
    vertices: Vec<InteractionVertex>,
}

impl Rules {
    fn field(
        &mut self,
        names: (&str, &str),
        pdg: i32,
        spin: Spin,
        statistics: Statistics,
        color: Color,
        mass: Expr,
    ) {
        let momentum = Expr::symbol("k");
        let mass2 = Expr::pow(mass.clone(), 2).expect("square");
        let numerator = match spin {
            Spin::Scalar => Expr::integer(1),
            Spin::Fermion => Expr::add([Expr::apply("slash", [momentum.clone()]), mass.clone()]),
            Spin::Vector if mass == Expr::integer(0) => {
                Expr::mul([Expr::integer(-1), Expr::apply("metric", [])])
            }
            Spin::Vector => {
                Expr::apply("unitary_vector_numerator", [momentum.clone(), mass.clone()])
            }
        };
        let particle = Particle {
            name: names.0.into(),
            anti_name: names.1.into(),
            pdg,
            spin,
            statistics,
            color,
            mass,
            propagator_numerator: numerator,
            propagator_denominator: Expr::add([
                Expr::apply("dot", [momentum.clone(), momentum]),
                Expr::mul([Expr::integer(-1), mass2]),
            ]),
        };
        if names.0 != names.1 {
            self.particles.push(Particle {
                name: names.1.into(),
                anti_name: names.0.into(),
                pdg: -pdg,
                color: color.conjugate(),
                ..particle.clone()
            });
        }
        self.particles.push(particle);
    }

    fn vertex(&mut self, fields: &[&str], coupling: Expr, lorentz: &str, color: &str) {
        fn factor(name: &str) -> Expr {
            if name == "1" {
                Expr::integer(1)
            } else {
                Expr::symbol(name)
            }
        }
        self.vertices.push(InteractionVertex {
            particles: fields.iter().map(|&field| field.into()).collect(),
            coupling,
            lorentz_factor: factor(lorentz),
            color_factor: factor(color),
        });
    }

    fn photon(&mut self) {
        self.field(
            ("a", "a"),
            22,
            Spin::Vector,
            Statistics::Boson,
            Color::Singlet,
            Expr::integer(0),
        );
    }

    fn gluon_sector(&mut self) {
        self.field(
            ("g", "g"),
            21,
            Spin::Vector,
            Statistics::Boson,
            Color::Adjoint,
            Expr::integer(0),
        );
        self.field(
            ("ghG", "ghG~"),
            9_000_001,
            Spin::Scalar,
            Statistics::Fermion,
            Color::Adjoint,
            Expr::integer(0),
        );
        let gs = Expr::symbol("g_s");
        self.vertex(&["g"; 3], gs.clone(), "vector3", "structure_constant");
        // The Lorentz and color terms of this standard rule are correlated.
        self.vertex(
            &["g"; 4],
            Expr::pow(gs.clone(), 2).expect("square"),
            "yang_mills4",
            "yang_mills4_color",
        );
        self.vertex(
            &["ghG~", "ghG", "g"],
            gs,
            "ghost_momentum",
            "structure_constant",
        );
    }

    fn fermion(&mut self, pair: (&str, &str), pdg: i32, color: Color, mass: Expr) {
        self.field(pair, pdg, Spin::Fermion, Statistics::Fermion, color, mass);
    }

    fn charged_fermion(
        &mut self,
        pair: (&str, &str),
        pdg: i32,
        color: Color,
        mass: &str,
        charge: Expr,
    ) {
        self.fermion(pair, pdg, color, Expr::symbol(mass));
        self.vertex(
            &[pair.1, pair.0, "a"],
            charge,
            "gamma",
            if color == Color::Singlet {
                "1"
            } else {
                "color_delta"
            },
        );
    }

    fn quark_gluon(&mut self, quark: &str, anti: &str) {
        self.vertex(
            &[anti, quark, "g"],
            Expr::symbol("g_s"),
            "gamma",
            "generator",
        );
    }

    fn electroweak_bosons(&mut self) {
        self.field(
            ("W+", "W-"),
            24,
            Spin::Vector,
            Statistics::Boson,
            Color::Singlet,
            Expr::symbol("m_W"),
        );
        self.field(
            ("Z", "Z"),
            23,
            Spin::Vector,
            Statistics::Boson,
            Color::Singlet,
            Expr::symbol("m_Z"),
        );
        self.field(
            ("H", "H"),
            25,
            Spin::Scalar,
            Statistics::Boson,
            Color::Singlet,
            Expr::symbol("m_H"),
        );
        let e = Expr::symbol("e");
        let gwz = Expr::mul([Expr::symbol("g_2"), Expr::symbol("c_W")]);
        for (v, g) in [("a", e.clone()), ("Z", gwz.clone())] {
            self.vertex(&["W+", "W-", v], g.clone(), "vector3", "1");
            self.vertex(
                &["W+", "W-", v, v],
                Expr::pow(g, 2).expect("square"),
                "vector4",
                "1",
            );
        }
        self.vertex(&["W+", "W-", "a", "Z"], Expr::mul([e, gwz]), "vector4", "1");
        self.vertex(
            &["W+", "W+", "W-", "W-"],
            Expr::pow(Expr::symbol("g_2"), 2).expect("square"),
            "vector4",
            "1",
        );
        for (bosons, mass) in [(["W+", "W-"], "m_W"), (["Z", "Z"], "m_Z")] {
            let m2 = Expr::pow(Expr::symbol(mass), 2).expect("square");
            let v = Expr::symbol("v");
            for (fields, power) in [
                (vec![bosons[0], bosons[1], "H"], -1),
                (vec![bosons[0], bosons[1], "H", "H"], -2),
            ] {
                self.vertex(
                    &fields,
                    Expr::mul([
                        Expr::integer(2),
                        m2.clone(),
                        Expr::pow(v.clone(), power).expect("symbolic inverse"),
                    ]),
                    "metric",
                    "1",
                );
            }
        }
        self.vertex(&["H"; 3], Expr::symbol("g_HHH"), "1", "1");
        self.vertex(&["H"; 4], Expr::symbol("g_HHHH"), "1", "1");
    }

    fn standard_fermions(&mut self) {
        let generations = [
            (
                [("e-", "e+", 11, "m_e"), ("ve", "ve~", 12, "0")],
                [("u", "u~", 2, "m_u"), ("d", "d~", 1, "m_d")],
            ),
            (
                [("mu-", "mu+", 13, "m_mu"), ("vmu", "vmu~", 14, "0")],
                [("c", "c~", 4, "m_c"), ("s", "s~", 3, "m_s")],
            ),
            (
                [("tau-", "tau+", 15, "m_tau"), ("vtau", "vtau~", 16, "0")],
                [("t", "t~", 6, "m_t"), ("b", "b~", 5, "m_b")],
            ),
        ];
        for (leptons, quarks) in generations {
            for ((f, anti, pdg, mass), color, charge, vector_name) in [
                (leptons[0], Color::Singlet, (-1, 1), "z_lepton"),
                (leptons[1], Color::Singlet, (0, 1), "z_neutrino"),
                (quarks[0], Color::Fundamental, (2, 3), "z_up"),
                (quarks[1], Color::Fundamental, (-1, 3), "z_down"),
            ] {
                let color_factor = if color == Color::Singlet {
                    "1"
                } else {
                    "color_delta"
                };
                if charge.0 == 0 {
                    self.fermion((f, anti), pdg, color, Expr::integer(0));
                } else {
                    let electric = Expr::mul([
                        Expr::symbol("e"),
                        Expr::rational(charge.0, charge.1).expect("electric charge"),
                    ]);
                    self.charged_fermion((f, anti), pdg, color, mass, electric);
                    self.vertex(
                        &[anti, f, "H"],
                        Expr::symbol(format!("y_{f}")),
                        "1",
                        color_factor,
                    );
                }
                self.vertex(
                    &[anti, f, "Z"],
                    Expr::symbol("g_Z"),
                    vector_name,
                    color_factor,
                );
                if color != Color::Singlet {
                    self.quark_gluon(f, anti);
                }
            }
            self.vertex(
                &[leptons[0].1, leptons[1].0, "W-"],
                Expr::symbol("g_W"),
                "gamma_left",
                "1",
            );
            self.vertex(
                &[leptons[1].1, leptons[0].0, "W+"],
                Expr::symbol("g_W"),
                "gamma_left",
                "1",
            );
            for (_, other) in generations {
                let (up, down) = (quarks[0], other[1]);
                let v = Expr::symbol(format!("V_{}{}", up.0, down.0));
                self.vertex(
                    &[up.1, down.0, "W+"],
                    Expr::mul([Expr::symbol("g_W"), v.clone()]),
                    "gamma_left",
                    "color_delta",
                );
                self.vertex(
                    &[down.1, up.0, "W-"],
                    Expr::mul([Expr::symbol("g_W"), Expr::apply("conjugate", [v])]),
                    "gamma_left",
                    "color_delta",
                );
            }
        }
    }
}
