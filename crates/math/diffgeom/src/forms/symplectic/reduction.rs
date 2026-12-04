use std::collections::BTreeSet;

use symrs::{DomainCondition, Expr};

use super::{ChartMap, DifferentialForm, PoissonBivector, Result, SymplecticError, SymplecticForm};

/// A moment map with certified infinitesimal equivariance.
/// Its components Jᵢ generate Xᵢ by i_Xᵢ ω = dJᵢ. The constructor checks
/// `{Jᵢ,Jⱼ} = Π_targetⁱʲ(J)`; it does not assert a global group action.
#[derive(Clone, Debug)]
pub struct MomentMap {
    symplectic: SymplecticForm,
    map: ChartMap,
    domain: BTreeSet<DomainCondition>,
}

impl MomentMap {
    /// Certifies the moment map against a homogeneous linear Lie–Poisson bivector.
    ///
    /// # Errors
    /// Rejects the wrong number of components, a target that is not certified
    /// linear, a failed equivariance check, or an invalid chart map or domain.
    pub fn new(
        symplectic: SymplecticForm,
        target: &PoissonBivector,
        components: Vec<Expr>,
    ) -> Result<Self> {
        target.require_linear()?;
        let map = ChartMap::new(
            symplectic.form().chart().clone(),
            target.chart().clone(),
            components,
        )?;
        let domain = map.certify_poisson_map(symplectic.poisson_bivector(), target)?;
        Ok(Self {
            symplectic,
            map,
            domain,
        })
    }

    /// Domain hypotheses of the infinitesimal equivariance certificate.
    pub fn domain_conditions(&self) -> impl ExactSizeIterator<Item = &DomainCondition> {
        self.domain.iter()
    }

    /// Certifies local reduction of a supplied regular level and quotient chart.
    /// The map ι must parametrize the level; π must be a submersion on that chart
    /// with π*ω_red = ι*ω (or ι*ω = 0 for a point quotient). This implies that
    /// ker dπ is the null distribution of ι*ω, i.e. the infinitesimal stabilizer
    /// directions at the level value. The certificate is conditional on its
    /// common domain; it does not assert nonemptiness or a global orbit quotient.
    ///
    /// # Errors
    /// Returns an error if the level or quotient has the wrong charts or dimensions,
    /// a level value is coordinate dependent, or the level, rank, or descent
    /// identities cannot be certified. Charts have positive dimension, so a
    /// zero-dimensional level itself cannot be supplied.
    pub fn reduce_local(
        &self,
        value: &[Expr],
        inclusion: &ChartMap,
        quotient: LocalQuotient<'_>,
    ) -> Result<LocalReduction> {
        let (level_form, regular_minor, immersion_minor) = self.map.certify_regular_fiber(
            value,
            inclusion,
            self.symplectic.form(),
            &self.domain,
        )?;
        let (level_form, projection_minor) = match quotient {
            LocalQuotient::Point => {
                if !level_form.is_zero() {
                    return Err(SymplecticError::NoDescent);
                }
                (level_form, None)
            }
            LocalQuotient::Chart {
                projection,
                reduced_form,
            } => {
                let (form, minor) = projection.certify_quotient(level_form, reduced_form)?;
                (form, Some(minor))
            }
        };
        Ok(LocalReduction {
            level_form,
            regular_minor,
            immersion_minor,
            projection_minor,
        })
    }
}

/// Candidate local Marsden–Weinstein quotient data.
#[derive(Clone, Copy, Debug)]
pub enum LocalQuotient<'a> {
    /// The level chart is locally entirely in the null directions.
    Point,
    /// A chart for the quotient, with its projection from the level chart.
    Chart {
        projection: &'a ChartMap,
        reduced_form: &'a SymplecticForm,
    },
}

/// A certificate of regularity, immersion, and quotient descent, on a chart domain.
#[derive(Clone, Debug)]
pub struct LocalReduction {
    level_form: DifferentialForm,
    regular_minor: Expr,
    immersion_minor: Expr,
    projection_minor: Option<Expr>,
}

impl LocalReduction {
    /// The restricted two-form, which equals the pullback of the supplied quotient
    /// form, or zero for a point quotient, on the full certificate domain.
    pub fn level_form(&self) -> &DifferentialForm {
        &self.level_form
    }

    /// The nonzero maximal minor of dJ on the level chart.
    pub fn regular_minor(&self) -> &Expr {
        &self.regular_minor
    }

    /// The nonzero maximal minor of dι on the level chart.
    pub fn immersion_minor(&self) -> &Expr {
        &self.immersion_minor
    }

    /// The nonzero maximal minor of dπ, or `None` for a point quotient.
    pub fn projection_minor(&self) -> Option<&Expr> {
        self.projection_minor.as_ref()
    }

    /// Conditions under which the rank and descent certificates hold.
    pub fn domain_conditions(&self) -> impl ExactSizeIterator<Item = &DomainCondition> {
        self.level_form.domain.iter()
    }
}
