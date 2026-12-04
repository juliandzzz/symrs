use super::{
    RationalFunction, SparseEliminationStatistics, SparseMatrixError, SparseMatrixLimits,
    SparseMatrixResource, resource_limit,
};

pub(super) struct WorkBudget {
    limits: SparseMatrixLimits,
    field_operations: usize,
    peak_nonzeros: usize,
}

impl WorkBudget {
    pub(super) fn new(limits: SparseMatrixLimits, initial_nonzeros: usize) -> Self {
        Self {
            limits,
            field_operations: 0,
            peak_nonzeros: initial_nonzeros,
        }
    }

    pub(super) fn max_nonzeros(&self) -> usize {
        self.limits.max_nonzeros
    }

    pub(super) fn charge(&mut self) -> Result<(), SparseMatrixError> {
        if self.field_operations >= self.limits.max_field_operations {
            return Err(resource_limit(
                SparseMatrixResource::FieldOperations,
                self.limits.max_field_operations,
            ));
        }
        self.field_operations += 1;
        Ok(())
    }

    pub(super) fn add(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.add(right)?)
    }

    pub(super) fn sub(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.sub(right)?)
    }

    pub(super) fn mul(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.mul(right)?)
    }

    pub(super) fn div(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SparseMatrixError> {
        self.charge()?;
        Ok(left.div(right)?)
    }

    pub(super) fn record_nonzeros(&mut self, current: usize) {
        self.peak_nonzeros = self.peak_nonzeros.max(current);
    }

    pub(super) fn statistics(&self, pivots: usize) -> SparseEliminationStatistics {
        SparseEliminationStatistics {
            pivots,
            field_operations: self.field_operations,
            peak_nonzeros: self.peak_nonzeros,
        }
    }
}
