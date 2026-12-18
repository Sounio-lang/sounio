Correlation propagation now refuses a bounded `CorrelatedValue` operation when
it would create a fifth surviving source instead of silently hiding that
source in residual variance; the new uncapped `Factored` stdlib type preserves
the source identity for exact covariance and group closing.
