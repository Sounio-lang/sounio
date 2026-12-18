// Declarative Stan oracle for ADR-036 Station S5 (Gamma GLM with log link)
// Reference: McCullagh & Nelder (1989), Generalized Linear Models, 2nd ed.
// Mean mu_i = exp((X * beta)_i), shape alpha > 0, rate = alpha / mu_i => E[y_i] = mu_i, Var(y_i) = mu_i^2 / alpha.
data {
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  vector<lower=0>[N] y;
}
parameters {
  vector[P] beta;
  real<lower=0> shape;
}
model {
  vector[N] mu = exp(X * beta);
  y ~ gamma(shape, shape ./ mu);
}
