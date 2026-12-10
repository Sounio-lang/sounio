// Declarative Stan oracle for ADR-036 Station S3 (Ex-Gaussian RT likelihood)
// Reference: Lacouture & Cousineau (2008), Tutorials in Quantitative Methods for Psychology.
// Parameterization: X = N(mu, sigma^2) + Exp(lambda = 1 / tau), where rate lambda = inv(tau).
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0.2, upper=5000.0> sigma;
  real<lower=0.2, upper=5000.0> tau;
}
model {
  y ~ exp_mod_normal(mu, sigma, inv(tau));
}
