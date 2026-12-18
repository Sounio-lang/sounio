// Declarative Stan oracle for ADR-036 Station S6 (Classical Measurement-Error Latent-Variable EIV)
// Reference: Carroll, Ruppert, Stefanski & Crainiceanu (2006), Measurement Error in Nonlinear Models, Ch. 1-3.
// Non-centered parameterization for latent true predictor x_true with known measurement error SD sigma_u.
data {
  int<lower=1> N;
  vector[N] x_obs;
  vector[N] y;
  real<lower=0> sigma_u;
}
parameters {
  real alpha;
  real beta;
  real mu_x;
  real<lower=0> sigma_x;
  real<lower=0> sigma_y;
  vector[N] z_x;
}
transformed parameters {
  vector[N] x_true = mu_x + sigma_x * z_x;
}
model {
  alpha ~ normal(0, 100);
  beta ~ normal(0, 100);
  mu_x ~ normal(0, 100);
  sigma_x ~ cauchy(0, 25);
  sigma_y ~ cauchy(0, 25);
  z_x ~ std_normal();
  x_obs ~ normal(x_true, sigma_u);
  y ~ normal(alpha + beta * x_true, sigma_y);
}
