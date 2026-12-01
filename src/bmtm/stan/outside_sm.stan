// First step of BMTM (single group): Singh-Maddala (SM) non-bunching
// distribution fitted to the observations outside the neighborhood
// N_K = [L, U], using the adjusted likelihood (eq. ad-likelihood; Appendix A.3):
//   sum_i log g(y_i | theta) - n * log(1 - [G(U) - G(L)]).
// All prior hyperparameters are passed as data.
// The sum of log1p_exp(a (log y_i - log b)) in the log density is the
// negative log likelihood of a logistic regression with all labels 0,
// intercept -a log b and slope a on log y, and is evaluated with
// bernoulli_logit_glm_lpmf (analytic gradients). For a (log y - log b) > 20,
// Stan's implementation replaces log1p_exp(x) by x, an absolute error below
// exp(-20) = 2.1e-9 per such observation.
functions {
  // Sum of log SM densities over the observations: X holds log y as a
  // one-column matrix, sum_log_y its sum, zeros N zero labels.
  real sm_log_density_sum(matrix X, real sum_log_y, array[] int zeros,
                          real log_a, real log_b, real log_q) {
    real a = exp(log_a);
    int n = rows(X);
    if (n == 0) {
      return 0;
    }
    return n * (log_a + log_q - a * log_b) + (a - 1) * sum_log_y
           + (exp(log_q) + 1)
             * bernoulli_logit_glm_lpmf(zeros | X, -a * log_b, [a]');
  }
  // log survival function log(1 - G(y)) = -q * log(1 + (y / b)^a); 0 for y <= 0.
  real sm_log_surv(real y, real log_a, real log_b, real log_q) {
    if (y <= 0) {
      return 0;
    }
    return -exp(log_q) * log1p_exp(exp(log_a) * (log(y) - log_b));
  }
  // log of the SM mass outside [L, U], log(G(L) + 1 - G(U)), computed as
  // the log-sum of the two tails (stable when the excluded mass is close to
  // one).
  real sm_log_mass_outside(real L, real U, real log_a, real log_b,
                           real log_q) {
    if (L > 0) {
      // log G(L) = log(1 - S(L))
      real log_lower = log1m_exp(sm_log_surv(L, log_a, log_b, log_q));
      return log_sum_exp([log_lower, sm_log_surv(U, log_a, log_b, log_q)]');
    }
    return sm_log_surv(U, log_a, log_b, log_q);
  }
}
data {
  int<lower=0> N;                     // observations outside N_K
  vector<lower=0>[N] y;
  real L;                             // neighborhood N_K = [L, U]
  real<lower=L> U;
  // priors: log a ~ N(log_a_loc, log_a_scale), likewise for b and q
  real log_a_loc;
  real<lower=0> log_a_scale;
  real log_b_loc;
  real<lower=0> log_b_scale;
  real log_q_loc;
  real<lower=0> log_q_scale;
}
transformed data {
  vector[N] log_y = log(y);
  matrix[N, 1] X = to_matrix(log_y);
  real sum_log_y = sum(log_y);
  array[N] int zeros = rep_array(0, N);
}
parameters {
  real log_a;
  real log_b;
  real log_q;
}
model {
  log_a ~ normal(log_a_loc, log_a_scale);
  log_b ~ normal(log_b_loc, log_b_scale);
  log_q ~ normal(log_q_loc, log_q_scale);
  target += sm_log_density_sum(X, sum_log_y, zeros, log_a, log_b, log_q);
  target += -N * sm_log_mass_outside(L, U, log_a, log_b, log_q);
}
generated quantities {
  real<lower=0> a = exp(log_a);
  real<lower=0> b = exp(log_b);
  real<lower=0> q = exp(log_q);
}
