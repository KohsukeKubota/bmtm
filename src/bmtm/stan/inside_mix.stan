// Second step of BMTM (single group; Appendix B.1): two-component mixture on
// the neighborhood N_K = [L, U] (eq. mixture, with the non-bunching component
// truncated to N_K),
//   p(y) = pi * f(y | gamma)
//          + (1 - pi) * g(y | theta_hat) / [G(U | theta_hat) - G(L | theta_hat)].
// f is skew-normal(beta = K, omega, delta) (bunching) and g is the
// Singh-Maddala density fixed at the first-step posterior mean theta_hat
// (non-bunching; the Dirac p* of eq. pos-gamma). pi is the bunching weight;
// the mass of f outside N_K is not part of the likelihood, so pi is not the
// weight of a normalized density on N_K.
// All prior hyperparameters are passed as data.
// The likelihood uses the identity
//   sum_i log_mix(pi, lf_i, lg_i) = sum_i lg_i + N log(1 - pi)
//                                   + sum_i log1p_exp(lf_i - lg_i + logit(pi))
// with the terms of the skew-normal log density that do not depend on y
// collected into one constant.
functions {
  // Numerically stable log Phi(x). Stan's std_normal_lcdf underflows to
  // -inf below x = -37.5; for x < -20 we use the
  // asymptotic expansion of the Mills ratio, whose truncation error there is
  // below 1e-10.
  real log_Phi(real x) {
    if (x > -20) {
      return std_normal_lcdf(x);
    }
    real r = inv_square(x);
    return -0.5 * square(x) - log(-x) - 0.5 * log(2 * pi())
           + log1p(r * (-1 + r * (3 + r * (-15 + r * 105))));
  }
  // log SM density at y > 0.
  real sm_log_density(real y, real a, real b, real q) {
    real log_y = log(y);
    return log(a) + log(q) + (a - 1) * log_y - a * log(b)
           - (q + 1) * log1p_exp(a * (log_y - log(b)));
  }
  // log survival function log(1 - G(y)); 0 for y <= 0.
  real sm_log_surv(real y, real a, real b, real q) {
    if (y <= 0) {
      return 0;
    }
    return -q * log1p_exp(a * (log(y) - log(b)));
  }
}
data {
  int<lower=0> N;                     // observations inside N_K
  vector[N] y;
  real K;                             // threshold (location of the bunching)
  real L;                             // K - h
  real<lower=L> U;                    // K + h
  real<lower=0> a_hat;                // first-step posterior means
  real<lower=0> b_hat;
  real<lower=0> q_hat;
  // priors: omega ~ N+(omega_loc, omega_scale), delta ~ N(delta_loc,
  // delta_scale), logit(pi) ~ N(logit_pi_loc, logit_pi_scale)
  real omega_loc;
  real<lower=0> omega_scale;
  real delta_loc;
  real<lower=0> delta_scale;
  real logit_pi_loc;
  real<lower=0> logit_pi_scale;
}
transformed data {
  // non-bunching log density truncated to N_K (fixed at theta_hat)
  vector[N] lg;
  vector[N] d = y - K;
  vector[N] d2 = square(d);
  real sum_lg;
  real log_sqrt_2_over_pi = log2() - 0.5 * log(2 * pi());
  real log_mass_g = log_diff_exp(sm_log_surv(L, a_hat, b_hat, q_hat),
                                 sm_log_surv(U, a_hat, b_hat, q_hat));
  for (i in 1:N) {
    if (y[i] < L || y[i] > U) {
      reject("y[", i, "] = ", y[i], " is outside [L, U]");
    }
    lg[i] = sm_log_density(y[i], a_hat, b_hat, q_hat) - log_mass_g;
  }
  sum_lg = sum(lg);
}
parameters {
  real<lower=0> omega;
  real delta;
  real logit_pi;
}
transformed parameters {
  real<lower=0, upper=1> pi = inv_logit(logit_pi);
}
model {
  omega ~ normal(omega_loc, omega_scale);
  delta ~ normal(delta_loc, delta_scale);
  logit_pi ~ normal(logit_pi_loc, logit_pi_scale);
  if (N > 0) {
    // log f(y) = c0 - logit_pi + lf + log_Phi(u), where
    // lf = -z^2 / 2, u = delta z and z = (y - K) / omega
    real c0 = log_sqrt_2_over_pi - log(omega) + logit_pi;
    vector[N] u = (delta / omega) * d;
    for (i in 1:N) {
      u[i] = log_Phi(u[i]);
    }
    target += sum_lg + N * log1m_inv_logit(logit_pi)
              + sum(log1p_exp((-0.5 * inv_square(omega)) * d2 + u - lg + c0));
  }
}
generated quantities {
  real beta = K;
}
