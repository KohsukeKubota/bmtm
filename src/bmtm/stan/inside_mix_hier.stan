// Second step of HBMTM (Sec. 4, eq. pos2-HB): group-wise two-component
// mixtures on the neighborhood N_K = [L, U],
//   p_g(y) = pi_g * f(y | gamma_g)
//            + (1 - pi_g) * g(y | theta_hat_g)
//              / [G(U | theta_hat_g) - G(L | theta_hat_g)],
// with skew-normal bunching f(. | beta_g, omega_g, delta_g) and Singh-Maddala
// non-bunching g fixed at the first-step posterior means theta_hat_g. Only the
// non-bunching component is truncated to N_K (eq. mixture; the mass of f
// outside N_K is not part of the likelihood).
// Random effects (non-centered):
//   log omega_g ~ N(mu_omega, sigma_omega^2), delta_g ~ N(mu_delta,
//   sigma_delta^2), logit pi_g ~ N(mu_pi, sigma_pi^2).
// The bunching location is fixed at beta_g = K.
// pi_g is the bunching weight. All hyperprior constants are data.
// The likelihood uses the identity
//   sum_i log_mix(pi, lf_i, lg_i) = sum_i lg_i + n log(1 - pi)
//                                   + sum_i log1p_exp(lf_i - lg_i + logit(pi))
// group by group, with the observations sorted by group in transformed data
// and the terms of the skew-normal log density that do not depend on y
// collected into one constant per group.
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
  int<lower=1> G;                     // number of groups
  array[N] int<lower=1, upper=G> group;
  real K;                             // threshold
  real L;                             // K - h
  real<lower=L> U;                    // K + h
  vector<lower=0>[G] a_hat;           // first-step posterior means
  vector<lower=0>[G] b_hat;
  vector<lower=0>[G] q_hat;
  // hyperpriors: mu_* ~ N(mu_*_loc, mu_*_scale),
  // sigma_* ~ N+(sigma_*_loc, sigma_*_scale)
  real mu_omega_loc;
  real<lower=0> mu_omega_scale;
  real sigma_omega_loc;
  real<lower=0> sigma_omega_scale;
  real mu_delta_loc;
  real<lower=0> mu_delta_scale;
  real sigma_delta_loc;
  real<lower=0> sigma_delta_scale;
  real mu_pi_loc;
  real<lower=0> mu_pi_scale;
  real sigma_pi_loc;
  real<lower=0> sigma_pi_scale;
}
transformed data {
  // Observations sorted by group: group g occupies positions
  // pos[g]:(pos[g] + n_g[g] - 1) of d_s (y - K), d2_s ((y - K)^2) and lg_s
  // (log density of the non-bunching component truncated to N_K).
  array[N] int ord = sort_indices_asc(group);
  vector[N] d_s;
  vector[N] d2_s;
  vector[N] lg_s;
  array[G] int n_g = rep_array(0, G);
  array[G] int pos;
  vector[G] log_mass_g;
  real log_sqrt_2_over_pi = log2() - 0.5 * log(2 * pi());
  for (g in 1:G) {
    log_mass_g[g] = log_diff_exp(sm_log_surv(L, a_hat[g], b_hat[g], q_hat[g]),
                                 sm_log_surv(U, a_hat[g], b_hat[g], q_hat[g]));
  }
  for (i in 1:N) {
    if (y[i] < L || y[i] > U) {
      reject("y[", i, "] = ", y[i], " is outside [L, U]");
    }
    n_g[group[i]] += 1;
  }
  {
    int p = 1;
    for (g in 1:G) {
      pos[g] = p;
      p += n_g[g];
    }
  }
  for (k in 1:N) {
    int i = ord[k];
    int g = group[i];
    d_s[k] = y[i] - K;
    d2_s[k] = square(y[i] - K);
    lg_s[k] = sm_log_density(y[i], a_hat[g], b_hat[g], q_hat[g])
              - log_mass_g[g];
  }
}
parameters {
  real mu_omega;
  real<lower=0> sigma_omega;
  real mu_delta;
  real<lower=0> sigma_delta;
  real mu_pi;
  real<lower=0> sigma_pi;
  vector[G] z_omega;
  vector[G] z_delta;
  vector[G] z_pi;
}
transformed parameters {
  vector<lower=0>[G] omega = exp(mu_omega + sigma_omega * z_omega);
  vector[G] delta = mu_delta + sigma_delta * z_delta;
  vector[G] logit_pi = mu_pi + sigma_pi * z_pi;
  vector<lower=0, upper=1>[G] pi = inv_logit(logit_pi);
  vector[G] beta = rep_vector(K, G);
}
model {
  mu_omega ~ normal(mu_omega_loc, mu_omega_scale);
  sigma_omega ~ normal(sigma_omega_loc, sigma_omega_scale);
  mu_delta ~ normal(mu_delta_loc, mu_delta_scale);
  sigma_delta ~ normal(sigma_delta_loc, sigma_delta_scale);
  mu_pi ~ normal(mu_pi_loc, mu_pi_scale);
  sigma_pi ~ normal(sigma_pi_loc, sigma_pi_scale);
  z_omega ~ std_normal();
  z_delta ~ std_normal();
  z_pi ~ std_normal();
  target += sum(lg_s);
  for (g in 1:G) {
    int n = n_g[g];
    if (n > 0) {
      // log f(y) = c0 - logit_pi + lf + log_Phi(u), where
      // lf = -z^2 / 2, u = delta z and z = (y - K) / omega
      real c0 = log_sqrt_2_over_pi - log(omega[g]) + logit_pi[g];
      vector[n] u = (delta[g] / omega[g]) * segment(d_s, pos[g], n);
      vector[n] lf = (-0.5 * inv_square(omega[g])) * segment(d2_s, pos[g], n);
      for (i in 1:n) {
        u[i] = log_Phi(u[i]);
      }
      target += n * log1m_inv_logit(logit_pi[g])
                + sum(log1p_exp(lf + u - segment(lg_s, pos[g], n) + c0));
    }
  }
}
