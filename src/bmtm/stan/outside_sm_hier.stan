// First step of HBMTM: hierarchical Singh-Maddala (SM) non-bunching
// distributions fitted to the observations outside the neighborhood N_K = [L, U],
// with the adjusted likelihood (eq. ad-likelihood) for every group and
// log-normal random effects (Sec. 4, eq. pos1-HB):
//   log a_g ~ N(mu_a, sigma_a^2), log b_g ~ N(mu_b, sigma_b^2),
//   log q_g ~ N(mu_q, sigma_q^2),
// in the non-centered parameterization. All hyperprior constants are data;
// sigma_* are half-normal-type priors N+(loc, scale^2) truncated at zero.
// The log likelihood of group g is evaluated through its sufficient
// statistics,
//   n_g (log a_g + log q_g - a_g log b_g) + (a_g - 1) sum_i log y_i
//   - (q_g + 1) sum_i log1p_exp(a_g (log y_i - log b_g)),
// with the observations sorted by group in transformed data; only the last
// sum is proportional to the number of observations. That sum is the log
// likelihood of a logistic regression with all labels 0, intercept
// -a_g log b_g and slope a_g on log y, and is evaluated with
// bernoulli_logit_glm_lpmf (analytic gradients). For a_g (log y - log b_g)
// > 20, Stan's implementation replaces log1p_exp(x) by x, an absolute error
// below exp(-20) = 2.1e-9 per such observation.
functions {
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
  int<lower=1> G;                     // number of groups
  array[N] int<lower=1, upper=G> group;
  real L;                             // neighborhood N_K = [L, U]
  real<lower=L> U;
  // hyperpriors: mu_a ~ N(mu_a_loc, mu_a_scale), sigma_a ~ N+(sigma_a_loc,
  // sigma_a_scale), likewise for b and q
  real mu_a_loc;
  real<lower=0> mu_a_scale;
  real sigma_a_loc;
  real<lower=0> sigma_a_scale;
  real mu_b_loc;
  real<lower=0> mu_b_scale;
  real sigma_b_loc;
  real<lower=0> sigma_b_scale;
  real mu_q_loc;
  real<lower=0> mu_q_scale;
  real sigma_q_loc;
  real<lower=0> sigma_q_scale;
}
transformed data {
  // Observations sorted by group: group g occupies log_y_s[pos[g]:(pos[g] +
  // n_g[g] - 1)]. Per-group sufficient statistics n_g and sum of log y.
  array[N] int ord = sort_indices_asc(group);
  vector[N] log_y_s = log(y[ord]);
  array[G] int n_g = rep_array(0, G);
  array[G] int pos;
  vector[G] sum_log_y = rep_vector(0, G);
  vector[G] n_group;
  for (k in 1:N) {
    n_g[group[ord[k]]] += 1;
    sum_log_y[group[ord[k]]] += log_y_s[k];
  }
  {
    int p = 1;
    for (g in 1:G) {
      pos[g] = p;
      p += n_g[g];
    }
  }
  n_group = to_vector(n_g);
  matrix[N, 1] X = to_matrix(log_y_s);
  array[N] int zeros = rep_array(0, N);
}
parameters {
  real mu_a;
  real<lower=0> sigma_a;
  real mu_b;
  real<lower=0> sigma_b;
  real mu_q;
  real<lower=0> sigma_q;
  vector[G] z_a;
  vector[G] z_b;
  vector[G] z_q;
}
transformed parameters {
  vector[G] log_a = mu_a + sigma_a * z_a;
  vector[G] log_b = mu_b + sigma_b * z_b;
  vector[G] log_q = mu_q + sigma_q * z_q;
}
model {
  vector[G] log_mass;
  mu_a ~ normal(mu_a_loc, mu_a_scale);
  mu_b ~ normal(mu_b_loc, mu_b_scale);
  mu_q ~ normal(mu_q_loc, mu_q_scale);
  sigma_a ~ normal(sigma_a_loc, sigma_a_scale);
  sigma_b ~ normal(sigma_b_loc, sigma_b_scale);
  sigma_q ~ normal(sigma_q_loc, sigma_q_scale);
  z_a ~ std_normal();
  z_b ~ std_normal();
  z_q ~ std_normal();
  {
    vector[G] a = exp(log_a);
    // s[g] = -sum_i log1p_exp(a_g (log y_i - log b_g)) over group g
    vector[G] s = rep_vector(0, G);
    for (g in 1:G) {
      if (n_g[g] > 0) {
        int e = pos[g] + n_g[g] - 1;
        s[g] = bernoulli_logit_glm_lpmf(zeros[pos[g]:e] | X[pos[g]:e, ],
                                        -a[g] * log_b[g], [a[g]]');
      }
    }
    target += dot_product(n_group, log_a + log_q - a .* log_b)
              + dot_product(a - 1, sum_log_y)
              + dot_product(exp(log_q) + 1, s);
  }
  for (g in 1:G) {
    log_mass[g] = sm_log_mass_outside(L, U, log_a[g], log_b[g], log_q[g]);
  }
  target += -dot_product(n_group, log_mass);
}
generated quantities {
  vector<lower=0>[G] a = exp(log_a);
  vector<lower=0>[G] b = exp(log_b);
  vector<lower=0>[G] q = exp(log_q);
}
