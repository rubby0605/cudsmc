#include "thermal.h"
#include "constants.h"
#include "grid.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/*
 * 1D spherical thermal diffusion model with sublimation.
 * Converted from "m0-1 thermal model.m"
 *
 * For each surface cell (td, fd):
 *   - Solve 1D heat equation with Crank-Nicolson scheme
 *   - Surface BC: solar flux - sigma*T^4 - sublimation heat loss = 0
 *   - Bottom BC: zero heat flux (insulating)
 *   - Use bisection for nonlinear surface temperature
 */

void thermal_params_default(ThermalParams *tp) {
    tp->density = 730.0f;         /* kg/m^3 (dust) */
    tp->conductivity = 6e-4f;    /* W/m/K */
    tp->Cp = 1300.0f;            /* J/kg/K */
    tp->albedo = 0.02f;
    tp->distance_AU = 2.6f;
    tp->depth = 0.05f;           /* m */
    tp->n_substep = 5;
    tp->z_angle = 12.3f / 180.0f * M_PIf;

    /* Antoine equation for H2O vapor pressure */
    tp->p_mat[0] = -2445.5646f;
    tp->p_mat[1] = -6.757169f;
    tp->p_mat[2] = -0.01677006f;
    tp->p_mat[3] = 1.20514e-5f;
    tp->p_mat[4] = 8.2312f;
    tp->tran_unit_p = 133.32237f;  /* Torr to Pa */

    /* Latent heat parameters */
    tp->LH_mat[0] = 0.0f;
    tp->LH_mat[1] = 12420.0f;
    tp->LH_mat[2] = -4.8f;
    tp->LH_mat[3] = 0.0f;
    tp->LH_mat[4] = 0.0f;
    tp->tran_unit_LH = 4.2f;      /* cal to J */
}

/* Evaluate Antoine vapor pressure at temperature T */
static float antoine_pressure(const ThermalParams *tp, float T) {
    float log10_p = tp->p_mat[0] / T + tp->p_mat[1] +
                     tp->p_mat[2] * T + tp->p_mat[3] * T * T +
                     tp->p_mat[4] * log10f(T);
    return tp->tran_unit_p * powf(10.0f, log10_p);
}

/* Evaluate latent heat at temperature T */
static float latent_heat(const ThermalParams *tp, float T) {
    float LH = tp->LH_mat[0] / T + tp->LH_mat[1] +
                tp->LH_mat[2] * T + tp->LH_mat[3] * T * T +
                tp->LH_mat[4] * log10f(T);
    return tp->tran_unit_LH * LH;
}

/* Surface energy balance function for bisection:
 * f(T) = F + k/dr*T_below - k/dr*T - sigma*T^4 - sublimation */
static float surface_balance(float T, float F, float k_over_dr,
                              float oT, const ThermalParams *tp) {
    float mmol = CONST_MMOL_H2O;
    float p = antoine_pressure(tp, T);
    float LH = latent_heat(tp, T);
    float sublim = LH * sqrtf(mmol / (2.0f * M_PIf * CONST_K_B * T)) * p;
    return F + k_over_dr * oT - k_over_dr * T - CONST_SIGMA * T * T * T * T - sublim;
}

/*
 * Thomas algorithm for tridiagonal system:
 *   a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]
 */
static void thomas_solve(float *a, float *b, float *c, float *d,
                         float *x, int n) {
    /* Forward sweep */
    float *cp = malloc(n * sizeof(float));
    float *dp = malloc(n * sizeof(float));

    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];

    for (int i = 1; i < n; i++) {
        float denom = b[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / denom;
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }

    /* Back substitution */
    x[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }

    free(cp);
    free(dp);
}

void thermal_solve(SphericalGrid *grid, const ThermalParams *tp,
                   const float *flux, int nthreads) {
    int ftd = grid->ftd;
    int ffd = grid->ffd;

    float P = CONST_P_CERES;
    int n_sub = tp->n_substep;
    float dt = P / ffd / n_sub;
    float kk = tp->conductivity;
    float lo = tp->density;
    float Cp = tp->Cp;

    float courant = 0.1f;
    float dr = sqrtf(courant * 2.0f * dt * kk / lo / Cp);

    int h_depth = (int)ceilf(tp->depth / dr);
    if (h_depth < 3) h_depth = 3;

    printf("Thermal model: dr=%.6f m, depth points=%d\n", dr, h_depth);

    float R = kk * dt / lo / 2.0f / Cp / (dr * dr);
    float k_over_dr = kk / dr;

    /* Compute solar flux if not provided */
    float *local_flux = NULL;
    if (!flux) {
        float De = 1.0f;
        float Si = CONST_SOLAR_1AU * (De / tp->distance_AU) *
                    (De / tp->distance_AU);
        float dF = Si * (1.0f - tp->albedo);

        local_flux = calloc((size_t)ftd * ffd, sizeof(float));
        for (int td = 0; td < ftd; td++) {
            for (int fd = 0; fd < ffd; fd++) {
                float thi = (td + 0.5f) / ftd * M_PIf - M_PIf / 2.0f;
                float fi = (fd + 0.5f) / ffd * 2.0f * M_PIf;
                if (fi >= M_PIf) {
                    local_flux[td * ffd + fd] = 0.0f;
                } else {
                    local_flux[td * ffd + fd] = dF * cosf(thi) * sinf(fi);
                }
            }
        }
        flux = local_flux;
    }

    /* Build Crank-Nicolson matrix components.
     * For each (td, fd) we solve the same tridiagonal system,
     * but the surface BC changes. We use Thomas algorithm directly
     * rather than inverting a matrix like MATLAB does with inv(a)*b.
     *
     * Interior: implicit CN scheme
     *   -R*T(i-1,n+1) + (1+2R)*T(i,n+1) - R*T(i+1,n+1)
     *     = R*T(i-1,n) + (1-2R)*T(i,n) + R*T(i+1,n)
     *
     * Bottom BC: zero flux  => T(h) = T(h-1)
     * Top: set by bisection then fixed
     */

    /* Initialize temperature field */
    /* T[td * ffd * h_depth + fd * h_depth + depth_idx] */
    int T_size = ftd * ffd * h_depth;
    float *T = malloc(T_size * sizeof(float));
    for (int i = 0; i < T_size; i++) T[i] = 220.0f;

    /* Better initial guess based on flux */
    for (int td = 0; td < ftd; td++) {
        for (int fd = 0; fd < ffd; fd++) {
            float F = fabsf(flux[td * ffd + fd]);
            float T_init = (F > 0) ? powf(F / CONST_SIGMA, 0.25f) : 100.0f;
            for (int d = 0; d < h_depth; d++) {
                T[td * ffd * h_depth + fd * h_depth + d] = T_init;
            }
        }
    }

    /* Run thermal diffusion */
    printf("Running thermal diffusion...\n");

    #pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic)
    for (int td = 0; td < ftd; td++) {
        for (int turn = 0; turn < 1; turn++) {  /* single revolution */
            /* Working arrays for this (td, *) column */
            float *qT = malloc(h_depth * sizeof(float));
            float *a_lo = malloc(h_depth * sizeof(float));
            float *a_di = malloc(h_depth * sizeof(float));
            float *a_up = malloc(h_depth * sizeof(float));
            float *rhs = malloc(h_depth * sizeof(float));

            for (int fd = 0; fd < ffd; fd++) {
                /* Load current depth profile */
                int base = td * ffd * h_depth + fd * h_depth;
                for (int d = 0; d < h_depth; d++) {
                    qT[d] = T[base + d];
                }

                float F = fabsf(flux[td * ffd + fd]);

                for (int hh = 0; hh < n_sub; hh++) {
                    float oT = qT[1];  /* temperature just below surface */

                    /* Bisection for surface temperature */
                    float T0 = 50.0f, T1 = 300.0f;
                    float fT0 = surface_balance(T0, F, k_over_dr, oT, tp);
                    float fT1 = surface_balance(T1, F, k_over_dr, oT, tp);

                    /* Expand range if needed */
                    for (int m = 0; m < 30; m++) {
                        if (T1 >= 10000.0f) break;
                        if (fT0 * fT1 > 0) {
                            T1 *= 5.0f;
                            fT1 = surface_balance(T1, F, k_over_dr, oT, tp);
                            continue;
                        }
                        float T2 = (T0 + T1) / 2.0f;
                        float fT2 = surface_balance(T2, F, k_over_dr, oT, tp);
                        if (fT0 * fT2 <= 0) {
                            T1 = T2; fT1 = fT2;
                        } else {
                            T0 = T2; fT0 = fT2;
                        }
                        if (fabsf(T0 - T1) <= 0.01f) break;
                    }

                    qT[0] = (T0 + T1) / 2.0f;

                    /* Apply Crank-Nicolson for interior + bottom BC */
                    /* Build RHS: b * qT_old */
                    rhs[0] = qT[0];  /* surface is fixed by bisection */
                    for (int i = 1; i < h_depth - 1; i++) {
                        rhs[i] = R * qT[i - 1] + (1.0f - 2.0f * R) * qT[i] +
                                 R * qT[i + 1];
                    }
                    /* Bottom: zero flux => T(h) = T(h-1) */
                    rhs[h_depth - 1] = 0.0f;

                    /* Build tridiagonal for implicit side */
                    a_lo[0] = 0.0f;
                    a_di[0] = 1.0f;
                    a_up[0] = 0.0f;
                    for (int i = 1; i < h_depth - 1; i++) {
                        a_lo[i] = -R;
                        a_di[i] = 1.0f + 2.0f * R;
                        a_up[i] = -R;
                    }
                    a_lo[h_depth - 1] = -1.0f / dr;
                    a_di[h_depth - 1] = 1.0f / dr;
                    a_up[h_depth - 1] = 0.0f;

                    thomas_solve(a_lo, a_di, a_up, rhs, qT, h_depth);
                }

                /* Store result */
                for (int d = 0; d < h_depth; d++) {
                    T[base + d] = qT[d];
                }
            }

            free(qT);
            free(a_lo);
            free(a_di);
            free(a_up);
            free(rhs);
        }
    }

    /* Extract surface temperature */
    for (int td = 0; td < ftd; td++) {
        for (int fd = 0; fd < ffd; fd++) {
            grid->temperature[td * ffd + fd] =
                T[td * ffd * h_depth + fd * h_depth];
        }
    }

    printf("Thermal model done.\n");

    free(T);
    free(local_flux);
}
