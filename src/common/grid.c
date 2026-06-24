#include "grid.h"
#include "constants.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

SphericalGrid *grid_create(int ftd, int ffd, int hd) {
    SphericalGrid *g = calloc(1, sizeof(SphericalGrid));
    g->ftd = ftd;
    g->ffd = ffd;
    g->hd = hd;
    g->density = calloc((size_t)hd * ftd * ffd, sizeof(float));
    g->temperature = calloc((size_t)ftd * ffd, sizeof(float));
    g->volume = calloc((size_t)hd * ftd * ffd, sizeof(float));
    g->horizon = calloc((size_t)ftd * ffd, sizeof(float));
    return g;
}

void grid_free(SphericalGrid *g) {
    if (!g) return;
    free(g->density);
    free(g->temperature);
    free(g->volume);
    free(g->horizon);
    free(g);
}

void grid_spherical_to_index(float thi, float fi, int ftd, int ffd,
                             int *td, int *fd) {
    /* thi in [-pi/2, pi/2], fi in [0, 2*pi) */
    /* MATLAB: td = ceil((thi+pi/2)/pi * ftd), fd = ceil(fi/2/pi * ffd) */
    *td = (int)ceilf((thi + M_PIf / 2.0f) / M_PIf * ftd) - 1; /* 0-based */
    *fd = (int)ceilf(fi / (2.0f * M_PIf) * ffd) - 1;          /* 0-based */

    if (*td < 0) *td = 0;
    if (*td >= ftd) *td = ftd - 1;
    if (*fd < 0) *fd = 0;
    if (*fd >= ffd) *fd = ffd - 1;
}

void grid_compute_volume_uniform(SphericalGrid *g, float Radii, float unih) {
    float dfi = 2.0f * M_PIf / g->ffd;
    float oRi = Radii;
    float Ri = Radii;

    for (int ht = 0; ht < g->hd; ht++) {
        Ri = oRi + unih;
        float oth = -M_PIf / 2.0f;
        for (int td = 0; td < g->ftd; td++) {
            float thi = (td + 1.0f) / g->ftd * M_PIf - M_PIf / 2.0f;
            float vol = fabsf(oRi * oRi * oRi + Ri * Ri * Ri) / 6.0f *
                         dfi * fabsf(sinf(oth) - sinf(thi));
            for (int fd = 0; fd < g->ffd; fd++) {
                g->volume[grid_index(ht, td, fd, g->ftd, g->ffd)] = vol;
            }
            oth = thi;
        }
        oRi = Ri;
    }
}

void grid_compute_volume_exp(SphericalGrid *g, float Radii, float unih,
                             float alpha2) {
    float dfi = 2.0f * M_PIf / g->ffd;
    float oRi = Radii;
    float Ri = Radii;

    for (int ht = 0; ht < g->hd; ht++) {
        Ri = oRi + unih * powf(1.0f + alpha2, ht);
        float oth = -M_PIf / 2.0f;
        for (int td = 0; td < g->ftd; td++) {
            if (td > 0) {
                oth = (float)td / g->ftd * M_PIf - M_PIf / 2.0f;
            }
            float thi = (td + 1.0f) / g->ftd * M_PIf - M_PIf / 2.0f;
            float vol = fabsf(oRi * oRi * oRi + Ri * Ri * Ri) / 6.0f *
                         dfi * fabsf(sinf(oth) - sinf(thi));
            for (int fd = 0; fd < g->ffd; fd++) {
                g->volume[grid_index(ht, td, fd, g->ftd, g->ffd)] = vol;
            }
        }
        oRi = Ri;
    }
}

float grid_exp_height(int ht, float alpha2, float unih, float Radii) {
    /* h_line[ht] = ((1+alpha2)^(ht+1) - 1) / alpha2 * unih + Radii */
    return (powf(1.0f + alpha2, ht + 1) - 1.0f) / alpha2 * unih + Radii;
}

int grid_exp_ht_index(float Ri, float Radii, float unih, float alpha2) {
    /* Inverse of exponential height: solve for ht */
    /* ht = ceil(log(alpha2*(Ri-Radii)/unih + 1) / log(1+alpha2)) - 1 */
    float arg = alpha2 * (Ri - Radii) / unih + 1.0f;
    if (arg <= 1.0f) return 0;
    int ht = (int)ceilf(logf(arg) / logf(1.0f + alpha2)) - 1;
    if (ht < 0) ht = 0;
    return ht;
}
