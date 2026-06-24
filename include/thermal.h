#ifndef THERMAL_H
#define THERMAL_H

#include "types.h"

/* Thermal model parameters */
typedef struct {
    float density;       /* regolith density [kg/m^3] */
    float conductivity;  /* thermal conductivity [W/m/K] */
    float Cp;            /* specific heat [J/kg/K] */
    float albedo;        /* surface albedo */
    float distance_AU;   /* heliocentric distance [AU] */
    float depth;         /* max depth [m] */
    int n_substep;        /* substeps per rotation step */
    float z_angle;       /* obliquity [rad] */
    /* Antoine equation parameters for H2O vapor pressure */
    float p_mat[5];
    float LH_mat[5];
    float tran_unit_p;   /* Torr to Pa */
    float tran_unit_LH;  /* cal to J */
} ThermalParams;

/* Initialize default Ceres thermal parameters */
void thermal_params_default(ThermalParams *tp);

/* Run the thermal model, write surface temperature to grid->temperature.
 * Flux[ftd][ffd] = solar flux at each surface cell.
 * If flux is NULL, compute simple cos(theta)*sin(phi) flux. */
void thermal_solve(SphericalGrid *grid, const ThermalParams *tp,
                   const float *flux, int nthreads);

#endif /* THERMAL_H */
