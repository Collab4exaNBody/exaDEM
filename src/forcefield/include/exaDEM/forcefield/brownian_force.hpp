#pragma once

#include <cstdint>
#include <cmath>
#include <onika/math/basic_types.h>
#include <exanb/compute/compute_cell_particles.h>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {

ONIKA_HOST_DEVICE_FUNC inline uint64_t brownian_mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
ONIKA_HOST_DEVICE_FUNC inline double brownian_uniform(uint64_t key, uint64_t k) {
  const uint64_t h = brownian_mix64(key + 0x632BE59BD9B4E019ULL * (k + 1));
  return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
ONIKA_HOST_DEVICE_FUNC inline void brownian_draw6(uint64_t seed, uint64_t id, uint64_t step, double g[6]) {
  const uint64_t key = brownian_mix64(seed ^ brownian_mix64(id ^ brownian_mix64(step)));
  for (int k = 0; k < 6; k += 2) {
    const double r = sqrt(-2.0 * log(brownian_uniform(key, k)));
    const double th = 2.0 * M_PI * brownian_uniform(key, k + 1);
    g[k] = r * cos(th);
    g[k + 1] = r * sin(th);
  }
}

/**
 * @brief Langevin thermostat applied to each particle: Stokes drag + random force and torque.
 *
 * F += -zeta_t v + sqrt(2 kT zeta_t / dt) psi,   zeta_t = 6 pi eta a
 * M += -zeta_r w + sqrt(2 kT zeta_r / dt) phi,   zeta_r = 8 pi eta a^3
 * where a is the hydrodynamic radius and psi, phi are standard Gaussian vectors (fluctuation-dissipation theorem).
 */
struct BrownianForceFunctor {
  double six_pi_eta;
  double two_kT_over_dt;
  uint64_t seed;
  uint64_t step;
  double eight_pi_eta;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t id, double a, double vx, double vy, double vz, double& fx,
                                                double& fy, double& fz, const Vec3d& vrot, Vec3d& mom) const {
    double g[6];
    brownian_draw6(seed, id, step, g);

    const double zt = six_pi_eta * a;
    const double st = sqrt(two_kT_over_dt * zt);
    fx += -zt * vx + st * g[0];
    fy += -zt * vy + st * g[1];
    fz += -zt * vz + st * g[2];

    const double zr = eight_pi_eta * a * a * a;
    const double sr = sqrt(two_kT_over_dt * zr);
    mom.x += -zr * vrot.x + sr * g[3];
    mom.y += -zr * vrot.y + sr * g[4];
    mom.z += -zr * vrot.z + sr * g[5];
  }
};
}  // namespace exaDEM

namespace exanb {
template <>
struct ComputeCellParticlesTraits<exaDEM::BrownianForceFunctor> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace exanb
