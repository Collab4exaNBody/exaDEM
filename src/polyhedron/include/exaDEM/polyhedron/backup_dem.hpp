/*
   Licensed to the Apache Software Foundation (ASF) under one
   or more contributor license agreements.  See the NOTICE file
   distributed with this work for additional information
   regarding copyright ownership.  The ASF licenses this file
   to you under the Apache License, Version 2.0 (the
   "License"); you may not use this file except in compliance
   with the License.  You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
*/
#pragma once
#include <onika/cuda/cuda.h>
#include <onika/cuda/cuda_math.h>
#include <onika/cuda/stl_adaptors.h>
#include <onika/math/quaternion_to_matrix.h>
#include <onika/memory/allocator.h>

// exanb
#include <exanb/compute/reduce_cell_particles.h>

#include <cmath>
#include <cstdint>
#include <exaDEM/shapes.hpp>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
struct DEMBackupData {
  using DEMBackupVectorData = onika::memory::CudaMMVector<double>;
  using DEMBackupVectorIdx = onika::memory::CudaMMVector<uint32_t>;
  DEMBackupVectorData data_;  // grid-space center + orientation
  DEMBackupVectorIdx index_map_;
  Mat3d xform_ = onika::math::make_identity_matrix();
  static constexpr size_t components = 7;

  struct View {
    onika::cuda::span<double> data_;
    onika::cuda::span<uint32_t> index_map_;
  };

  inline View view() { return View{onika::cuda::make_span(data_), onika::cuda::make_span(index_map_)}; }
};

template <typename TMPLC>
void setup_dem_backup(DEMBackupData& backup_dem, TMPLC& cells, const IJK dims) {
  /// CPU
  backup_dem.index_map_.resize(dims.i * dims.j * dims.k);
  uint32_t shift = 0;
  uint32_t* index_map = onika::cuda::vector_data(backup_dem.index_map_);

  GRID_FOR_BEGIN(dims, i, _) {
    index_map[i] = DEMBackupData::components * shift;
    const size_t n_particles = cells[i].size();
    shift += n_particles;
  }
  GRID_FOR_END
  backup_dem.data_.resize(DEMBackupData::components * shift);
}

// ||F - I||_F with F = xform_cur * xform_pre^-1
inline double box_strain_since_backup(const Mat3d& xform_pre, const Mat3d& xform_cur) {
  const Mat3d e = xform_cur * inverse(xform_pre) - onika::math::make_identity_matrix();
  return std::sqrt(e.m11 * e.m11 + e.m12 * e.m12 + e.m13 * e.m13 + e.m21 * e.m21 + e.m22 * e.m22 + e.m23 * e.m23 +
                   e.m31 * e.m31 + e.m32 * e.m32 + e.m33 * e.m33);
}

// Non-affine vertex displacement only: the box deformation is accounted for by box_strain_since_backup().
template <bool defbox>
struct ReduceMaxVertexDisplacementFunctor {
  DEMBackupData::View backup_;
  const double threshold_sqr_ = 0.0;
  Mat3d xform_;
  PackedShapeVertices packed_;  ///< vertices of all shapes

  ONIKA_HOST_DEVICE_FUNC inline void operator()(unsigned long long int& count_over_dist2, IJK cell_loc, size_t cell,
                                                size_t j, double rx, double ry, double rz, uint32_t type,
                                                double homothety, const Quaternion& orientation,
                                                exanb::reduce_thread_local_t = {}) const {
    const double* __restrict__ rb = backup_.data_.data() + backup_.index_map_[cell];

    size_t p = DEMBackupData::components * j;
    Quaternion old_orientation = {rb[p + 3], rb[p + 4], rb[p + 5], rb[p + 6]};
    Vec3d center_displ = Vec3d{rx, ry, rz} - Vec3d{rb[p], rb[p + 1], rb[p + 2]};
    if constexpr (defbox) {
      center_displ = xform_ * center_displ;
    }

    // vertex displacement: center_displ + h * (R_new - R_old) * v, counted once per particle
    const Mat3d drot =
        onika::math::quaternion_to_matrix(orientation) - onika::math::quaternion_to_matrix(old_orientation);
    const int nv = packed_.number_of_vertices(type);
    const Vec3d* __restrict__ vert = packed_.vertices(type);
    for (int v = 0; v < nv; v++) {
      const Vec3d dr = center_displ + homothety * (drot * vert[v]);
      if (dot(dr, dr) >= threshold_sqr_) {
        ++count_over_dist2;
        break;
      }
    }
  }
  ONIKA_HOST_DEVICE_FUNC inline void operator()(unsigned long long int& count_over_dist2, unsigned long long int value,
                                                exanb::reduce_thread_block_t) const {
    ONIKA_CU_BLOCK_ATOMIC_ADD(count_over_dist2, value);
  }

  ONIKA_HOST_DEVICE_FUNC inline void operator()(unsigned long long int& count_over_dist2, unsigned long long int value,
                                                exanb::reduce_global_t) const {
    if (value > 0) {
      ONIKA_CU_ATOMIC_ADD(count_over_dist2, value);
    }
  }
};
}  // namespace exaDEM

namespace exanb {
template <bool defbox>
struct ReduceCellParticlesTraits<exaDEM::ReduceMaxVertexDisplacementFunctor<defbox>> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool RequiresCellParticleIndex = true;
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace exanb
