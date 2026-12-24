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

#include <onika/math/basic_types.h>
#include <cstdlib>
#include <vector>

namespace exaDEM {
template <typename T>
using vector_t = onika::memory::CudaMMVector<T>;

/**
 * @brief Vertex positions of the particles of one cell.
 *
 * SoA layout: the vertex vid of particle pid is at pid + 3 * n_particles_ * vid (x), then + n_particles_ (y) and
 * + 2 * n_particles_ (z). The storage belongs to CellVertexField (one allocation for all cells).
 */
struct VertexField {
  int n_particles_ = 0;    /**< Number of particles */
  int n_vertices_ = 0;     /**< Number of vertices per particle */
  double* data_ = nullptr; /**< Part of CellVertexField::storage_ for this cell */

  /**
   * @brief Accesses a vertex value.
   * @param pid Particle index
   * @param vid Vertex index (within particle)
   */
  ONIKA_HOST_DEVICE_FUNC inline Vec3d operator()(int pid, int vid) const
#if defined(__GNUC__)
      __attribute__((always_inline))
#endif
  {
    assert(vid < n_vertices_);
    assert(pid < n_particles_);
    const int i = pid + 3 * n_particles_ * vid;
    return Vec3d{data_[i], data_[i + n_particles_], data_[i + 2 * n_particles_]};
  }

  /**
   * @brief Sets the value of a vertex.
   * @param value The 3D vector to assign
   * @param pid Particle index
   * @param vid Vertex index (within particle)
   */
  ONIKA_HOST_DEVICE_FUNC inline void set(const Vec3d& value, int pid, int vid) {
    assert(vid < n_vertices_);
    assert(pid < n_particles_);
    const int i = pid + 3 * n_particles_ * vid;
    data_[i] = value.x;
    data_[i + n_particles_] = value.y;
    data_[i + 2 * n_particles_] = value.z;
  }
};

/**
 * @brief Provides a convenient view to access and modify vertex data for a single particle.
 * This is a wrapper around a `VertexField` instance for a fixed particle ID.
 * It allows simplified access to all vertices associated with the given particle.
 */
struct ParticleVertexView {
  size_t pid_;          /**< Particle ID */
  VertexField& buffer_; /**< Reference to the vertex field buffer */

  ONIKA_HOST_DEVICE_FUNC inline Vec3d operator[](int vid) const
#if defined(__GNUC__)
      __attribute__((always_inline))
#endif
  {
    return buffer_(pid_, vid);
  }

  ONIKA_HOST_DEVICE_FUNC inline void set(const Vec3d& vertex, int vid) { buffer_.set(vertex, pid_, vid); }
};

/**
 * @brief Vertex positions of all cells: one VertexField per cell, all stored in one allocation.
 * (One allocation per cell, tens of thousands of small allocations, made the GPU kernels that read the vertices of
 * many cells wait on address translation.)
 * Usage: resize(n_cells), resize(cell, np, nv) for each cell (can be called in parallel), then finalize().
 */
struct CellVertexField {
  vector_t<VertexField> buffers_; /**< One VertexField per cell */
  vector_t<double> storage_;      /**< Vertices of all cells */

  VertexField* data() { return buffers_.data(); }

  void resize(int size) { buffers_.resize(size); }

  /** @brief Sets the sizes of a cell. Can be called in parallel for different cells. Call finalize() afterwards. */
  void resize(int cell, int np, int nv) {
    buffers_[cell].n_particles_ = np;
    buffers_[cell].n_vertices_ = nv;
  }

  /** @brief Assigns to each cell its part of storage_ (64-byte aligned); storage_ grows if needed. */
  void finalize() {
    const size_t n = buffers_.size();
    std::vector<size_t> offset(n + 1, 0);
    for (size_t c = 0; c < n; c++) {
      const size_t sz =
          3 * static_cast<size_t>(buffers_[c].n_particles_) * static_cast<size_t>(buffers_[c].n_vertices_);
      offset[c + 1] = offset[c] + (sz + 7) / 8 * 8;
    }
    if (offset[n] > storage_.size()) {
      storage_.resize(offset[n] + offset[n] / 8);  // 12.5% margin: fewer reallocations at the next rebuilds
    }
    double* base = onika::cuda::vector_data(storage_);
    for (size_t c = 0; c < n; c++) {
      buffers_[c].data_ = base + offset[c];
    }
  }

  ONIKA_HOST_DEVICE_FUNC inline VertexField& operator[](int i) { return buffers_[i]; }
};
}  // namespace exaDEM
