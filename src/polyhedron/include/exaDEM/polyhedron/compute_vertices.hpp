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

// onika
#include <onika/parallel/block_parallel_for.h>
#include <onika/math/basic_types.h>

// exaDEM
#include <exaDEM/basic_type.hpp>
#include <exaDEM/shapes.hpp>
#include <exaDEM/polyhedron/vertices.hpp>

namespace exaDEM {
/**
 * @brief Computes the vertex positions of the polyhedra: one GPU block per cell, one thread per vertex.
 *
 * @tparam CellsT Type of the grid cells pointer.
 * @tparam def_box true if the domain has a deformation matrix (xform applied to positions).
 */
template <typename CellsT, bool def_box>
struct PolyhedraComputeVerticesFunctor {
  CellsT cells;                                ///< grid cells
  const size_t* __restrict__ cell_idx;         ///< cells to process (traversal)
  VertexField* __restrict__ pcvf;              ///< vertex storage, one VertexField per cell
  PackedShapeVertices packed;                  ///< vertices of all shapes
  Mat3d xform = {};                            ///< used if def_box

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const size_t c = cell_idx[b];
    const auto& cell = cells[c];
    const uint32_t np = cell.size();
    VertexField& vf = pcvf[c];
    const uint32_t n = np * vf.n_vertices_;
    const auto* __restrict__ type = cell[field::type];
    const double* __restrict__ rx = cell[field::rx];
    const double* __restrict__ ry = cell[field::ry];
    const double* __restrict__ rz = cell[field::rz];
    const double* __restrict__ h = cell[field::homothety];
    const auto* __restrict__ orient = cell[field::orient];

    ONIKA_CU_BLOCK_SIMD_FOR(uint32_t, k, 0, n) {
      const uint32_t p = k % np;
      const int vid = k / np;
      const uint32_t t = type[p];
      if (vid >= packed.number_of_vertices(t)) continue;
      const Vec3d v = packed.vertices(t)[vid];
      Vec3d position = {rx[p], ry[p], rz[p]};
      if constexpr (def_box) position = xform * position;
      vf.set(position + orient[p] * (h[p] * v), p, vid);
    }
  }
};
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <typename CellsT, bool def_box>
struct BlockParallelForFunctorTraits<exaDEM::PolyhedraComputeVerticesFunctor<CellsT, def_box>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika
