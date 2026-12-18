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

#include <exaDEM/shape.hpp>
#include <exaDEM/type/obb_fit.hpp>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
inline OBB build_obb_from_shape(const shape& shp) {
  const Vec3d* v = onika::cuda::vector_data(shp.vertices_);
  return build_OBB(std::span<const Vec3d>(v, shp.get_number_of_vertices()), shp.minkowski());
}

inline OBB build_obb_vertex(const int index, const shape* shp, const Vec3d* v) {
  OBB res;  // axis aligned box of half side the Minkowski radius
  res.center = v[index];
  res.enlarge(shp->minkowski());
  return res;
}

inline OBB build_obb_edge(const int index, const shape* shp, const Vec3d* v) {
  auto [first, second] = shp->get_edge(index);
  const std::array<Vec3d, 2> vbuf = {v[first], v[second]};
  return build_OBB(vbuf, shp->minkowski());
}

inline OBB build_obb_face(const int index, const shape* shp, const Vec3d* const v, std::vector<Vec3d>& vbuf) {
  const auto [data, nf] = shp->get_face(index);
  vbuf.resize(nf);
  for (int i = 0; i < nf; i++) {
    vbuf[i] = v[data[i]];
  }
  return build_OBB(vbuf, shp->minkowski());
}

// Do not include in a OMP parallel region
inline void shape::pre_compute_obb_vertices(const Vec3d* const v) {
  const size_t size = this->get_number_of_vertices();
  obb_vertices_.resize(size);
  exanb::ldbg << "obb [vertices] = " << size << std::endl;
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < size; i++) {
    obb_vertices_[i] = build_obb_vertex(i, this, v);
  }
}

// Do not include in a OMP parallel region
inline void shape::pre_compute_obb_edges(const Vec3d* v) {
  const size_t size = this->get_number_of_edges();
  obb_edges_.resize(size);
  exanb::ldbg << "obb [edges]    = " << size << std::endl;
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < size; i++) {
    obb_edges_[i] = build_obb_edge(i, this, v);
  }
}

// Do not include in a OMP parallel region
inline void shape::pre_compute_obb_faces(const Vec3d* v) {
  const size_t size = this->get_number_of_faces();
  obb_faces_.resize(size);
  exanb::ldbg << "obb [faces]    = " << size << std::endl;
#pragma omp parallel
  {
    std::vector<Vec3d> vbuf;  // buffer that will contain tmp vertex positions
#pragma omp for schedule(static)
    for (size_t i = 0; i < size; i++) {
      obb_faces_[i] = build_obb_face(i, this, v, vbuf);
    }
  }
}

// Do not include in a OMP parallel region
inline void shape::finalize() {
  obb_ = build_obb_from_shape(*this);
  compute_face_areas();
  const Vec3d* v = onika::cuda::vector_data(vertices_);
  pre_compute_obb_edges(v);
  pre_compute_obb_faces(v);
}

// Do not include in a OMP parallel region
inline void shape::compute_prepro_obb(Vec3d* scratch, const Vec3d& particle_center, const Quaternion& particle_quat) {
  const size_t nv = this->get_number_of_vertices();
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < nv; i++) {
    scratch[i] = this->get_vertex(i, particle_center, 1.0, particle_quat);
  }

  // OBBs already include the Minkowski radius
  this->pre_compute_obb_vertices(scratch);
  this->pre_compute_obb_edges(scratch);
  this->pre_compute_obb_faces(scratch);
}
}  // namespace exaDEM
