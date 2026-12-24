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

// exaNBody
#include <exanb/core/particle_type_id.h>

// exaDEM
#include <exaDEM/shape.hpp>

namespace exaDEM {
/** @brief Vertices of all shapes in one array (read by the GPU kernels instead of one allocation per shape). */
struct PackedShapeVertices {
  const Vec3d* __restrict__ vertices_ = nullptr;
  const int* __restrict__ offsets_ = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline int number_of_vertices(uint32_t type) const {
    return offsets_[type + 1] - offsets_[type];
  }
  ONIKA_HOST_DEVICE_FUNC inline const Vec3d* vertices(uint32_t type) const { return vertices_ + offsets_[type]; }
};

/**
 * @brief Container for geometric shapes used in particle interactions.
 */
struct shapes {
  onika::memory::CudaMMVector<shape> data_;  ///< Shape storage on CPU/GPU
  int max_nv_ = 0;                           ///< Maximum number of vertices among all shapes
  bool use_obb_tree_ = false;                ///< Whether to enable OBB-tree acceleration

  /// @return pointer to device data (const)
  inline const shape* data() const { return onika::cuda::vector_data(data_); }

  /// @return span over data_
  inline onika::cuda::span<shape> view() { return onika::cuda::make_span(data_); }

  /// @return number of shapes stored
  inline size_t size() { return onika::cuda::vector_size(data_); }

  /// @overload const version
  inline size_t size() const { return onika::cuda::vector_size(data_); }

  /// @return maximum number of vertices among all stored shapes
  inline size_t max_number_of_vertices() const { return max_nv_; }

  /// @return true if OBB tree acceleration is enabled
  inline bool use_obb_tree() const { return use_obb_tree_; }

  onika::memory::CudaMMVector<Vec3d> packed_vertices_;  ///< vertices of all shapes, one after the other
  onika::memory::CudaMMVector<int> packed_offsets_;     ///< first vertex of each shape (size() + 1 values)

  /** @brief Packed vertices of all shapes, built on first call and rebuilt when the number of shapes changes. */
  inline PackedShapeVertices packed_vertices() {
    const size_t n = size();
    if (packed_offsets_.size() != n + 1) {
      packed_offsets_.resize(n + 1);
      int total = 0;
      for (size_t t = 0; t < n; t++) {
        packed_offsets_[t] = total;
        total += data_[t].get_number_of_vertices();
      }
      packed_offsets_[n] = total;
      packed_vertices_.resize(total);
      for (size_t t = 0; t < n; t++) {
        const int nv = data_[t].get_number_of_vertices();
        for (int v = 0; v < nv; v++) {
          packed_vertices_[packed_offsets_[t] + v] = data_[t].get_vertex(v);
        }
      }
    }
    return {onika::cuda::vector_data(packed_vertices_), onika::cuda::vector_data(packed_offsets_)};
  }

  /// Builds the OBB tree of the shapes that do not have one yet. Not in an OpenMP parallel region.
  void build_missing_obb_trees(bool verbose = false) {
    use_obb_tree_ = true;
    for (size_t sid = 0; sid < size(); sid++) {
      shape* shp = (*this)[sid];
      if (shp->obbtree_.root == nullptr) {
        shp->buildOBBtree();
        if (verbose) {
          onika::lout << "Build OBBTree for the shape " << shp->name_ << "." << std::endl;
        }
      }
    }
  }

  /**
   * @brief Access shape by index (const)
   * @param idx index of the shape
   * @return pointer to the shape
   */
  ONIKA_HOST_DEVICE_FUNC
  inline const shape* operator[](const uint32_t idx) const {
    const shape* data = onika::cuda::vector_data(data_);
    return data + idx;
  }

  /**
   * @brief Access shape by index (mutable)
   * @param idx index of the shape
   * @return pointer to the shape
   */
  ONIKA_HOST_DEVICE_FUNC
  inline shape* operator[](const uint32_t idx) {
    shape* const data = onika::cuda::vector_data(data_);
    return data + idx;
  }

  /**
   * @brief Access shape by name
   * @param name shape name
   * @return pointer to the shape, or nullptr if not found
   */
  inline shape* operator[](const std::string& name) {
    for (auto& shp : this->data_) {
      if (shp.name_ == name) {
        return &shp;
      }
    }
    return nullptr;
  }

  /**
   * @brief Add a new shape (copy)
   * @param shp shape to add
   */
  inline void add_shape(const shape& shp) {
    this->data_.push_back(shp);  // copy
    max_nv_ = std::max(max_nv_, shp.get_number_of_vertices());
  }

  /// @brief Add a new shape (by pointer)
  inline void add_shape(const shape* shp) { add_shape(*shp); }

  /**
   * @brief Check if container already contains a shape with same name
   * @param shp shape to check
   * @return true if found, false otherwise
   */
  inline bool contains(const shape& shp) const {
    for (auto& s : data_) {
      if (shp.name_ == s.name_) {
        return true;
      }
    }
    return false;
  }
};

/**
 * @brief Registers a shape into the particle type map and shape container.
 *
 * @param ptm   Reference to the particle type map.
 * @param shps  Reference to the shape container.
 * @param shp   shape to register.
 */
inline void register_shape(exanb::ParticleTypeMap& ptm, shapes& shps, const shape& shp) {
  if (ptm.find(shp.name_) != ptm.end()) {
    color_log::error("register_shape", "This polyhedron name is already taken: " + shp.name_);
  }
  ptm[shp.name_] = shps.size();
  shps.add_shape(&shp);
}

/**
 * @brief Registers a collection of shapes into the particle type map and shape container.
 *
 * @param ptm   Reference to the particle type map.
 * @param shps  Reference to the shape container.
 * @param shp   Vector of shapes to register.
 */
inline void register_shapes(exanb::ParticleTypeMap& ptm, shapes& shps, std::vector<shape>& shp) {
  for (auto& s : shp) {
    if (ptm.find(s.name_) != ptm.end()) {
      while (ptm.find(s.name_) != ptm.end()) {
        s.name_ += "X";
      }
      color_log::warning("register_shapes",
                         "This polyhedron name is already taken, exaDEM has renamed it to: " + s.name_);
    }
    ptm[s.name_] = shps.size();
    shps.add_shape(&s);
  }
}
}  // namespace exaDEM
