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
#include <onika/cuda/stl_adaptors.h>
#include <onika/log.h>
#include <onika/math/basic_types.h>
#include <onika/memory/allocator.h>

#include <algorithm>
#include <cassert>
#include <exaDEM/basic_types.hpp>
#include <exaDEM/color_log.hpp>
#include <fstream>
#include <limits>
#include <vector>

namespace exaDEM {
struct subBox {
  size_t isub;
  int nbPoints;
};

/**
 * @brief Structure representing a polyhedral shape for DEM simulations.
 */
struct shape {
  template <typename T>
  using VectorT = onika::memory::CudaMMVector<T>;

  VectorT<Vec3d> vertices_;         ///< List of vertices of the shape
  Vec3d inertia_on_mass_;           ///< Inertia vector divided by mass
  VectorT<OBB> obb_vertices_;       ///< Oriented bounding boxes for each vertex
                                    ///< (only for RShape drivers)
  VectorT<OBB> obb_edges_;          ///< OBBs for edges (only for RShape drivers)
  VectorT<OBB> obb_faces_;          ///< OBBs for faces (only for RShape drivers)
  OBB obb_;                         ///< Global OBB of the shape
  VectorT<int> edges_;              ///< List of edges, stored as pairs of vertex indices
  VectorT<int> faces_;              ///< List of faces, stored as sequences of vertex indices
  VectorT<int> offset_faces_;       ///< Offsets for indexing faces in faces_
  VectorT<double> face_area_;       ///< Face area
  double radius_ = 0;               ///< Minkowski (sphero-polyhedral rounding) radius used for contact detection
  double volume_ = 0;               ///< Volume of the shape (0 if undefined, e.g. a mesh)
  std::string name_ = "undefined";  ///< Name of the shape
  OBBtree<subBox> obbtree_;         ///< Optional OBB tree for accelerated collision detection

  /**
   * @brief Default constructor.
   */
  shape() {
    faces_.push_back(0);  // init
  }

  /**
   * @brief Clear vertices, edges, faces and the data derived from them, and reset the name.
   */
  void clear() {
    vertices_.clear();
    faces_.clear();
    faces_.resize(1);
    faces_[0] = 0;
    edges_.clear();
    offset_faces_.clear();
    face_area_.clear();
    obb_vertices_.clear();
    obb_edges_.clear();
    obb_faces_.clear();
    name_ = "undefined";
  }

  // #######  pre compute functions ######## //

  /**
   * @brief Recompute the data derived from the geometry: global OBB, face areas and edge/face OBBs.
   * Call it once vertices, edges, faces (offsets included) and the Minkowski radius are set.
   * @warning This function use OMP and should not be called in a parallel region.
   */
  inline void finalize();

  /**
   * @brief Precompute OBBs for vertices, enlarged by the Minkowski radius.
   * @param v Vertex positions.
   */
  inline void pre_compute_obb_vertices(const Vec3d* v);

  /**
   * @brief Precompute OBBs for edges, enlarged by the Minkowski radius.
   * @param v Vertex positions.
   */
  inline void pre_compute_obb_edges(const Vec3d* v);

  /**
   * @brief Precompute OBBs for faces, enlarged by the Minkowski radius.
   * @param v Vertex positions.
   */
  inline void pre_compute_obb_faces(const Vec3d* v);

  /**
   * @brief Compute the vertex/edge/face OBBs of the shape placed at (particle_center, particle_quat).
   * @param scratch Buffer of at least get_number_of_vertices() Vec3d, filled with the vertex positions.
   * @param particle_center Center of the particle.
   * @param particle_quat Orientation of the particle.
   */
  inline void compute_prepro_obb(Vec3d* scratch, const Vec3d& particle_center, const Quaternion& particle_quat);

  /**
   * @brief Computes the volume of the shape at the given homothety (recomputed on every call,
   * not a cached accessor).
   * @param h homothety
   * @return Volume (asserts if not initialized)
   */
  ONIKA_HOST_DEVICE_FUNC
  inline double compute_volume(double h = 1.0) const {
    assert(volume_ != 0 && "wrong initialisation");
    return h * h * h * volume_;
  }

  /**
   * @brief Compute the density of a particle using this shape, from its mass.
   * @param mass Particle mass.
   * @param h homothety
   * @return Density (mass / volume at homothety h)
   */
  ONIKA_HOST_DEVICE_FUNC
  inline double compute_density(double mass, double h = 1.0) const { return mass / compute_volume(h); }

  /**
   * @brief Computes the inertia on mass vector at the given homothety (recomputed on every call).
   * @param h homothety
   * @return Inertia on mass vector (by value)
   */
  ONIKA_HOST_DEVICE_FUNC
  inline Vec3d compute_Im(double h = 1.0) const { return h * h * inertia_on_mass_; }

  /**
   * @brief Get number of vertices.
   * @return Number of vertices
   */
  ONIKA_HOST_DEVICE_FUNC
  inline int get_number_of_vertices() const { return onika::cuda::vector_size(vertices_); }

  /**
   * @brief Get number of edges.
   * @return Number of edges
   */
  ONIKA_HOST_DEVICE_FUNC
  inline int get_number_of_edges() const { return onika::cuda::vector_size(edges_) / 2; }

  /**
   * @brief Get number of faces.
   * @return Number of faces
   */
  ONIKA_HOST_DEVICE_FUNC
  inline int get_number_of_faces() const {
    const int* __restrict__ faces = onika::cuda::vector_data(faces_);
    return faces[0];
  }

  /**
   * @brief Access a vertex by index (non-const).
   * @param i Vertex index
   * @return Reference to the vertex
   */
  ONIKA_HOST_DEVICE_FUNC
  inline Vec3d& get_vertex(int i) {
    Vec3d* __restrict__ vertices = onika::cuda::vector_data(vertices_);
    return vertices[i];
  }

  /**
   * @brief Access a vertex by index (const version).
   * @param i Vertex index
   * @return Const reference to the vertex
   */
  ONIKA_HOST_DEVICE_FUNC
  inline const Vec3d& get_vertex(int i) const {
    const Vec3d* __restrict__ vertices = onika::cuda::vector_data(vertices_);
    return vertices[i];
  }

  /**
   * @brief Get the transformed vertex position given particle center, homothety and orientation.
   * @param i Vertex index
   * @param p Particle center
   * @param orient Particle orientation
   * @return Transformed vertex position
   */
  ONIKA_HOST_DEVICE_FUNC
  inline Vec3d get_vertex(int i, const Vec3d& p, const double h, const Quaternion& orient) const {
    const Vec3d* __restrict__ vertices = onika::cuda::vector_data(vertices_);
    return p + orient * (h * vertices[i]);
  }

  /**
   * @brief Get an edge by index.
   * @param i Edge index
   * @return Pair of vertex indices defining the edge
   */
  ONIKA_HOST_DEVICE_FUNC
  inline std::pair<int, int> get_edge(int i) const {
    const int* __restrict__ edges = onika::cuda::vector_data(edges_);
    return {edges[2 * i], edges[2 * i + 1]};
  }

  /**
   * @brief Get pointer to the faces array (non-const).
   * @return Pointer to integer array of faces
   */
  ONIKA_HOST_DEVICE_FUNC
  inline int* get_faces() {
    int* faces = onika::cuda::vector_data(faces_);
    return faces;
  }

  /**
   * @brief Get pointer to the faces array (const version).
   * @return Pointer to integer array of faces
   */
  ONIKA_HOST_DEVICE_FUNC
  inline const int* get_faces() const {
    const int* faces = onika::cuda::vector_data(faces_);
    return (const int*)faces;
  }

  /**
   * @brief Compute offsets for each face in the flat faces array.
   */
  inline void compute_offset_faces() {
    const int n = this->get_number_of_faces();
    offset_faces_.resize(n);
    const int* faces = this->get_faces();
    int offset = 1;  // faces[0] is the number of faces
    for (int i = 0; i < n; i++) {
      offset_faces_[i] = offset;
      offset += faces[offset] + 1;  // faces[offset] is the number of vertices of this face
    }
  }

  /**
   * @brief Get a face by index.
   * @param i Face index
   * @return Pair {pointer to vertex indices, number of vertices}
   */
  ONIKA_HOST_DEVICE_FUNC
  const std::pair<int*, int> get_face(int i) {
    auto* __restrict__ data = onika::cuda::vector_data(offset_faces_);
    int* ptr = this->get_faces();
    int index = data[i];
    return {ptr + index + 1, ptr[index]};
  }

  /**
   * @brief Get a face by index.
   * @param i Face index
   * @return Pair {pointer to vertex indices, number of vertices}
   */
  ONIKA_HOST_DEVICE_FUNC
  const std::pair<const int*, int> get_face(int i) const {
    auto* __restrict__ data = onika::cuda::vector_data(offset_faces_);
    const int* ptr = this->get_faces();
    int index = data[i];
    return {ptr + index + 1, ptr[index]};
  }

  /**
   * @brief Get the area of a face.
   * @param i Face index
   * @param h homothety
   * @return Face area at homothety h
   */
  ONIKA_HOST_DEVICE_FUNC
  double get_face_area(int i, double h = 1.0) const {
    const auto* ptr = onika::cuda::vector_data(face_area_);
    return ptr[i] * h * h;
  }

  /**
   * @brief Get the oriented and translated OBB of an edge.
   * @param position Particle center position
   * @param index Edge index
   * @param orientation Particle orientation
   * @return Transformed OBB of the edge
   */
  ONIKA_HOST_DEVICE_FUNC
  inline OBB get_obb_edge(const Vec3d& position, const size_t index, const Quaternion& orientation) const {
    OBB res = obb_edges_[index];
    res.rotate_in_place(orientation);
    res.translate(position);
    return res;
  }

  /**
   * @brief Get the oriented and translated OBB of a face.
   * @param position Particle center position
   * @param index Face index
   * @param orientation Particle orientation
   * @return Transformed OBB of the face
   */
  ONIKA_HOST_DEVICE_FUNC
  inline OBB get_obb_face(const Vec3d& position, const size_t index, const Quaternion& orientation) const {
    OBB res = obb_faces_[index];
    res.rotate_in_place(orientation);
    res.translate(position);
    return res;
  }

  /**
   * @brief Add a vertex to the shape.
   * @param vertex 3D position of the vertex
   */
  void add_vertex(const Vec3d& vertex) { vertices_.push_back(vertex); }

  /**
   * @brief Add an edge to the shape.
   * @param i Index of the first vertex (>= 0)
   * @param j Index of the second vertex (>= 0)
   */
  void add_edge(int i, int j) {
    assert(i >= 0 && "add negatif vertex");
    assert(j >= 0 && "add negatif vertex");
    edges_.push_back(i);
    edges_.push_back(j);
  }

  /**
   * @brief Add a face to the shape. Call compute_offset_faces() once all faces are added.
   * @param num_vertices Number of vertices in the face (must be > 0)
   * @param vertex_indices Pointer to an array of vertex indices
   */
  void add_face(size_t num_vertices, const int* vertex_indices) {
    assert(num_vertices != 0);
    faces_[0]++;
    const size_t old_size = faces_.size();
    faces_.resize(old_size + num_vertices + 1);  // number of vertices + vertex indices
    faces_[old_size] = static_cast<int>(num_vertices);
    for (size_t it = 0; it < num_vertices; it++) {
      faces_[old_size + 1 + it] = vertex_indices[it];
    }
  }

  void add_face(std::initializer_list<int> vertex_indices) { add_face(vertex_indices.size(), vertex_indices.begin()); }

  /**
   * @brief Return the Minkowski radius used for detection (scaled by the homothety h).
   */
  ONIKA_HOST_DEVICE_FUNC double minkowski() const { return radius_; }

  ONIKA_HOST_DEVICE_FUNC double minkowski(double h) const { return h * minkowski(); }

  /**
   * @brief Set the minkowski radius used for detection.
   * @param radius Minkowsku radius
   */
  void set_radius(const double radius) { radius_ = radius; }

  /**
   * @brief Compute the maximum cutoff radius (distance from origin + Minkowski
   * radius)
   * @return Maximum cutoff radius
   */
  double compute_max_rcut() const {
    const size_t n_vertices = this->get_number_of_vertices();
    double rcut = 0;
    for (size_t vertex_idx = 0; vertex_idx < n_vertices; vertex_idx++) {
      const auto& vertex = this->get_vertex(vertex_idx);
      const double d = norm(vertex) + radius_;
      rcut = std::max(rcut, d);
    }
    assert(rcut != 0);
    return rcut;
  }

  double compute_max_rcut(double h) const { return h * compute_max_rcut(); }
  /**
   * @brief Apply a function to all vertices of the shape (non-const version).
   *
   * @tparam Func Type of the function to apply. Should take a Vec3d reference
   * as first argument.
   * @tparam Args Additional arguments passed to the function
   * @param func Function to apply on each vertex
   * @param args Additional arguments forwarded to func
   */
  template <typename Func, typename... Args>
  void for_all_vertices(Func& func, Args&&... args) {
    const size_t n = this->get_number_of_vertices();
    for (size_t it = 0; it < n; it++) {
      auto& vertex = this->get_vertex(it);
      func(vertex, std::forward<Args>(args)...);
    }
  }

  /**
   * @brief Apply a function to all vertices of the shape (const version).
   *
   * @tparam Func Type of the function to apply. Should take a Vec3d reference
   * as first argument.
   * @tparam Args Additional arguments passed to the function
   * @param func Function to apply on each vertex
   * @param args Additional arguments forwarded to func
   */
  template <typename Func, typename... Args>
  void for_all_vertices(Func& func, Args&&... args) const {
    const size_t n = this->get_number_of_vertices();
    for (size_t it = 0; it < n; it++) {
      auto& vertex = this->get_vertex(it);
      func(vertex, std::forward<Args>(args)...);
    }
  }

  /**
   * @brief Apply a function to all edges of the shape (non-const version).
   *
   * @tparam Func Type of the function to apply. Should take two vertex indices
   * as first arguments.
   * @tparam Args Additional arguments passed to the function
   * @param func Function to apply on each edge
   * @param args Additional arguments forwarded to func
   */
  template <typename Func, typename... Args>
  void for_all_edges(Func& func, Args&&... args) {
    const size_t n_edges = this->get_number_of_edges();
    for (size_t edge_idx = 0; edge_idx < n_edges; edge_idx++) {
      auto [v0, v1] = this->get_edge(edge_idx);
      func(v0, v1, std::forward<Args>(args)...);
    }
  }

  /**
   * @brief Apply a function to all edges of the shape (const version).
   *
   * @tparam Func Type of the function to apply. Should take two vertex indices
   * as first arguments.
   * @tparam Args Additional arguments passed to the function
   * @param func Function to apply on each edge
   * @param args Additional arguments forwarded to func
   */
  template <typename Func, typename... Args>
  void for_all_edges(Func& func, Args&&... args) const {
    const size_t n_edges = this->get_number_of_edges();
    for (size_t edge_idx = 0; edge_idx < n_edges; edge_idx++) {
      auto [v0, v1] = this->get_edge(edge_idx);
      func(v0, v1, std::forward<Args>(args)...);
    }
  }

  /**
   * @brief Apply a function to all faces of the shape (non-const version).
   *
   * @tparam Func Type of the function to apply. Should take face size and
   * pointer to vertex indices as first arguments.
   * @tparam Args Additional arguments passed to the function
   * @param func Function to apply on each face
   * @param args Additional arguments forwarded to func
   */
  template <typename Func, typename... Args>
  void for_all_faces(Func& func, Args&&... args) {
    const size_t n_faces = this->get_number_of_faces();
    for (size_t face_idx = 0; face_idx < n_faces; face_idx++) {
      auto [vertices_ptr, face_size] = this->get_face(face_idx);
      func(face_size, vertices_ptr, std::forward<Args>(args)...);
    }
  }

  /**
   * @brief Apply a function to all faces of the shape (const version).
   *
   * @tparam Func Type of the function to apply. Should take face size and
   * pointer to vertex indices as first arguments.
   * @tparam Args Additional arguments passed to the function
   * @param func Function to apply on each face
   * @param args Additional arguments forwarded to func
   */
  template <typename Func, typename... Args>
  void for_all_faces(Func& func, Args&&... args) const {
    const size_t n_faces = this->get_number_of_faces();
    for (size_t face_idx = 0; face_idx < n_faces; face_idx++) {
      auto [vertices_ptr, face_size] = this->get_face(face_idx);
      func(face_size, vertices_ptr, std::forward<Args>(args)...);
    }
  }

  /**
   * @brief Rescale the shape by a given factor. Volume, I/m, face areas and OBBs are updated.
   * @param scale Scaling factor
   * @param enable_minkowski_rescaling Enable to rescale the minkowski radius
   */
  void rescale(const double scale, const bool enable_minkowski_rescaling) {
    if (enable_minkowski_rescaling) {
      radius_ *= scale;
    }
    auto scale_vertices = [](Vec3d& v, double s) { v = s * v; };
    for_all_vertices(scale_vertices, scale);
    volume_ *= scale * scale * scale;  // 0 stays 0 (mesh)
    inertia_on_mass_ = this->compute_Im(scale);
    finalize();
  }

  /**
   * @brief Deform the shape with non-uniform factors [x, y, z]. Volume, face areas and OBBs are updated, not I/m.
   * @param deformation Vector containing scale factors.
   */
  void deform(const Vec3d& deformation) {
    auto deform_vertices = [](Vec3d& v, const Vec3d& d) {
      v.x = v.x * d.x;
      v.y = v.y * d.y;
      v.z = v.z * d.z;
    };
    for_all_vertices(deform_vertices, deformation);
    volume_ *= deformation.x * deformation.y * deformation.z;
    finalize();
  }

  /**
   * @brief Compute the area of a face (fan triangulation, the face is assumed convex), 0 if it has less than 3
   * vertices.
   * @param face_idx Face index
   */
  double compute_face_area(int face_idx) const {
    auto [vertices_ptr, face_size] = this->get_face(face_idx);
    double surface = 0.0;
    const Vec3d& v0 = vertices_[vertices_ptr[0]];
    for (int j = 1; j < face_size - 1; j++) {
      const Vec3d v1 = vertices_[vertices_ptr[j]] - v0;
      const Vec3d v2 = vertices_[vertices_ptr[j + 1]] - v0;
      surface += 0.5 * norm(cross(v1, v2));
    }
    return surface;
  }

  /**
   * @brief Compute the surface area of the shape.
   * @warning This function use OMP and should not be called in a parallel region.
   * @return Total surface area
   */
  double compute_surface() const {
    double surface = 0.0;
    const int n_faces = this->get_number_of_faces();
#pragma omp parallel for reduction(+ : surface)
    for (int face_idx = 0; face_idx < n_faces; face_idx++) {
      surface += compute_face_area(face_idx);
    }
    return surface;
  }

  /**
   * @brief Compute the surfaces for each face.
   * @warning This function use OMP and should not be called in a parallel region.
   */
  void compute_face_areas() {
    const int n_faces = this->get_number_of_faces();
    face_area_.resize(n_faces);
    for (int face_idx = 0; face_idx < n_faces; face_idx++) {
      if (get_face(face_idx).second < 3) {
        color_log::error("compute_face_areas", "This is not a face (n_vertices<3) in shape " + name_);
      }
    }
#pragma omp parallel for
    for (int face_idx = 0; face_idx < n_faces; face_idx++) {
      face_area_[face_idx] = compute_face_area(face_idx);
    }
  }

  /**
   * @brief Shifts all mesh vertices by a given vector.
   *
   * @param shift The shift vector applied to each vertex.
   */
  void shift_vertices(const Vec3d& shift) {
    auto shift_vertex = [](Vec3d& vertex, const Vec3d& shift) { vertex -= shift; };
    for_all_vertices(shift_vertex, shift);
  }

  // CPU
  /**
   * @brief Finds the face matching a given set of vertex IDs.
   * @param vertices Vertex IDs to identify.
   * @param allow_partial_match If true, also accept a face that is a superset of vertices.
   * @return Matching face ID.
   */
  uint16_t identify_face(std::span<int> vertices, bool allow_partial_match = true) const {
    const auto n_vertices = static_cast<int>(vertices.size());
    const auto n_faces = get_number_of_faces();

    for (uint16_t fid = 0; fid < n_faces; ++fid) {
      auto [data, size] = get_face(fid);
      if (size != n_vertices) {
        continue;
      }

      if (std::is_permutation(data, data + size, vertices.begin(), vertices.end())) {
        return fid;
      }
    }

    if (allow_partial_match) {
      // Looking for partial correspondence.
      for (uint16_t fid = 0; fid < n_faces; ++fid) {
        auto [data, size] = get_face(fid);
        if (size < n_vertices) {
          continue;
        }

        const bool is_subset = std::all_of(vertices.begin(), vertices.end(), [data, size](int v) {
          return std::find(data, data + size, v) != data + size;
        });

        if (is_subset) {
          return fid;
        }
      }
    }

    std::string msg = "Impossible to identify a face in shape: " + name_ + ".\n";
    msg += "Vertices ID are: [ ";
    for (int i = 0; i < n_vertices; i++) {
      msg += std::to_string(vertices[i]) + " ";
    }
    msg += "]";
    color_log::error("shape::identify_face", msg);
    return std::numeric_limits<uint16_t>::max();
  }

  /// OBBTree Section

  /**
   * @brief Build an OBB tree for the shape (faces, edges, vertices).
   *
   * Each face, edge, and vertex is wrapped in an OBBbundle, and then the tree
   * is recursively built. The OBBs are enlarged by the particle radius.
   */
  void buildOBBtree() {
    obbtree_.reset(obbtree_.root);
    std::vector<OBBbundle<subBox>> obb_bundles;
    obb_bundles.reserve(get_number_of_faces() + get_number_of_edges() + get_number_of_vertices());

    // leaves are told apart by their number of points: 1 vertex, 2 edge, >= 3 face
    auto add_bundle = [this, &obb_bundles](size_t isub, const int* vertex_ids, int n_vertices) {
      OBBbundle<subBox> bundle;
      bundle.data.isub = isub;
      bundle.data.nbPoints = n_vertices;
      bundle.points.resize(n_vertices);
      for (int vi = 0; vi < n_vertices; vi++) {
        bundle.points[vi] = vertices_[vertex_ids[vi]];
      }
      bundle.obb = build_OBB(bundle.points, radius_);
      obb_bundles.push_back(std::move(bundle));
    };

    for (int face_idx = 0; face_idx < this->get_number_of_faces(); ++face_idx) {
      auto [vertex_ids, n_vertices] = this->get_face(face_idx);
      add_bundle(face_idx, vertex_ids, n_vertices);
    }
    for (int edge_idx = 0; edge_idx < this->get_number_of_edges(); ++edge_idx) {
      add_bundle(edge_idx, edges_.data() + 2 * edge_idx, 2);
    }
    for (int vert_idx = 0; vert_idx < this->get_number_of_vertices(); ++vert_idx) {
      add_bundle(vert_idx, &vert_idx, 1);
    }

    obbtree_.root = OBBtree<subBox>::recursiveBuild(obbtree_.root, obb_bundles, radius_);
  }

  /// IO Section
  /**
   * @brief Print all vertices of the shape to the logging output. (no * homothety)
   */
  void print_vertices() {
    int vertex_idx = 0;
    auto printer = [&vertex_idx](Vec3d& v) {
      exanb::lout << "Vertex[" << vertex_idx++ << "]: [" << v.x << "," << v.y << "," << v.z << "]" << std::endl;
    };

    exanb::lout << "Number of vertices = " << this->get_number_of_vertices() << std::endl;
    for_all_vertices(printer);
  }

  /**
   * @brief Print all edges of the shape to the logging output.
   */
  void print_edges() {
    int edge_idx = 0;
    auto printer = [&edge_idx](int v0, int v1) {
      exanb::lout << "Edge[" << edge_idx++ << "]: [" << v0 << "," << v1 << "]" << std::endl;
    };

    if (this->get_number_of_edges() == 0) {
      exanb::lout << "No edges" << std::endl;
    } else {
      exanb::lout << "Number of edges = " << this->get_number_of_edges() << std::endl;
      for_all_edges(printer);
    }
  }

  /**
   * @brief Print all faces of the shape to the logging output.
   */
  void print_faces() {
    int face_idx = 0;
    auto printer = [&face_idx](int n_vertices, int* vertex_indices) {
      exanb::lout << "Face[" << face_idx++ << "]: ";
      for (int i = 0; i < n_vertices; i++) {
        exanb::lout << vertex_indices[i];
        if (i < n_vertices - 1) exanb::lout << ", ";
      }
      exanb::lout << std::endl;
    };

    if (this->get_number_of_faces() == 0) {
      exanb::lout << "No faces" << std::endl;
    } else {
      exanb::lout << "Number of faces = " << this->get_number_of_faces() << std::endl;
      for_all_faces(printer);
    }
  }

  /**
   * @brief Print full shape information (name, radius, inertia, volume) and all
   * vertices, edges, and faces.
   */
  inline void print() {
    exanb::lout << std::endl;
    exanb::lout << "======= Shape Configuration =====" << std::endl;
    exanb::lout << "Shape Name        = " << this->name_ << std::endl;
    exanb::lout << "Shape Radius      = " << this->radius_ << std::endl;
    exanb::lout << "Shape I/m         = [" << this->inertia_on_mass_ << "]" << std::endl;
    exanb::lout << "Shape Volume      = " << this->volume_ << std::endl;
    print_vertices();
    print_edges();
    print_faces();
    exanb::lout << "=================================" << std::endl << std::endl;
  }

  /**
   * @brief Export the shape to a Paraview-compatible VTK file (name_.vtk).
   */
  inline void write_paraview() const {
    exanb::ldbg << " writting paraview for shape " << this->name_ << std::endl;
    write_vtk(name_ + ".vtk", Vec3d{0, 0, 0}, Quaternion{1, 0, 0, 0}, true);
  }

  /**
   * @brief Export the shape at a given timestep (position + orientation) to
   * Paraview.
   * @param path Output directory.
   * @param timestep Current timestep (used in filename).
   * @param center Translation vector of the shape.
   * @param quat Orientation quaternion of the shape.
   * @param basename File name prefix, the shape name if empty.
   */
  inline void write_move_paraview(const std::string& path, int timestep, const Vec3d& center, const Quaternion& quat,
                                  const std::string& basename = "") const {
    const std::string time = std::to_string(timestep);
    exanb::ldbg << " writting paraview for shape " << this->name_ << " timestep: " << time << std::endl;
    write_vtk(path + (basename.empty() ? name_ : basename) + "_" + time + ".vtk", center, quat, false);
  }

 private:
  /// @brief Write the shape placed at (center, quat) as VTK polydata (edges as lines if with_edges).
  void write_vtk(const std::string& name, const Vec3d& center, const Quaternion& quat, bool with_edges) const {
    std::ofstream out(name);
    if (!out) {
      color_log::error("Shape::write_vtk", "Impossible to create the output file: " + name, false);
      return;
    }
    out << "# vtk DataFile Version 3.0" << std::endl;
    out << name_ << std::endl;
    out << "ASCII" << std::endl;
    out << "DATASET POLYDATA" << std::endl;
    out << "POINTS " << this->get_number_of_vertices() << " float" << std::endl;
    for (int i = 0; i < this->get_number_of_vertices(); i++) {
      const Vec3d v = center + quat * get_vertex(i);
      out << v.x << " " << v.y << " " << v.z << std::endl;
    }
    out << std::endl;

    // shapes without faces (e.g. segments) are drawn by their edges
    const int nf = this->get_number_of_faces();
    const int ne = this->get_number_of_edges();
    if ((with_edges || nf == 0) && ne > 0) {
      out << "LINES " << ne << " " << 3 * ne << std::endl;
      for (int i = 0; i < ne; i++) {
        auto [a, b] = get_edge(i);
        out << "2 " << a << " " << b << std::endl;
      }
      out << std::endl;
    }

    if (nf == 0) {
      return;  // VTK readers reject "POLYGONS 0 0"
    }
    // faces_ = [n_faces, n0, ids0..., n1, ids1...]: the polygon table is faces_ without its first element
    out << "POLYGONS " << nf << " " << faces_.size() - 1 << std::endl;
    for (int i = 0; i < nf; i++) {
      auto [data, size] = get_face(i);
      out << size;
      for (int it = 0; it < size; it++) {
        out << " " << data[it];
      }
      out << std::endl;
    }
  }
};
};  // namespace exaDEM

#include <exaDEM/shape_prepro.hpp>
#include <exaDEM/basic_type.hpp>
