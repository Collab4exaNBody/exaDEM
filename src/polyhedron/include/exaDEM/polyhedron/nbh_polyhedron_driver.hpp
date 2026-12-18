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

#include <exaDEM/drivers.hpp>
#include <exaDEM/polyhedron/vertices.hpp>
#include <exaDEM/shape_detection.hpp>
#include <exaDEM/shape_detection_driver.hpp>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
static_assert(InteractionTypeId::vertex_driver(DRIVER_TYPE::CYLINDER) == InteractionTypeId::VertexCylinder);
static_assert(InteractionTypeId::vertex_driver(DRIVER_TYPE::SURFACE) == InteractionTypeId::VertexSurface);
static_assert(InteractionTypeId::vertex_driver(DRIVER_TYPE::BALL) == InteractionTypeId::VertexBall);

/**
 * @brief Add interactions between particles and a driver defined by an RShape driver.
 *
 * This function detects contacts between all particles (vertices, edges, faces)
 * and the primitives (vertices, edges, faces) of a driver mesh. It relies on
 * Oriented Bounding Boxes (OBB) for broad-phase filtering and then applies
 * fine-grained filters for vertex-vertex, vertex-edge, vertex-face, edge-edge,
 * edge-vertex, and face-vertex interactions.
 *
 * @tparam Func   Functor type used to register contacts
 *                (signature: void(size_t pid, Interaction&, int sub_i, int sub_j)).
 *
 * @param mesh        RShape driver containing geometry and precomputed OBBs.
 * @param cell_a      Index of the mesh grid cell to process (must be < driver.grid_indexes_.size()).
 * @param add_contact Functor used to register detected contacts.
 * @param item        Reusable interaction object (fields are updated during processing).
 * @param n_particles Number of particles to process.
 * @param rVerlet     Verlet radius (distance threshold for contact detection).
 * @param type        Array mapping particle index -> type id.
 * @param id          Array of unique particle identifiers.
 * @param rx, ry, rz  Arrays of particle positions.
 * @param vertices    Vertex field storing per-particle vertex positions.
 * @param type        Array of particle homoethety.
 * @param orient      Array of particle orientations (as quaternions).
 * @param shps        Shape container indexed by particle type.
 *
 * @note The interaction type is encoded in `item.type`:
 *       - 7 : particle-vertex vs driver-vertex
 *       - 8 : particle-vertex vs driver-edge
 *       - 9 : particle-vertex vs driver-face
 *       - 10: particle-edge vs driver-edge
 *       - 11: particle-edge vs driver-vertex
 *       - 12: particle-face vs driver-vertex
 */
template <typename Func>
ONIKA_HOST_DEVICE_FUNC inline void add_driver_interaction(
    RShapeDriver& driver, size_t cell_a, Func& add_contact, PlaceholderInteraction& item, const size_t n_particles,
    const double rVerlet, const exanb::ParticleTypeInt* __restrict__ type, const uint64_t* __restrict__ id,
    const double* __restrict__ rx, const double* __restrict__ ry, const double* __restrict__ rz, VertexField& vertices,
    const double* __restrict__ homothety, const Quaternion* __restrict__ orient, const shape* shps) {
  using onika::cuda::vector_data;
  using onika::cuda::vector_size;
  constexpr double dhomothety = 1.0;
#define __particle__ vertices_i, hi, i, shpi
#define __driver__ dvertices, dhomothety, idx, &driver.shp_

  // Get info from the rshape driver.
  const Vec3d* dvertices = vector_data(driver.vertices_);
  const RShapeDriverCellAccessor grid_rshape_driver_accessor(cell_a, driver.grid_indexes_);

  // Fast exit if the grid cell does not contain any driver primitive (vertex, edge, face).
  if (grid_rshape_driver_accessor.rshape_nv_ == 0 && grid_rshape_driver_accessor.rshape_ne_ == 0 &&
      grid_rshape_driver_accessor.rshape_nf_ == 0) {
    return;
  }

  // Get OBBs from rshape mesh
  auto& rshape_shp = driver.shp_;
  OBB* __restrict__ rshape_obb_vertices = onika::cuda::vector_data(rshape_shp.obb_vertices_);
  OBB* __restrict__ rshape_obb_edges = vector_data(rshape_shp.obb_edges_);
  [[maybe_unused]] OBB* __restrict__ rshape_obb_faces = vector_data(rshape_shp.obb_faces_);

  // particle i (id, cell id, particle position, sub vertex)
  auto& pi = item.i();

  for (size_t p = 0; p < n_particles; p++) {
    Vec3d r = {rx[p], ry[p], rz[p]};  // position
    double hi = homothety[p];
    ParticleVertexView vertices_i = {p, vertices};
    const Quaternion& orient_i = orient[p];
    pi.p_ = p;
    pi.id_ = id[p];
    auto ti = type[p];
    const shape* const shpi = &shps[ti];
    const size_t nv = shpi->get_number_of_vertices();
    const size_t ne = shpi->get_number_of_edges();
    const size_t nf = shpi->get_number_of_faces();

    // Compute particle OBB
    OBB obb_i = compute_obb(shpi->obb_, r, orient_i, hi);
    obb_i.enlarge(rVerlet);

    // Note:
    // loop i = particle p
    // loop j = rshape mesh
    for (size_t i = 0; i < nv; i++) {
      OBB obb_v_i;
      obb_v_i.center = vertices_i[i];
      obb_v_i.enlarge(rVerlet + shpi->minkowski(hi));

      // convention: 7 for vertex-vertex interaction between particle and rshape driver.
      item.pair_.type_ = InteractionTypeId::VertexRshapeDriverVertex;
      pi.sub_ = i;
      for (size_t j = 0; j < grid_rshape_driver_accessor.rshape_nv_; j++) {
        size_t idx = grid_rshape_driver_accessor.grid_id_vertices_[j];
        if (filter_vertex_vertex(rVerlet, __particle__, __driver__)) {
          add_contact(item, i, idx);
        }
      }
      // convention: 8 for vertex-edge interaction between particle and rshape driver.
      item.pair_.type_ = InteractionTypeId::VertexRshapeDriverEdge;
      for (size_t j = 0; j < grid_rshape_driver_accessor.rshape_ne_; j++) {
        size_t idx = grid_rshape_driver_accessor.grid_id_edges_[j];
        if (filter_vertex_edge(rVerlet, __particle__, __driver__)) {
          add_contact(item, i, idx);
        }
      }
      // convention: 9 for vertex-face interaction between particle and rshape driver.
      item.pair_.type_ = InteractionTypeId::VertexRshapeDriverFace;
      for (size_t j = 0; j < grid_rshape_driver_accessor.rshape_nf_; j++) {
        size_t idx = grid_rshape_driver_accessor.grid_id_faces_[j];
        const OBB& obb_f_rshape_j = rshape_obb_faces[idx];
        if (obb_f_rshape_j.intersect(obb_v_i)) {
          if (filter_vertex_face(rVerlet, __particle__, __driver__)) {
            add_contact(item, i, idx);
          }
        }
      }
    }

    // convention: 10 for edge-edge interaction between particle and rshape driver.
    // loop j outside: the OBB test of a driver edge is shared by all the edges of the particle
    item.pair_.type_ = InteractionTypeId::EdgeRshapeDriverEdge;
    for (size_t j = 0; j < grid_rshape_driver_accessor.rshape_ne_; j++) {
      const size_t idx = grid_rshape_driver_accessor.grid_id_edges_[j];
      if (!rshape_obb_edges[idx].intersect(obb_i)) {
        continue;
      }
      for (size_t i = 0; i < ne; i++) {
        if (filter_edge_edge(rVerlet, __particle__, __driver__)) {
          add_contact(item, i, idx);
        }
      }
    }

    // Note:
    // loop i = particle
    // loop j = rshape driver
    for (size_t j = 0; j < grid_rshape_driver_accessor.rshape_nv_; j++) {
      const size_t idx = grid_rshape_driver_accessor.grid_id_vertices_[j];
      // rejects vertices that are too far from the rshape mesh.
      const OBB& obb_v_rshape_j = rshape_obb_vertices[idx];
      if (!obb_v_rshape_j.intersect(obb_i)) {
        continue;
      }
      // convention: 11 for edge-vertex interaction between particle and rshape driver.
      item.pair_.type_ = InteractionTypeId::EdgeRshapeDriverVertex;
      for (size_t i = 0; i < ne; i++) {
        if (filter_vertex_edge(rVerlet, __driver__, __particle__)) {
          add_contact(item, i, idx);
        }
      }

      // convention: 12 for face-vertex interaction between particle and rshape driver.
      item.pair_.type_ = InteractionTypeId::FaceRshapeDriverVertex;
      for (size_t i = 0; i < nf; i++) {
        if (filter_vertex_face(rVerlet, __driver__, __particle__)) {
          add_contact(item, i, idx);
        }
      }
    }
  }  // end loop p
#undef __particle__
#undef __driver__
}  // end funcion

/**
 * @brief Add interactions between particles and a driver (boundary or external object).
 *
 * This function loops over all particles, fetches their associated shape,
 * and tests each vertex against the given driver to determine if a contact
 * should be created. If a contact is detected, the provided functor
 * `add_contact` is invoked with the corresponding interaction data.
 *
 * @tparam DriverT   Type of the driver (e.g., surface, ball, cylinder).
 * @tparam Func      Functor type used to register a contact (signature: void(size_t, Interaction&, int, int)).
 *
 * @param driver      Reference to the driver instance.
 * @param add_contact Functor used to register new contacts.
 * @param item        Reusable interaction object (its fields p_i and id_i are updated).
 * @param n_particles Total number of particles.
 * @param rVerlet     Verlet radius (tolerance distance for contact detection).
 * @param type        Pointer to array mapping particle index -> type id.
 * @param id          Pointer to array of unique particle ids.
 * @param vertices    Vertex field storing particle vertex positions.
 * @param shps        Shape container indexed by particle type.
 */
template <typename DriverT, typename Func>
ONIKA_HOST_DEVICE_FUNC inline void add_driver_interaction(
    DriverT& driver, Func& add_contact, PlaceholderInteraction& item, const size_t n_particles, const double rVerlet,
    const exanb::ParticleTypeInt* __restrict__ type, const uint64_t* __restrict__ id, VertexField& vertices,
    const double* __restrict__ homothety, const shape* const shps) {
  constexpr int DRIVER_VERTEX_SUB_IDX = -1;  // Convention
  auto& pi = item.i();                       // particle i (id, cell id, particle position, sub vertex)

  for (size_t pid = 0; pid < n_particles; pid++) {
    pi.p_ = pid;
    pi.id_ = id[pid];
    const double h = homothety[pid];
    ParticleVertexView vertex_view = {pid, vertices};

    const shape* const shp = &shps[type[pid]];
    assert(shp != nullptr);
    int num_vertices = shp->get_number_of_vertices();
    for (int vertex_index = 0; vertex_index < num_vertices; vertex_index++) {
      if (filter_vertex_driver(driver, rVerlet, vertex_view, h, vertex_index, shp)) {
        add_contact(item, vertex_index, DRIVER_VERTEX_SUB_IDX);
      }
    }
  }
}
}  // namespace exaDEM
