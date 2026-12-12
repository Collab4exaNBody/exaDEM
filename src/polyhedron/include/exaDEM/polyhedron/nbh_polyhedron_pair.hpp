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

#include <exaDEM/basic_types.hpp>
#include <exaDEM/interaction/placeholder_interaction.hpp>
#include <exaDEM/polyhedron/vertices.hpp>
#include <exaDEM/shape.hpp>
#include <exaDEM/shape_detection.hpp>
#include <exaDEM/basic_type.hpp>

#include <utility>
#include <vector>

namespace exaDEM {

/** @brief Axis-aligned box of the segment [v0, v1], enlarged by r. */
ONIKA_HOST_DEVICE_FUNC inline OBB segment_box(const Vec3d& v0, const Vec3d& v1, double r) {
  OBB res;
  res.center = 0.5 * (v0 + v1);
  res.extent = {0.5 * fabs(v1.x - v0.x), 0.5 * fabs(v1.y - v0.y), 0.5 * fabs(v1.z - v0.z)};
  res.enlarge(r);
  return res;
}

/**
 * @brief Per-particle data needed to detect the interactions between two polyhedra.
 */
struct PolyhedronPairSide {
  uint64_t id_;                  ///< particle id
  uint32_t cell_;                ///< cell index
  uint16_t p_;                   ///< particle position in its cell
  Vec3d r_;                      ///< position (already transformed if the domain is deformed)
  Quaternion orient_;            ///< orientation
  double h_;                     ///< homothety
  const shape* shp_;             ///< shape
  ParticleVertexView vertices_;  ///< vertex positions (precomputed by compute_vertices)
};

/**
 * @brief Detects the potential contacts (VV, VE, VF, EE) between two polyhedra and registers them through
 * add_contact(item, sub_i, sub_j). a -> b interactions have swap_ = false, b -> a interactions (VE, VF) swap_ = true.
 * item.pair_.ghost_ is set by the caller.
 * @return false if the OBBs of the two polyhedra do not intersect.
 */
template <typename Func>
inline bool add_polyhedron_pair_interactions(PolyhedronPairSide& a, PolyhedronPairSide& b, const double rVerlet,
                                             PlaceholderInteraction& item, Func& add_contact) {
  const shape* const shp = a.shp_;
  const shape* const shp_nbh = b.shp_;
  const double hi = a.h_;
  const double h_nbh = b.h_;
  ParticleVertexView& vertices_a = a.vertices_;
  ParticleVertexView& vertices_b = b.vertices_;

  // Eliminate if two polyhedra are two far away if there is not intersection between their OBBs.
  OBB obb_i = compute_obb(shp->obb_, a.r_, a.orient_, hi);
  OBB obb_j = compute_obb(shp_nbh->obb_, b.r_, b.orient_, h_nbh);

  obb_i.enlarge(0.5 * rVerlet);
  obb_j.enlarge(0.5 * rVerlet);

  if (!obb_i.intersect(obb_j)) {
    return false;
  }

  obb_i.enlarge(0.5 * rVerlet);
  obb_j.enlarge(0.5 * rVerlet);

  // particle i (id, cell id, particle position, sub vertex)
  auto& pi = item.i();
  // particle j (id, cell id, particle position, sub vertex)
  auto& pj = item.j();

  pi.id_ = a.id_;
  pi.p_ = a.p_;
  pi.cell_ = a.cell_;

  pj.id_ = b.id_;
  pj.p_ = b.p_;
  pj.cell_ = b.cell_;

  const int nv = shp->get_number_of_vertices();
  const int ne = shp->get_number_of_edges();
  const int nf = shp->get_number_of_faces();
  const int nv_nbh = shp_nbh->get_number_of_vertices();
  const int ne_nbh = shp_nbh->get_number_of_edges();
  const int nf_nbh = shp_nbh->get_number_of_faces();

#define PARAMETERS_SWAP_FALSE rVerlet, vertices_a, hi, i, shp, vertices_b, h_nbh, j, shp_nbh
#define PARAMETERS_SWAP_TRUE rVerlet, vertices_b, h_nbh, j, shp_nbh, vertices_a, hi, i, shp

  // exclude possibilities with obb
  item.pair_.swap_ = false;
  for (int i = 0; i < nv; i++) {
    auto vi = vertices_a[i];
    OBB obbvi;
    obbvi.center = {vi.x, vi.y, vi.z};
    obbvi.enlarge(shp->minkowski(hi));
    if (obb_j.intersect(obbvi)) {
      item.pair_.type_ = InteractionTypeId::VertexVertex;
      for (int j = 0; j < nv_nbh; j++) {
        if (filter_vertex_vertex(PARAMETERS_SWAP_FALSE)) {
          add_contact(item, i, j);
        }
      }
      item.pair_.type_ = InteractionTypeId::VertexEdge;
      for (int j = 0; j < ne_nbh; j++) {
        if (filter_vertex_edge(PARAMETERS_SWAP_FALSE)) {
          add_contact(item, i, j);
        }
      }

      item.pair_.type_ = InteractionTypeId::VertexFace;
      for (int j = 0; j < nf_nbh; j++) {
        if (filter_vertex_face(PARAMETERS_SWAP_FALSE)) {
          add_contact(item, i, j);
        }
      }
    }
  }

  item.pair_.type_ = InteractionTypeId::EdgeEdge;
  for (int i = 0; i < ne; i++) {
    auto [e0, e1] = shp->get_edge(i);
    if (!obb_j.intersect(segment_box(vertices_a[e0], vertices_a[e1], shp->minkowski(hi)))) {
      continue;
    }
    for (int j = 0; j < ne_nbh; j++) {
      if (filter_edge_edge(PARAMETERS_SWAP_FALSE)) {
        add_contact(item, i, j);
      }
    }
  }

  // interaction of from particle j to particle i
  item.pair_.swap_ = true;
  pj.cell_ = a.cell_;
  pj.id_ = a.id_;
  pj.p_ = a.p_;

  pi.cell_ = b.cell_;
  pi.id_ = b.id_;
  pi.p_ = b.p_;

  for (int j = 0; j < nv_nbh; j++) {
    auto vj = vertices_b[j];
    OBB obbvj;
    obbvj.center = {vj.x, vj.y, vj.z};
    obbvj.enlarge(shp_nbh->minkowski(h_nbh));

    if (obb_i.intersect(obbvj)) {
      item.pair_.type_ = InteractionTypeId::VertexEdge;
      for (int i = 0; i < ne; i++) {
        if (filter_vertex_edge(PARAMETERS_SWAP_TRUE)) {
          add_contact(item, j, i);
        }
      }

      item.pair_.type_ = InteractionTypeId::VertexFace;
      for (int i = 0; i < nf; i++) {
        if (filter_vertex_face(PARAMETERS_SWAP_TRUE)) {
          add_contact(item, j, i);
        }
      }
    }
  }
#undef PARAMETERS_SWAP_FALSE
#undef PARAMETERS_SWAP_TRUE
  return true;
}
/**
 * @brief Same as add_polyhedron_pair_interactions, the candidate sub-elements being given by the intersection of the
 * OBB trees of the two shapes (see enable_obb_tree). `intersections` is a reusable buffer.
 */
template <typename Func>
inline void add_polyhedron_pair_interactions_obb_tree(PolyhedronPairSide& a, PolyhedronPairSide& b,
                                                      const double rVerlet, PlaceholderInteraction& item,
                                                      Func& add_contact,
                                                      std::vector<std::pair<subBox, subBox>>& intersections) {
  const shape* const shp = a.shp_;
  const shape* const shp_nbh = b.shp_;
  const double h = a.h_;
  const double h_nbh = b.h_;
  ParticleVertexView& vertices_a = a.vertices_;
  ParticleVertexView& vertices_b = b.vertices_;

  const Quaternion QAconj = get_conjugated(a.orient_);
  const Vec3d posB_relativeTo_posA = QAconj * (b.r_ - a.r_);
  const Quaternion QB_relativeTo_QA = hamilton_product(QAconj, b.orient_);

  intersections.clear();
  OBBtree<subBox>::TreeIntersectionIds(shp->obbtree_.root, shp_nbh->obbtree_.root, intersections, h, h_nbh,
                                       0.5 * rVerlet, posB_relativeTo_posA, QB_relativeTo_QA);

  auto& pi = item.i();
  auto& pj = item.j();
  // a -> b (swap_ = false) or b -> a (swap_ = true)
  auto set_direction = [&](bool swap) {
    PolyhedronPairSide& owner = swap ? b : a;
    PolyhedronPairSide& partner = swap ? a : b;
    item.pair_.swap_ = swap;
    pi.id_ = owner.id_;
    pi.p_ = owner.p_;
    pi.cell_ = owner.cell_;
    pj.id_ = partner.id_;
    pj.p_ = partner.p_;
    pj.cell_ = partner.cell_;
  };

#define PARAMETERS_SWAP_FALSE rVerlet, vertices_a, h, i, shp, vertices_b, h_nbh, j, shp_nbh
#define PARAMETERS_SWAP_TRUE rVerlet, vertices_b, h_nbh, j, shp_nbh, vertices_a, h, i, shp
  for (const auto& [box_i, box_j] : intersections) {
    const size_t i = box_i.isub;
    const size_t j = box_j.isub;
    const int ni = box_i.nbPoints;  // 1: vertex, 2: edge, >= 3: face
    const int nj = box_j.nbPoints;
    if (ni == 1) {
      set_direction(false);
      if (nj == 1) {
        item.pair_.type_ = InteractionTypeId::VertexVertex;
        if (filter_vertex_vertex(PARAMETERS_SWAP_FALSE)) add_contact(item, i, j);
      } else if (nj == 2) {
        item.pair_.type_ = InteractionTypeId::VertexEdge;
        if (filter_vertex_edge(PARAMETERS_SWAP_FALSE)) add_contact(item, i, j);
      } else {
        item.pair_.type_ = InteractionTypeId::VertexFace;
        if (filter_vertex_face(PARAMETERS_SWAP_FALSE)) add_contact(item, i, j);
      }
    } else if (ni == 2 && nj == 1) {
      set_direction(true);
      item.pair_.type_ = InteractionTypeId::VertexEdge;
      if (filter_vertex_edge(PARAMETERS_SWAP_TRUE)) add_contact(item, j, i);
    } else if (ni == 2 && nj == 2) {
      set_direction(false);
      item.pair_.type_ = InteractionTypeId::EdgeEdge;
      if (filter_edge_edge(PARAMETERS_SWAP_FALSE)) add_contact(item, i, j);
    } else if (ni >= 3 && nj == 1) {
      set_direction(true);
      item.pair_.type_ = InteractionTypeId::VertexFace;
      if (filter_vertex_face(PARAMETERS_SWAP_TRUE)) add_contact(item, j, i);
    }
  }
#undef PARAMETERS_SWAP_FALSE
#undef PARAMETERS_SWAP_TRUE
}
}  // namespace exaDEM
