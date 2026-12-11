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
#include <exaDEM/shape_detection_core.hpp>
#include <exaDEM/type/contact.hpp>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
// Conventions:
// - vai / vaj: vertex arrays of the shapes i / j, already placed (vai[k] is the position of the vertex k),
// - hi / hj: homotheties, i / j: index of the vertex, edge or face, shpi / shpj: shapes.
// - "sphere" versions: a sphere (pi, radius) against the shape j placed at (pj, hj, oj).

/********************/
/* Vertex - Vertex  */
/********************/

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_vertex(const double rVerlet, const VecI& vai, const double hi,
                                                        const int i, const shape* shpi, const VecJ& vaj,
                                                        const double hj, const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_vertices());
  assert(j < shpj->get_number_of_vertices());
  return filter_vertex_vertex(rVerlet, vai[i], shpi->minkowski(hi), vaj[j], shpj->minkowski(hj));
}

// sphere (pi, ri) against the vertex j of radius rj
template <typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_vertex_v2(const double rVerlet, const Vec3d& pi, const double ri,
                                                           const VecJ& vaj, const double rj, const int j) {
  return filter_vertex_vertex(rVerlet, pi, ri, vaj[j], rj);
}

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_vertex(const VecI& vai, const double hi, const int i,
                                                              const shape* shpi, const VecJ& vaj, const double hj,
                                                              const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_vertices());
  assert(j < shpj->get_number_of_vertices());
  return detection_vertex_vertex_core(vai[i], shpi->minkowski(hi), vaj[j], shpj->minkowski(hj));
}

// sphere
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_vertex(const Vec3d& pi, const double radius, const Vec3d& pj,
                                                              const double hj, const int j, const shape* shpj,
                                                              const Quaternion& oj) {
  return detection_vertex_vertex_core(pi, radius, shpj->get_vertex(j, pj, hj, oj), shpj->minkowski(hj));
}

/*****************/
/* Vertex - Edge */
/*****************/

// sphere (or vertex) vi of radius ri against the edge j
template <typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_edge(const double rVerlet, const Vec3d& vi, const double ri,
                                                      const VecJ& vaj, const double hj, const int j,
                                                      const shape* shpj) {
  assert(j < shpj->get_number_of_edges());
  auto [first, second] = shpj->get_edge(j);
  return filter_vertex_edge_core(rVerlet, vi, ri, vaj[first], vaj[second], shpj->minkowski(hj));
}

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_edge(const double rVerlet, const VecI& vai, const double hi,
                                                      const int i, const shape* shpi, const VecJ& vaj, const double hj,
                                                      const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_vertices());
  return filter_vertex_edge(rVerlet, vai[i], shpi->minkowski(hi), vaj, hj, j, shpj);
}

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_edge(const VecI& vai, const double hi, const int i,
                                                            const shape* shpi, const VecJ& vaj, const double hj,
                                                            const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_vertices());
  assert(j < shpj->get_number_of_edges());
  auto [first, second] = shpj->get_edge(j);
  return detection_vertex_edge_core(vai[i], shpi->minkowski(hi), vaj[first], vaj[second], shpj->minkowski(hj));
}

// sphere
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_edge(const Vec3d& pi, const double radius, const Vec3d& pj,
                                                            const double hj, const int j, const shape* shpj,
                                                            const Quaternion& oj) {
  assert(j < shpj->get_number_of_edges());
  auto [first, second] = shpj->get_edge(j);
  const Vec3d vf = shpj->get_vertex(first, pj, hj, oj);
  const Vec3d vs = shpj->get_vertex(second, pj, hj, oj);
  return detection_vertex_edge_core(pi, radius, vf, vs, shpj->minkowski(hj));
}

/*****************/
/* Vertex - Face */
/*****************/

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_face(const double rVerlet, const VecI& vai, const double hi,
                                                      const int i, const shape* shpi, const VecJ& vaj, const double hj,
                                                      const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_vertices());
  assert(j < shpj->get_number_of_faces());
  return filter_vertex_face(rVerlet, vai[i], shpi->minkowski(hi), vaj, hj, j, shpj);
}

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_face(const VecI& vai, const double hi, const int i,
                                                            const shape* shpi, const VecJ& vaj, const double hj,
                                                            const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_vertices());
  assert(j < shpj->get_number_of_faces());
  return detection_vertex_face_core(vai[i], shpi->minkowski(hi), vaj, hj, j, shpj);
}

// sphere
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_face(const Vec3d& pi, const double radius, const Vec3d& pj,
                                                            const double hj, const int j, const shape* shpj,
                                                            const Quaternion& oj) {
  assert(j < shpj->get_number_of_faces());
  return detection_vertex_face_core(pi, radius, TransformedVertices{shpj, pj, hj, oj}, hj, j, shpj);
}

/***************/
/* Edge - Edge */
/***************/

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline bool filter_edge_edge(const double rVerlet, const VecI& vai, const double hi, const int i,
                                                    const shape* shpi, const VecJ& vaj, const double hj, const int j,
                                                    const shape* shpj) {
  assert(i < shpi->get_number_of_edges());
  assert(j < shpj->get_number_of_edges());
  auto [fi, si] = shpi->get_edge(i);
  auto [fj, sj] = shpj->get_edge(j);
  return filter_edge_edge_core(rVerlet, vai[fi], vai[si], shpi->minkowski(hi), vaj[fj], vaj[sj], shpj->minkowski(hj));
}

template <typename VecI, typename VecJ>
ONIKA_HOST_DEVICE_FUNC inline contact detection_edge_edge(const VecI& vai, const double hi, const int i,
                                                          const shape* shpi, const VecJ& vaj, const double hj,
                                                          const int j, const shape* shpj) {
  assert(i < shpi->get_number_of_edges());
  assert(j < shpj->get_number_of_edges());
  auto [fi, si] = shpi->get_edge(i);
  auto [fj, sj] = shpj->get_edge(j);
  return detection_edge_edge_core(vai[fi], vai[si], shpi->minkowski(hi), vaj[fj], vaj[sj], shpj->minkowski(hj));
}

#define __params__                                                                                                \
  const VertexType &vai, const double hi, const int i, const shape *shpi, const VertexType &vaj, const double hj, \
      const int j, const shape *shpj
#define __params__use__ vai, hi, i, shpi, vaj, hj, j, shpj
template <int INTERACTION_TYPE>
struct detect {};
template <>
struct detect<0> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_vertex(__params__use__);
  }
};
template <>
struct detect<1> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_edge(__params__use__);
  }
};
template <>
struct detect<2> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_face(__params__use__);
  }
};
template <>
struct detect<3> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_edge_edge(__params__use__);
  }
};
#undef __params__
#undef __params__use__

/** This part concerns detection between particles and “RShape drivers”.  **/
#define __params__                                                                                         \
  const VertexType &pi, const double hi, const int i, const shape *shpi, const Vec3d *pj, const double hj, \
      const int j, const shape *shpj
#define __params__sph__                                                                               \
  const Vec3d &pi, const double ri, const Vec3d &pj, const double hj, const int j, const shape *shpj, \
      const Quaternion &oj
#define __params__use__ pi, hi, i, shpi, pj, hj, j, shpj
#define __params__use__inv__ pj, hj, j, shpj, pi, hi, i, shpi
#define __params__use__sph__ pi, ri, pj, hj, j, shpj, oj
template <>
struct detect<7> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_vertex(__params__use__);
  }  // polyhedron
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__sph__) const {
    return detection_vertex_vertex(__params__use__sph__);
  }  // sphere
};
template <>
struct detect<8> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_edge(__params__use__);
  }  // polyhedron
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__sph__) const {
    return detection_vertex_edge(__params__use__sph__);
  }  // sphere
};
template <>
struct detect<9> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_face(__params__use__);
  }  // polyhedron
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__sph__) const {
    return detection_vertex_face(__params__use__sph__);
  }  // sphere
};
template <>
struct detect<10> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_edge_edge(__params__use__);
  }
};
template <>
struct detect<11> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_edge(__params__use__inv__);
  }
};
template <>
struct detect<12> {
  template <typename VertexType>
  ONIKA_HOST_DEVICE_FUNC inline contact operator()(__params__) const {
    return detection_vertex_face(__params__use__inv__);
  }
};
#undef __params__
#undef __params__sph__
#undef __params__use__
#undef __params__use__inv__
#undef __params__use__sph__
}  // namespace exaDEM
