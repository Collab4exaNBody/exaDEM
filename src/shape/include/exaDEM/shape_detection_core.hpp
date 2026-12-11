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
#include <onika/math/basic_types_operators.h>

#include <cmath>
#include <exaDEM/normalize.hpp>
#include <exaDEM/shape.hpp>
#include <exaDEM/type/contact.hpp>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {

/**
 * @brief Vertices of a shape placed at position p, with homothety h and orientation q.
 * Can be used everywhere a vertex array (vertices[i]) is expected.
 */
struct TransformedVertices {
  const shape* shp;
  Vec3d p;
  double h;
  Quaternion q;
  ONIKA_HOST_DEVICE_FUNC inline Vec3d operator[](int i) const { return shp->get_vertex(i, p, h, q); }
};

/********************/
/* Vertex - Vertex  */
/********************/

/**
 * @brief Filters vertex-vertex interactions based on a specified Verlet radius.
 * @return True if the distance between the vertices is less than or equal to
 * the Verlet radius + shape radii, false otherwise.
 */
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_vertex(const double rVerlet, const Vec3d& vi, double ri,
                                                        const Vec3d& vj, double rj) {
  const double R = ri + rj + rVerlet;
  const Vec3d dist = vi - vj;
  return dot(dist, dist) <= R * R;
}

// Returns: if there is a contact, interpenetration value, normal vector, and the contact position
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_vertex_core(const Vec3d& pi, double ri, const Vec3d& pj,
                                                                   double rj) {
  const Vec3d dist = pi - pj;
  const double dist_norm = norm(dist);
  const double dn = dist_norm - (ri + rj);
  const Vec3d n = dist / dist_norm;
  const Vec3d contact_position = pi - n * (ri + 0.5 * dn);
  return {dn < 0, dn, n, contact_position};
}

/*****************/
/* Vertex - Edge */
/*****************/

/**
 * @brief Projection of vi on the line (vf, vs).
 * @param r Output: abscissa of the projection, 0 at vf and 1 at vs.
 * @return Vector from the projection to vi.
 */
ONIKA_HOST_DEVICE_FUNC inline Vec3d vertex_edge_distance(const Vec3d& vi, const Vec3d& vf, const Vec3d& vs, double& r) {
  const Vec3d distfs = vs - vf;
  const Vec3d distfi = vi - vf;
  r = dot(distfs, distfi) / dot(distfs, distfs);
  return distfi - distfs * r;
}

ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_edge_core(const double rVerlet, const Vec3d& vi, const double ri,
                                                           const Vec3d& vf, const Vec3d& vs, const double rj) {
  double r;
  const Vec3d dist = vertex_edge_distance(vi, vf, vs, r);
  if (r < -rVerlet || r > 1.0 + rVerlet) {
    return false;
  }
  const double Rmax = ri + rj + rVerlet;
  return dot(dist, dist) < Rmax * Rmax;
}

/**
 * @brief Detects the contact between a vertex vi (radius ri) and an edge [vf, vs] (radius rj).
 * @return contact (is_contact, dn, normal from the edge to the vertex, contact position).
 */
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_edge_core(const Vec3d& vi, const double ri, const Vec3d& vf,
                                                                 const Vec3d& vs, const double rj) {
  double r;
  Vec3d n = vertex_edge_distance(vi, vf, vs, r);
  if (r <= 0 || r >= 1.0) {
    return contact();
  }
  const double dn = norm(n) - (ri + rj);
  if (dn > 0) {
    return contact();
  }
  _normalize(n);
  const Vec3d contact_position = vi - n * (ri + 0.5 * dn);
  return {true, dn, n, contact_position};
}

/*****************/
/* Vertex - Face */
/*****************/

struct VertexFaceProjection {
  bool inside;  ///< true if the projection of the vertex lies in the face
  double dist;  ///< distance from the vertex to the face plane (>= 0)
  Vec3d n;      ///< face normal, oriented toward the vertex
};

/**
 * @brief Projects the vertex vi on the plane of the face (data, nf) and tests if the projection lies in the face.
 * @param vertices Vertices of the face shape (vertices[k] returns the position of the vertex k).
 * @param max_dist The inside test is skipped (inside = false) if the vertex is farther than max_dist from the plane.
 */
template <typename VertexArray>
ONIKA_HOST_DEVICE_FUNC inline VertexFaceProjection project_vertex_on_face(const Vec3d& vi, const VertexArray& vertices,
                                                                          const int* data, const int nf,
                                                                          const double max_dist) {
  assert(nf >= 3);
  const Vec3d va = vertices[data[0]];
  const Vec3d vb = vertices[data[1]];
  const Vec3d vc = vertices[data[nf - 1]];
  Vec3d v1 = vb - va;
  _normalize(v1);
  Vec3d n = cross(v1, vc - va);
  _normalize(n);

  double dist = dot(n, vi - va);
  if (dist < 0) {
    n = n * (-1);
    dist = -dist;
  }
  if (dist > max_dist) {
    return {false, dist, n};
  }

  // Point in polygon (crossing number) in the plane frame (v1, v2)
  // @see http://alienryderflex.com/polygon/
  const Vec3d P = vi - n * dist;
  const Vec3d v2 = cross(n, v1);
  const double ori1 = dot(P, v1);
  const double ori2 = dot(P, v2);
  bool odd = false;
  double pa1 = dot(vc, v1);  // previous vertex: the last one
  double pa2 = dot(vc, v2);
  for (int k = 0; k < nf; ++k) {
    const Vec3d vk = (k == 0) ? va : ((k == 1) ? vb : Vec3d(vertices[data[k]]));
    const double pb1 = dot(vk, v1);
    const double pb2 = dot(vk, v2);
    if ((pa2 < ori2 && pb2 >= ori2) || (pb2 < ori2 && pa2 >= ori2)) {
      if (pa1 + (ori2 - pa2) / (pb2 - pa2) * (pb1 - pa1) < ori1) {
        odd = !odd;
      }
    }
    pa1 = pb1;
    pa2 = pb2;
  }
  return {odd, dist, n};
}

/**
 * @brief Filters vertex-face interactions.
 * @param vi Vertex position, ri its radius.
 * @param vaj Vertices of the shape j, hj its homothety, j the face index.
 */
template <typename VertexType>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_face(const double rVerlet, const Vec3d& vi, const double ri,
                                                      const VertexType& vaj, const double hj, const int j,
                                                      const shape* shpj) {
  auto [data, nf] = shpj->get_face(j);
  return project_vertex_on_face(vi, vaj, data, nf, ri + shpj->minkowski(hj) + rVerlet).inside;
}

/**
 * @brief Detects vertex-face interactions and computes contact information.
 * @param vi Vertex position, ri its radius.
 * @param vaj Vertices of the shape j, hj its homothety, j the face index.
 * @return contact (is_contact, dn, normal from the face to the vertex, contact position).
 */
template <typename VertexType>
ONIKA_HOST_DEVICE_FUNC inline contact detection_vertex_face_core(const Vec3d& vi, const double ri,
                                                                 const VertexType& vaj, const double hj, const int j,
                                                                 const shape* shpj) {
  const double R = ri + shpj->minkowski(hj);
  auto [data, nf] = shpj->get_face(j);
  const VertexFaceProjection proj = project_vertex_on_face(vi, vaj, data, nf, R);
  if (proj.dist > R) {
    return contact();
  }
  const double dn = proj.dist - R;
  const Vec3d contact_position = vi - proj.n * (ri + 0.5 * dn);
  return {proj.inside, dn, proj.n, contact_position};
}

/***************/
/* Edge - Edge */
/***************/

/**
 * @brief Closest points of the edges [vfi, vsi] and [vfj, vsj].
 * @return false if the edges are parallel or if the closest points are not strictly inside both edges.
 */
ONIKA_HOST_DEVICE_FUNC inline bool edge_edge_closest_points(const Vec3d& vfi, const Vec3d& vsi, const Vec3d& vfj,
                                                            const Vec3d& vsj, Vec3d& pi, Vec3d& pj) {
  constexpr double epsilon = 1.0e-12;
  const Vec3d Ei = vsi - vfi;
  const Vec3d Ej = vsj - vfj;
  const Vec3d v = vfi - vfj;
  const double c = dot(Ei, Ei);
  const double d = dot(Ej, Ej);
  const double e = dot(Ei, Ej);
  double f = (c * d) - (e * e);
  if (fabs(f) <= epsilon) {
    return false;
  }
  f = 1.0 / f;
  const double a = dot(Ei, v);
  const double b = dot(Ej, v);
  const double s = (e * b - a * d) * f;  // for edge i
  const double t = (c * b - e * a) * f;  // for edge j
  if (s <= 0.0 || s >= 1.0 || t <= 0.0 || t >= 1.0) {
    return false;
  }
  pi = vfi + Ei * s;
  pj = vfj + Ej * t;
  return true;
}

ONIKA_HOST_DEVICE_FUNC inline bool filter_edge_edge_core(const double rVerlet, const Vec3d& vfi, const Vec3d& vsi,
                                                         const double ri, const Vec3d& vfj, const Vec3d& vsj,
                                                         const double rj) {
  Vec3d pi, pj;
  if (!edge_edge_closest_points(vfi, vsi, vfj, vsj, pi, pj)) {
    return false;
  }
  const double R = ri + rj + rVerlet;
  const Vec3d n = pi - pj;
  return dot(n, n) <= R * R;
}

/**
 * @brief Detects edge-edge interactions and computes contact information.
 * @return contact (is_contact, dn, normal from j to i, contact position).
 */
ONIKA_HOST_DEVICE_FUNC
inline contact detection_edge_edge_core(const Vec3d& vfi, const Vec3d& vsi, const double ri, const Vec3d& vfj,
                                        const Vec3d& vsj, const double rj) {
  Vec3d pi, pj;
  if (!edge_edge_closest_points(vfi, vsi, vfj, vsj, pi, pj)) {
    return contact();
  }
  Vec3d n = pi - pj;  // from j to i
  const double dn = norm(n) - (ri + rj);
  if (dn > 0) {
    return contact();
  }
  _normalize(n);
  const Vec3d contact_position = pi - n * (ri + 0.5 * dn);
  return {true, dn, n, contact_position};
}
}  // namespace exaDEM
