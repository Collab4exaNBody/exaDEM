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
#include <exaDEM/stl_mesh_reader.hpp>
#include <algorithm>
#include <vector>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {

/** @brief Build a shape from an STL mesh.
 * @warning This function use OMP and should not be called in a parallel region.
 * @param mesh The STL mesh to convert.
 * @param name The name of the shape.
 * @return The built shape.
 */
inline shape build_shape(STLMeshReader& mesh, std::string name) {
  shape shp;
  const int n_faces = mesh.data_.size();
  auto& shp_v = shp.vertices_;
  auto& shp_e = shp.edges_;
  auto& shp_f = shp.faces_;

  // tmp edges
  std::vector<std::pair<size_t, size_t>> tmp_e;

  shp_f.resize(1);
  shp_f[0] = n_faces;

#pragma omp parallel
  {
    // first get vertices
    std::vector<Vec3d> v;
#pragma omp for
    for (int i = 0; i < n_faces; i++) {
      Face& face = mesh.get_data(i);
      v.insert(std::end(v), std::begin(face.vertices_), std::end(face.vertices_));
    }

    // std::unique only removes consecutive duplicates: sort first
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());

#pragma omp critical
    {
      shp_v.insert(std::end(shp_v), std::begin(v), std::end(v));
    }
  }

  std::sort(shp_v.begin(), shp_v.end());
  shp_v.erase(std::unique(shp_v.begin(), shp_v.end()), shp_v.end());

#pragma omp parallel
  {
    // first get vertices
    std::vector<size_t> idxs;
    std::vector<std::pair<size_t, size_t>> edges;
    std::vector<int> faces;
#pragma omp for
    for (int i = 0; i < n_faces; i++) {
      Face& face = mesh.get_data(i);
      auto& v = face.vertices_;
      idxs.resize(v.size());
      for (size_t idx = 0; idx < v.size(); idx++) {
        auto it = std::lower_bound(std::begin(shp_v), std::end(shp_v), v[idx]);
        idxs[idx] = std::distance(shp_v.begin(), it);
        assert(v[idx] == shp_v[idxs[idx]]);
      }
      // add edges and faces
      faces.push_back(v.size());
      for (size_t idx = 0; idx < v.size(); idx++) {
        faces.push_back(idxs[idx]);
        size_t second;
        if (idx + 1 == v.size())
          second = idxs[0];
        else
          second = idxs[idx + 1];
        edges.push_back(std::minmax(idxs[idx], second));  // an edge shared by two faces is stored once
      }
    }
#pragma omp critical
    {
      tmp_e.insert(std::end(tmp_e), std::begin(edges), std::end(edges));
    }
#pragma omp critical
    {
      shp_f.insert(std::end(shp_f), std::begin(faces), std::end(faces));
    }
  }

  {
    std::sort(tmp_e.begin(), tmp_e.end());
    tmp_e.erase(std::unique(tmp_e.begin(), tmp_e.end()), tmp_e.end());
    shp_e.resize(tmp_e.size() * 2);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < tmp_e.size(); i++) {
      shp_e[2 * i] = tmp_e[i].first;
      shp_e[2 * i + 1] = tmp_e[i].second;
    }
  }

  shp.name_ = name;
  shp.compute_offset_faces();
  return shp;
}
}  // namespace exaDEM
