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

#include <mpi.h>

#include <exaDEM/classifier/classifier.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <exanb/core/grid_fields.h>

namespace exaDEM {

namespace itools {

/** CPU only */
template <typename GridT>
std::stringstream create_buffer(GridT& grid, Classifier& ic) {
  std::stringstream stream;
  auto cells = grid.cells();

  // Writes one row per non-empty interaction, driven only by a ClassifierContainer<IT>::View's
  // pair-identity fields (id_i, id_j, cell_i, cell_j, p_i, p_j, sub_i, sub_j, swap, ghost); the
  // type-specific fm_ fields (friction, moment, ...) are not needed here.
  auto write_wave = [&](auto view, size_t size, double* dn_ptr, Vec3d* cp_ptr, Vec3d* fn_ptr, Vec3d* ft_ptr) {
    for (size_t idx = 0; idx < size; idx++) {
      double dn = dn_ptr[idx];
      double f = norm(fn_ptr[idx]) + norm(ft_ptr[idx]);
      auto [i, j, type, swap, ghost] = view.pair(idx);
      /** filter empty interactions */
      if (f != 0 || dn < 0 || type == InteractionTypeId::InnerBondId) {
        /** Note that an interaction between two particles present on two sub-domains should not be counted twice. */
        if (ghost != InteractionPair::PartnerGhost) {
          stream << i.id_ << "," << j.id_ << ",";
          stream << i.sub_ << "," << j.sub_ << ",";
          stream << type << ",";
          stream << dn << ",";
          stream << cp_ptr[idx] << ",";
          stream << fn_ptr[idx] << ",";
          stream << ft_ptr[idx] << ",";
          stream << cells[i.cell_][field::rx][i.p_] << ",";
          stream << cells[i.cell_][field::ry][i.p_] << ",";
          stream << cells[i.cell_][field::rz][i.p_] << ",";
          if (type >= InteractionTypeId::FirstIdDriver && type <= InteractionTypeId::LastIdDriver) {
            stream << 0 << ",";
            stream << 0 << ",";
            stream << 0;
          } else {
            stream << cells[j.cell_][field::rx][j.p_] << ",";
            stream << cells[j.cell_][field::ry][j.p_] << ",";
            stream << cells[j.cell_][field::rz][j.p_];
          }
          stream << std::endl;
        }
      }
    }
  };

  for (size_t i = 0; i < ic.number_of_waves(); i++) {
    size_t size = ic.get_size(i);
    auto [dn_ptr, cp_ptr, fn_ptr, ft_ptr] = ic.contact_state(i);
    if (get_typed(i) == 0) {
      write_wave(ic.get_data<InteractionType::ParticleParticle>(i).view(), size, dn_ptr, cp_ptr, fn_ptr, ft_ptr);
    } else if (get_typed(i) == 1) {
      write_wave(ic.get_data<InteractionType::ParticleDriver>(i).view(), size, dn_ptr, cp_ptr, fn_ptr, ft_ptr);
    } else if (get_typed(i) == 2) {
      write_wave(ic.get_data<InteractionType::InnerBond>(i).view(), size, dn_ptr, cp_ptr, fn_ptr, ft_ptr);
    } else {
      exanb::lout << "skip interaction type: " << i << std::endl;
      continue;
    }
  }
  return stream;
}

inline void write_file(std::stringstream& stream, std::string directory, std::string filename) {
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  std::string subdirectory = directory + "/ExaDEMAnalyses";
  std::string subsubdirectory = subdirectory + "/" + filename;
  if (rank == 0) {
    namespace fs = std::filesystem;
    fs::create_directory(directory);
    fs::create_directory(subdirectory);
    fs::create_directory(subsubdirectory);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  std::string name = subsubdirectory + "/" + filename + "_" + std::to_string(rank) + ".txt";
  std::ofstream outFile(name);
  if (!outFile) {
    color_log::error("itools::write_file", "Impossible to create the output file: " + name, false);
    return;
  }
  outFile << stream.rdbuf();
}
}  // namespace itools
}  // namespace exaDEM
