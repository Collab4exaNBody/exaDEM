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

#include <exanb/mpi/ghosts_comm_scheme.h>
#include <vector>

namespace exaDEM {

/** @brief Sends `send` to every rank this process receives ghosts from, and gathers what the ranks it sends ghosts
 * to have sent (own data included first). The PartnerGhost copy of an OwnerGhost interface lives on the rank owning
 * the ghost partner, so this neighbor exchange replaces a global Allgatherv. Must be called by every rank of the
 * ghost neighborhood, even with an empty `send`.
 */
template <typename T>
inline void exchange_with_ghost_neighbors(MPI_Comm comm, const exanb::GhostCommunicationScheme& scheme,
                                          const T* send, size_t n_send, std::vector<T>& recv) {
  constexpr int kTag = 0x4B1D;
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  const int n_partners = static_cast<int>(scheme.m_partner.size());

  std::vector<MPI_Request> requests;
  for (int p = 0; p < n_partners; p++) {
    if (p != rank && scheme.m_partner[p].m_particles_to_receive > 0) {
      requests.emplace_back();
      MPI_Isend(send, static_cast<int>(n_send * sizeof(T)), MPI_BYTE, p, kTag, comm, &requests.back());
    }
  }

  recv.assign(send, send + n_send);
  for (int p = 0; p < n_partners; p++) {
    if (p == rank || scheme.m_partner[p].m_particles_to_send == 0) continue;
    MPI_Message msg;
    MPI_Status status;
    int bytes = 0;
    MPI_Mprobe(p, kTag, comm, &msg, &status);
    MPI_Get_count(&status, MPI_BYTE, &bytes);
    const size_t offset = recv.size();
    recv.resize(offset + bytes / sizeof(T));
    MPI_Mrecv(recv.data() + offset, bytes, MPI_BYTE, &msg, MPI_STATUS_IGNORE);
  }
  MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
}

}  // namespace exaDEM
