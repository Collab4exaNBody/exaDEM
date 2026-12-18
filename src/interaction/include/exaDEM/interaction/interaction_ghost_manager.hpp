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
#include <exanb/mpi/ghosts_comm_scheme.h>

#pragma once

namespace exaDEM {
struct CellGhostDetails {
  uint32_t partner_cell_i_ = 0;
  uint32_t size_ = 0;
  uint32_t shift_ = 0;
};

struct InteractionGhostManager {
  std::vector<std::vector<exaDEM::PlaceholderInteraction>> rbuf_;
  std::vector<std::vector<exaDEM::PlaceholderInteraction>> sbuf_;
  std::vector<std::vector<CellGhostDetails>> send_cell_config_;  // send details
  std::vector<std::vector<CellGhostDetails>> recv_cell_config_;  // recv details
};
}  // namespace exaDEM
