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

// Onika
#include <onika/log.h>
#include <onika/math/basic_types.h>
#include <onika/math/basic_types_stream.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <onika/string_utils.h>

// ExaNBody
#include <exanb/core/cell_costs.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid_algorithm.h>

#include <mpi.h>

namespace exaDEM {
using namespace exanb;

struct LoadBalanceSlab : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(GridBlock, lb_block, INPUT_OUTPUT);
  ADD_SLOT(CellCosts, cell_costs, INPUT, REQUIRED);
  ADD_SLOT(double, lb_inbalance, INPUT_OUTPUT);
  ADD_SLOT(std::string, slab_axis, INPUT, std::string("y"), DocString{"Slab normal: x, y or z"});
  ADD_SLOT(bool, slab_use_costs, INPUT, false,
           DocString{"false: same number of cell layers per rank (exact cut between identical replicas). "
                     "true: cuts placed to balance cell_costs."});
  ADD_SLOT(bool, verbose, INPUT, false);

 public:
  inline std::string documentation() const final {
    return R"EOF(
        1D slab load balancing along one axis (drop-in replacement for load_balance_rcb).
        With slab_use_costs: false, the layers are split evenly: for a domain replicated N times along
        the axis on N ranks, each rank owns exactly one replica.

        YAML example:

          load_balance:
            - dem_cost_model
            - load_balance_slab:
                slab_axis: y
                slab_use_costs: false
                verbose: true
      )EOF";
  }

  inline void execute() final {
    MPI_Comm comm = *mpi;
    int np = 1, rank = 0;
    MPI_Comm_size(comm, &np);
    MPI_Comm_rank(comm, &rank);

    const IJK dom_dims = domain->grid_dimension();
    int a = -1;
    if (*slab_axis == "x" || *slab_axis == "X") a = 0;
    if (*slab_axis == "y" || *slab_axis == "Y") a = 1;
    if (*slab_axis == "z" || *slab_axis == "Z") a = 2;
    if (a < 0) fatal_error() << "load_balance_slab: axis must be x, y or z, got '" << *slab_axis << "'" << std::endl;

    const ssize_t dims[3] = {dom_dims.i, dom_dims.j, dom_dims.k};
    const ssize_t n = dims[a];
    if (n < np) {
      fatal_error() << "load_balance_slab: " << n << " cell layers along " << *slab_axis << " for " << np
                    << " ranks, at least one layer per rank is required" << std::endl;
    }

    // 1D cost profile along the axis (local contribution, then global sum)
    const CellCosts& costs = *cell_costs;
    std::vector<double> layer_cost(n, 0.0);
    const IJK cdims = dimension(costs.m_block);
    GRID_FOR_BEGIN(cdims, i, loc) {
      const IJK dl = loc + costs.m_block.start;
      if (grid_contains(dom_dims, dl) && static_cast<size_t>(i) < costs.m_costs.size()) {
        const ssize_t c[3] = {dl.i, dl.j, dl.k};
        layer_cost[c[a]] += costs.m_costs[i];
      }
    }
    GRID_FOR_END

    MPI_Allreduce(MPI_IN_PLACE, layer_cost.data(), n, MPI_DOUBLE, MPI_SUM, comm);

    // cuts[r] .. cuts[r+1] = layers of rank r
    std::vector<ssize_t> cuts(np + 1, 0);
    cuts[np] = n;
    double total = 0.0;
    for (double c : layer_cost) total += c;
    if (*slab_use_costs && total > 0.0) {
      // smallest prefix reaching r/np of the total cost, kept strictly increasing
      double prefix = 0.0;
      ssize_t l = 0;
      for (int r = 1; r < np; r++) {
        const double target = total * r / np;
        while (l < n && prefix + 0.5 * layer_cost[l] < target) prefix += layer_cost[l++];
        const ssize_t lo = cuts[r - 1] + 1;  // at least one layer for rank r-1
        const ssize_t hi = n - (np - r);     // at least one layer for each remaining rank
        cuts[r] = std::clamp(l, lo, hi);
      }
    } else {
      for (int r = 0; r <= np; r++) cuts[r] = (n * r) / np;
    }

    GridBlock out = {IJK{0, 0, 0}, dom_dims};

    if (a == 0) {
      out.start.i = cuts[rank];
      out.end.i = cuts[rank + 1];
    }
    if (a == 1) {
      out.start.j = cuts[rank];
      out.end.j = cuts[rank + 1];
    }
    if (a == 2) {
      out.start.k = cuts[rank];
      out.end.k = cuts[rank + 1];
    }

    if (is_empty(out)) fatal_error() << "load_balance_slab: empty block " << out << std::endl;
    *lb_block = out;

    // imbalance estimate, same definition as load_balance_rcb
    double my_cost = 0.0;
    for (ssize_t l = cuts[rank]; l < cuts[rank + 1]; l++) my_cost += layer_cost[l];
    double max_cost = my_cost;

    MPI_Allreduce(MPI_IN_PLACE, &max_cost, 1, MPI_DOUBLE, MPI_MAX, comm);

    const double avg_cost = total / np;
    *lb_inbalance = (avg_cost > 0.0) ? (max_cost - avg_cost) / avg_cost : 0.0;

    ldbg << "load_balance_slab: axis=" << *slab_axis << " block=" << out << " cost=" << my_cost
         << " inb=" << *lb_inbalance << std::endl;
    if (*verbose) {
      lout << "load_balance_slab: axis " << *slab_axis << ", " << n << " layers on " << np
           << " ranks, estimated imbalance " << *lb_inbalance << std::endl;
      for (int p = 0; p < np; p++) {
        if (rank == p)
          std::cout << onika::format_string("P%05d : ", p) << out << " : shape = " << dimension(out) << std::endl;
        MPI_Barrier(comm);
      }
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(load_balance_slab) {
  OperatorNodeFactory::instance()->register_factory("load_balance_slab", make_compatible_operator<LoadBalanceSlab>);
}
}  // namespace exaDEM
