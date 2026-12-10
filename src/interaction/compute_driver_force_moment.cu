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

#include <exaDEM/atomic.h>
#include <exanb/core/grid.h>
#include <mpi.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <exaDEM/classifier/classifier.hpp>
#include <exaDEM/classifier/classifier_for_all.hpp>
#include <exaDEM/driver_extractor.hpp>
#include <exaDEM/drivers.hpp>
#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <exaDEM/traversal.hpp>
#include <vector>

// Functor to accumulate forces and moments from particle-driver interactions
struct ComputeForceMomentDriverFunc {
  exanb::Vec3d* centers;  // Driver centers for moment computation
  exanb::Vec3d* cp;       // Contact points pointer
  exanb::Vec3d* fn;       // Normal forces pointer
  exanb::Vec3d* ft;       // Tangential forces pointer
  exanb::Vec3d* forces;   // Output: accumulated forces per driver (thread-safe)
  exanb::Vec3d* moments;  // Output: accumulated moments per driver (thread-safe)

  // Process each particle-driver interaction
  template <typename InteractionT>
  ONIKA_HOST_DEVICE_FUNC void operator()(size_t i, InteractionT& I) const {
    auto id = I.partner().id_;  // Driver ID
    // Compute force + moment contribution from this interaction and add to driver (negative sign for Newton's 3rd law)
    // Thread-safe addition of normal + tangential forces to the driver
    const exanb::Vec3d f = fn[i] + ft[i];  // Total force from this interaction
    EXADEM_CU_ADD_AGGREGATED(forces[id], -f);
    const exanb::Vec3d Cd = (cp[i] - centers[id]);
    const exanb::Vec3d mom = exanb::cross(Cd, -f) + -I[exaDEM::attr::moment];
    EXADEM_CU_ADD_AGGREGATED(moments[id], mom);
  }
};

// Traits specialization to indicate that ComputeForceMomentDriverFunc is CUDA compatible.
template <>
struct onika::parallel::ParallelForFunctorTraits<ComputeForceMomentDriverFunc> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};

// Functor to assign accumulated forces and moments to drivers
struct SetForceMomentFunc {
  exanb::Vec3d f;  // Force to set
  exanb::Vec3d m;  // Moment to set

  // Apply forces and moments to a driver (Newton's 3rd law: negative sign)
  template <typename DriverT>
  void operator()(DriverT& drv) const {
    drv.forces() = f;  // Set force
    drv.moment() = m;  // Set moment
  }
};

namespace exaDEM {
using namespace exanb;
using namespace onika::parallel;
template <typename T>
using vector_t = onika::memory::CudaMMVector<T>;
class ComputeForceMomentDriverOp : public OperatorNode {
  ADD_SLOT(Classifier, ic, INPUT_OUTPUT, DocString{"Interaction lists classified according to their types"});
  ADD_SLOT(Drivers, drivers, INPUT, OPTIONAL, DocString{"List of Drivers"});
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD, DocString{"MPI communicator for parallel processing."});
  ADD_SLOT(vector_t<Vec3d>, forces_cache, PRIVATE, DocString{"Persistent per-driver force accumulation buffer"});
  ADD_SLOT(vector_t<Vec3d>, moments_cache, PRIVATE, DocString{"Persistent per-driver moment accumulation buffer"});
  ADD_SLOT(vector_t<Vec3d>, centers_cache, PRIVATE, DocString{"Persistent per-driver centers buffer"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator accumulates forces and moments from particle-driver interactions 
        and applies them to the corresponding drivers.

        The operator iterates through all particle-driver interactions, accumulates the 
        normal and tangential forces for each driver, and updates the driver's force and 
        moment vectors.

        YAML example [no option]:

          - compute_driver_force_moment
      )EOF";
  }

  inline void execute() final {
    constexpr InteractionType IT = InteractionType::ParticleDriver;
    if (drivers.has_value()) {
      auto& drvs = *drivers;
      // (Re)allocate only if the driver count changed; otherwise reuse last call's buffers.
      auto& forces = *forces_cache;
      auto& moments = *moments_cache;
      auto& centers = *centers_cache;
      if (forces.size() != drvs.get_size()) {
        forces.resize(drvs.get_size());
        moments.resize(drvs.get_size());
        centers.resize(drvs.get_size());
      }
      std::fill(forces.begin(), forces.end(), Vec3d{0., 0., 0.});
      std::fill(moments.begin(), moments.end(), Vec3d{0., 0., 0.});
      // Get interaction classifier containing classified interactions
      auto& classifier = *ic;

      for (size_t i = 0; i < drvs.get_size(); i++) {
        Vec3d center;
        auto get_center = [&center](auto& drv) { center = drv.position(); };
        // center will be set by the functor, which captures it by reference
        drvs.apply(i, get_center);  // Apply functor to driver i
        centers[i] = center;
      }

      // Iterate through all driver interaction types
      for (int typeID = InteractionTypeId::FirstIdDriver; typeID <= InteractionTypeId::LastIdDriver; typeID++) {
        if (classifier.get_size(typeID) != 0) {
          // Extract force/moment data for this interaction type
          auto [dn, contact_position, fn, ft] = classifier.contact_state(typeID);
          ComputeForceMomentDriverFunc func = {centers.data(), contact_position, fn, ft, forces.data(), moments.data()};
          // Get interactions of this type
          auto [data, size] = classifier.get_info<IT>(typeID);
          ClassifierContainer<IT>::View interactions = data.view();
          // Configure parallel execution
          ParallelForOptions opts;
          opts.omp_scheduling = OMP_SCHED_STATIC;
          // Setup Wrapper
          WrapperForAll wrapper = {interactions, func};
          // Execute parallel accumulation of forces and moments
          parallel_for(size, wrapper, parallel_execution_context(), opts);
        }
      }

      ONIKA_CU_DEVICE_SYNCHRONIZE();

      if (drvs.get_size() > 0) {
        std::vector<double> pack(drvs.get_size() * 6);
        for (size_t i = 0; i < drvs.get_size(); i++) {
          pack[i * 6 + 0] = forces[i].x;
          pack[i * 6 + 1] = forces[i].y;
          pack[i * 6 + 2] = forces[i].z;
          pack[i * 6 + 3] = moments[i].x;
          pack[i * 6 + 4] = moments[i].y;
          pack[i * 6 + 5] = moments[i].z;
        }
        std::vector<double> unpack(pack.size());
        MPI_Allreduce(pack.data(), unpack.data(), pack.size(), MPI_DOUBLE, MPI_SUM, *mpi);
        for (size_t i = 0; i < drvs.get_size(); i++) {
          forces[i] = {unpack[i * 6 + 0], unpack[i * 6 + 1], unpack[i * 6 + 2]};
          moments[i] = {unpack[i * 6 + 3], unpack[i * 6 + 4], unpack[i * 6 + 5]};
        }
      }

      // Apply accumulated forces and moments to each driver
      for (size_t i = 0; i < drvs.get_size(); i++) {
        SetForceMomentFunc func = {forces[i], moments[i]};
        drvs.apply(i, func);  // Apply functor to driver i
      }
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(compute_driver_force_moment) {
  OperatorNodeFactory::instance()->register_factory("compute_driver_force_moment",
                                                    make_simple_operator<ComputeForceMomentDriverOp>);
}
}  // namespace exaDEM
