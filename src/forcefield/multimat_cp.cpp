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

#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>
#include <exanb/core/particle_type_id.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <exaDEM/drivers.hpp>
#include <exaDEM/forcefield/contact_parameters.hpp>
#include <exaDEM/forcefield/multimat_input.hpp>
#include <exaDEM/forcefield/multimat_parameters.hpp>

namespace exaDEM {
using namespace exanb;

namespace multimat_cp_detail {
/** Hooke parameters of the pair number p, from the lists of the operator `op`. */
template <typename OpT>
inline ContactParams make_pair_params(OpT& op, size_t p) {
  using multimat_input::value_or;
  ContactParams params;
  params.kn_ = (*op.kn)[p];
  params.kt_ = (*op.kt)[p];
  params.kr_ = value_or(op.kr, p);
  params.mu_ = (*op.mu)[p];
  params.damp_rate_ = (*op.damprate)[p];
  params.fc_ = value_or(op.fc, p);
  params.dncut_ = value_or(op.dncut, p);
  params.gamma_ = value_or(op.gamma, p);
  return params;
}

/** Stops if the lists of parameters do not match the n pairs. */
template <typename OpT>
inline void check_lists(OpT& op, size_t n, const std::string& operator_name) {
  using namespace multimat_input;
  check_required(op.kn, n, "kn", operator_name);
  check_required(op.kt, n, "kt", operator_name);
  check_required(op.mu, n, "mu", operator_name);
  check_required(op.damprate, n, "damprate", operator_name);
  check_size(op.kr, n, "kr", operator_name);
  check_size(op.gamma, n, "gamma", operator_name);
  check_size(op.fc, n, "fc", operator_name);
  check_size(op.dncut, n, "dncut", operator_name);
}
}  // namespace multimat_cp_detail

class MultiMatContactParams : public OperatorNode {
  ADD_SLOT(MultiMatParamsT<ContactParams>, multimat_cp, OUTPUT,
           DocString{"List of contact parameters for simulations with multiple materials"});
  ADD_SLOT(std::vector<uint32_t>, group1, INPUT, OPTIONAL, DocString{"List of group indices for the first particle."});
  ADD_SLOT(std::vector<uint32_t>, group2, INPUT, OPTIONAL, DocString{"List of group indices for the second particle."});
  ADD_SLOT(uint32_t, n_groups, INPUT_OUTPUT, 1,
           DocString{"Number of distinct groups. If already set to more than 1 (e.g. by set_group or "
                     "read_conf_rockable), it is checked against group1/group2; otherwise it is computed from "
                     "group1/group2 (max group index + 1) and written back."});
  ADD_SLOT(std::vector<double>, dncut, INPUT, OPTIONAL, DocString{"List of dncut values."});
  ADD_SLOT(std::vector<double>, kn, INPUT, OPTIONAL, DocString{"List of kn values."});
  ADD_SLOT(std::vector<double>, kt, INPUT, OPTIONAL, DocString{"List of kt values."});
  ADD_SLOT(std::vector<double>, kr, INPUT, OPTIONAL, DocString{"List of kr values."});
  ADD_SLOT(std::vector<double>, mu, INPUT, OPTIONAL, DocString{"List of mu values."});
  ADD_SLOT(std::vector<double>, fc, INPUT, OPTIONAL, DocString{"List of fc values."});
  ADD_SLOT(std::vector<double>, gamma, INPUT, OPTIONAL, DocString{"List of gamma values."});
  ADD_SLOT(std::vector<double>, damprate, INPUT, OPTIONAL, DocString{"List of damprate values."});
  ADD_SLOT(ContactParams, default_config, INPUT, OPTIONAL,
           DocString{"Contact parameters for sphere interactions"});  // can be re-used for to dump contact network
  ADD_SLOT(bool, verbosity, INPUT, false, DocString{"Print force field parameter details"});

  // -----------------------------------------------
  // ----------- Operator documentation ------------
  inline std::string documentation() const final {
    return R"EOF(
        This operator fills type id to all particles. 

        YAML example:

          - multimat_contact_params:
             group1:    [      0,     0,     1 ]
             group2:    [      0,     1,     1 ]
             kn:        [   5000, 10000, 15000 ]
             kt:        [   4000,  8000, 12000 ]
             kr:        [    0.0,   0.0,   0.0 ]
             mu:        [    0.1,   0.2,   0.3 ]
             damprate:  [  0.999, 0.999, 0.999 ]

        )EOF";
  }

  inline std::string operator_name() { return "multimat_contact_params"; }

 public:
  inline void execute() final {
    MultiMatParamsT<ContactParams>& cp = *multimat_cp;

    if (group1.has_value() != group2.has_value()) {
      color_log::error(operator_name(), "group1 and group2 must be defined together.");
    }
    if (group1.has_value()) {
      const auto& groups_1 = *group1;
      const auto& groups_2 = *group2;
      const size_t number_of_pairs = groups_1.size();
      multimat_input::check_size(group2, number_of_pairs, "group2", operator_name());
      multimat_cp_detail::check_lists(*this, number_of_pairs, operator_name());

      // n_groups must cover at least the range referenced by group1/group2, or the value already set upstream.
      const uint32_t n_groups_from_fields = multimat_input::number_of_groups(groups_1, groups_2);
      const uint32_t n_groups_upstream = *n_groups;
      *n_groups = std::max(n_groups_upstream, n_groups_from_fields);

      if (n_groups_upstream > n_groups_from_fields && !default_config.has_value()) {
        color_log::error(operator_name(),
                         "n_groups = " + std::to_string(n_groups_upstream) +
                             " is larger than the number of groups covered by group1/group2 (" +
                             std::to_string(n_groups_from_fields) +
                             "). A default_config must be defined to cover the remaining group pairs.");
      }

      cp.setup_multimat(static_cast<int>(*n_groups), default_config.has_value() ? *default_config : ContactParams{});
      for (size_t p = 0; p < number_of_pairs; p++) {
        cp.register_multimat(static_cast<int>(groups_1[p]), static_cast<int>(groups_2[p]),
                             multimat_cp_detail::make_pair_params(*this, p));
      }
    } else if (default_config.has_value()) {
      cp.setup_multimat(static_cast<int>(*n_groups), *default_config);
    } else {
      color_log::error(operator_name(), "Please define group1, group2 and the parameters, or default_config.");
    }

    cp.check_completeness(group1.has_value(), false);
    if (*verbosity) {
      cp.display(true, false);
    }
  }

  template <typename OpT>
  friend ContactParams multimat_cp_detail::make_pair_params(OpT&, size_t);
  template <typename OpT>
  friend void multimat_cp_detail::check_lists(OpT&, size_t, const std::string&);
};

class DriversContactParams : public OperatorNode {
  ADD_SLOT(MultiMatParamsT<ContactParams>, multimat_cp, INPUT_OUTPUT, REQUIRED,
           DocString{"List of contact parameters for simulations with multiple materials"});
  ADD_SLOT(Drivers, drivers, INPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(std::vector<uint32_t>, group, INPUT, OPTIONAL, DocString{"List of particle group indices."});
  ADD_SLOT(std::vector<int>, driver_id, INPUT, OPTIONAL, DocString{"List of drivers."});
  ADD_SLOT(std::vector<double>, dncut, INPUT, OPTIONAL, DocString{"List of dncut values."});
  ADD_SLOT(std::vector<double>, kn, INPUT, OPTIONAL, DocString{"List of kn values."});
  ADD_SLOT(std::vector<double>, kt, INPUT, OPTIONAL, DocString{"List of kt values."});
  ADD_SLOT(std::vector<double>, kr, INPUT, OPTIONAL, DocString{"List of kr values."});
  ADD_SLOT(std::vector<double>, mu, INPUT, OPTIONAL, DocString{"List of mu values."});
  ADD_SLOT(std::vector<double>, fc, INPUT, OPTIONAL, DocString{"List of fc values."});
  ADD_SLOT(std::vector<double>, gamma, INPUT, OPTIONAL, DocString{"List of gamma values."});
  ADD_SLOT(std::vector<double>, damprate, INPUT, OPTIONAL, DocString{"List of damprate values."});
  ADD_SLOT(ContactParams, default_config, INPUT, OPTIONAL,
           DocString{"Contact parameters for sphere interactions"});  // can be re-used for to dump contact network
  ADD_SLOT(bool, verbosity, INPUT, false, DocString{"Print force field parameter details"});

  // -----------------------------------------------
  // ----------- Operator documentation ------------
  inline std::string documentation() const final {
    return R"EOF(
        This operator fills the list of contact parameters between particles and drivers. 

        YAML example:

          - drivers_contact_params:
             group:     [      0,     1 ]
             driver_id: [      0,     0 ]
             kn:        [  10000, 15000 ]
             kt:        [   8000, 12000 ]
             kr:        [    0.0,   0.1 ]
             mu:        [    0.5,   0.5 ]
             damprate:  [  0.999, 0.999 ]

        )EOF";
  }

  inline std::string operator_name() { return "drivers_contact_params"; }

 public:
  inline void execute() final {
    MultiMatParamsT<ContactParams>& cp = *multimat_cp;
    Drivers& drvs = *drivers;
    cp.setup_drivers(multimat_input::make_driver_map(drvs),
                     default_config.has_value() ? *default_config : ContactParams{});

    if (group.has_value()) { /** not default config */
      const auto& particle_groups = *group;
      const size_t number_of_pairs = particle_groups.size();
      multimat_input::check_required(driver_id, number_of_pairs, "driver_id", operator_name());
      multimat_cp_detail::check_lists(*this, number_of_pairs, operator_name());
      multimat_input::check_driver_ids(*driver_id, drvs, operator_name());

      for (size_t p = 0; p < number_of_pairs; p++) {
        cp.register_driver(static_cast<int>(particle_groups[p]), (*driver_id)[p],
                           multimat_cp_detail::make_pair_params(*this, p));
      }
    }

    cp.check_completeness(false, true);
    if (*verbosity) {
      cp.display(false, true);
    }
  }

  template <typename OpT>
  friend ContactParams multimat_cp_detail::make_pair_params(OpT&, size_t);
  template <typename OpT>
  friend void multimat_cp_detail::check_lists(OpT&, size_t, const std::string&);
};

// === register factories ===
ONIKA_AUTORUN_INIT(multimat_contact_params) {
  OperatorNodeFactory::instance()->register_factory("multimat_contact_params",
                                                    make_simple_operator<MultiMatContactParams>);
}
ONIKA_AUTORUN_INIT(drivers_contact_params) {
  OperatorNodeFactory::instance()->register_factory("drivers_contact_params",
                                                    make_simple_operator<DriversContactParams>);
}
}  // namespace exaDEM
