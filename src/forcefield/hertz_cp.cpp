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

#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/scg/operator_factory.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>
#include <exanb/core/grid.h>
#include <exanb/core/particle_type_id.h>

#include <algorithm>
#include <exaDEM/color_log.hpp>
#include <exaDEM/drivers.hpp>
#include <exaDEM/forcefield/hertz_parameters.hpp>
#include <exaDEM/forcefield/multimat_input.hpp>
#include <exaDEM/forcefield/multimat_parameters.hpp>

namespace exaDEM {
using namespace exanb;

namespace hertz_cp_detail {
/** Hertz parameters of the pair number p (estar excepted), from the lists of the operator `op`. */
template <typename OpT>
inline HertzParams make_pair_params(OpT& op, size_t p) {
  using multimat_input::value_or;
  HertzParams params;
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
  check_required(op.kt, n, "kt", operator_name);
  check_required(op.mu, n, "mu", operator_name);
  check_required(op.damprate, n, "damprate", operator_name);
  check_size(op.kr, n, "kr", operator_name);
  check_size(op.gamma, n, "gamma", operator_name);
  check_size(op.fc, n, "fc", operator_name);
  check_size(op.dncut, n, "dncut", operator_name);
}

/** Stops if a material (Young modulus, Poisson ratio) is not physical. */
inline void check_materials(const std::vector<double>& young, const std::vector<double>& poisson,
                            const std::string& operator_name) {
  for (size_t i = 0; i < young.size(); i++) {
    if (young[i] <= 0.0 || poisson[i] <= -1.0 || poisson[i] > 0.5) {
      color_log::error(operator_name,
                       "material " + std::to_string(i) + ": young must be > 0 and poisson in ]-1, 0.5].");
    }
  }
}
}  // namespace hertz_cp_detail

/**
 * Hertz contact parameters between the groups (materials) of particles.
 * See MultiMatContactParams for the Hooke law.
 */
class MultiMatHertzContactParams : public OperatorNode {
  ADD_SLOT(MultiMatParamsT<HertzParams>, multimat_hertz_cp, OUTPUT,
           DocString{"List of Hertz contact parameters for simulations with multiple materials"});
  ADD_SLOT(std::vector<uint32_t>, group1, INPUT, OPTIONAL, DocString{"List of group indices for the first particle."});
  ADD_SLOT(std::vector<uint32_t>, group2, INPUT, OPTIONAL, DocString{"List of group indices for the second particle."});
  ADD_SLOT(uint32_t, n_groups, INPUT_OUTPUT, 1,
           DocString{"Number of distinct groups. If already set to more than 1 (e.g. by set_group or "
                     "read_conf_rockable), it is checked against group1/group2; otherwise it is computed from "
                     "group1/group2 (max group index + 1) and written back."});
  ADD_SLOT(std::vector<double>, young, INPUT, OPTIONAL,
           DocString{"Young modulus of each group material (one value per group). Requires poisson."});
  ADD_SLOT(std::vector<double>, poisson, INPUT, OPTIONAL,
           DocString{"Poisson ratio of each group material (one value per group). Requires young."});
  ADD_SLOT(std::vector<double>, dncut, INPUT, OPTIONAL, DocString{"List of dncut values."});
  ADD_SLOT(std::vector<double>, kt, INPUT, OPTIONAL, DocString{"List of kt values."});
  ADD_SLOT(std::vector<double>, kr, INPUT, OPTIONAL, DocString{"List of kr values."});
  ADD_SLOT(std::vector<double>, mu, INPUT, OPTIONAL, DocString{"List of mu values."});
  ADD_SLOT(std::vector<double>, fc, INPUT, OPTIONAL, DocString{"List of fc values."});
  ADD_SLOT(std::vector<double>, gamma, INPUT, OPTIONAL, DocString{"List of gamma values."});
  ADD_SLOT(std::vector<double>, damprate, INPUT, OPTIONAL, DocString{"List of damprate values."});
  ADD_SLOT(HertzParams, default_config, INPUT, OPTIONAL,
           DocString{"Hertz contact parameters of the pairs of groups which are not listed."});
  ADD_SLOT(bool, verbosity, INPUT, false, DocString{"Print force field parameter details"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator fills the Hertz contact parameters between the groups (materials) of spheres.
        The Young modulus and the Poisson ratio are defined for each group (one value per group), the
        reduced Young modulus E* of each pair of groups is computed from them. The other lists have one
        value per listed pair of groups. Use it with the contact_sphere_hertz_[none|cohesive|dmt] operators.
        See multimat_contact_params for the Hooke law.

        YAML example:

          - multimat_contact_params_hertz:
             group1:    [      0,     0,     1 ]
             group2:    [      0,     1,     1 ]
             young:     [  70e9, 200e9 ]
             poisson:   [  0.33,  0.30 ]
             kt:        [   4000,  8000, 12000 ]
             kr:        [    0.0,   0.0,   0.0 ]
             mu:        [    0.1,   0.2,   0.3 ]
             damprate:  [  0.999, 0.999, 0.999 ]

        )EOF";
  }

  inline std::string operator_name() { return "multimat_contact_params_hertz"; }

 public:
  inline void execute() final {
    MultiMatParamsT<HertzParams>& cp = *multimat_hertz_cp;

    if (group1.has_value() != group2.has_value()) {
      color_log::error(operator_name(), "group1 and group2 must be defined together.");
    }
    if (group1.has_value()) {
      const auto& groups_1 = *group1;
      const auto& groups_2 = *group2;
      const size_t number_of_pairs = groups_1.size();
      multimat_input::check_size(group2, number_of_pairs, "group2", operator_name());
      hertz_cp_detail::check_lists(*this, number_of_pairs, operator_name());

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

      cp.setup_multimat(static_cast<int>(*n_groups), default_config.has_value() ? *default_config : HertzParams{});
      for (size_t p = 0; p < number_of_pairs; p++) {
        cp.register_multimat(static_cast<int>(groups_1[p]), static_cast<int>(groups_2[p]),
                             hertz_cp_detail::make_pair_params(*this, p));
      }
    } else if (default_config.has_value()) {
      cp.setup_multimat(static_cast<int>(*n_groups), *default_config);
    } else {
      color_log::error(operator_name(), "Please define group1, group2 and the parameters, or default_config.");
    }

    // Reduced Young modulus of each pair of groups, from the materials of the groups
    if (young.has_value() || poisson.has_value()) {
      if (!young.has_value() || !poisson.has_value()) {
        color_log::error(operator_name(), "young and poisson must be defined together.");
      }
      const int n = cp.number_of_groups_;
      if (static_cast<int>(young->size()) != n || static_cast<int>(poisson->size()) != n) {
        color_log::error(operator_name(),
                         "young and poisson must have one value per group (n_groups = " + std::to_string(n) +
                             "), but young.size() = " + std::to_string(young->size()) +
                             " and poisson.size() = " + std::to_string(poisson->size()) + ".");
      }
      hertz_cp_detail::check_materials(*young, *poisson, operator_name());
      // The material of a group is kept in the parameters of the pair (group, group)
      for (int g1 = 0; g1 < n; g1++) {
        for (int g2 = 0; g2 < n; g2++) {
          HertzParams& params = cp.multimat_cp_[cp.get_idx_multimat(g1, g2)];
          params.estar_ = compute_reduced_young_modulus((*young)[g1], (*poisson)[g1], (*young)[g2], (*poisson)[g2]);
          if (g1 == g2) {
            params.young_ = (*young)[g1];
            params.poisson_ = (*poisson)[g1];
          }
        }
      }
    }

    cp.check_completeness(true, false);
    if (*verbosity) {
      cp.display(true, false);
    }
  }

  template <typename OpT>
  friend HertzParams hertz_cp_detail::make_pair_params(OpT&, size_t);
  template <typename OpT>
  friend void hertz_cp_detail::check_lists(OpT&, size_t, const std::string&);
};

/**
 * Hertz contact parameters between the groups (materials) of particles and the drivers.
 * See DriversContactParams for the Hooke law.
 */
class DriversHertzContactParams : public OperatorNode {
  ADD_SLOT(MultiMatParamsT<HertzParams>, multimat_hertz_cp, INPUT_OUTPUT, REQUIRED,
           DocString{"List of Hertz contact parameters for simulations with multiple materials"});
  ADD_SLOT(Drivers, drivers, INPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(std::vector<uint32_t>, group, INPUT, OPTIONAL, DocString{"List of particle group indices."});
  ADD_SLOT(std::vector<int>, driver_id, INPUT, OPTIONAL, DocString{"List of drivers."});
  ADD_SLOT(std::vector<double>, driver_young, INPUT, OPTIONAL,
           DocString{"Young modulus of each driver material (one value per driver). Requires driver_poisson, and the "
                     "materials of the groups (young, poisson of multimat_contact_params_hertz)."});
  ADD_SLOT(std::vector<double>, driver_poisson, INPUT, OPTIONAL,
           DocString{"Poisson ratio of each driver material (one value per driver). Requires driver_young."});
  ADD_SLOT(std::vector<double>, dncut, INPUT, OPTIONAL, DocString{"List of dncut values."});
  ADD_SLOT(std::vector<double>, kt, INPUT, OPTIONAL, DocString{"List of kt values."});
  ADD_SLOT(std::vector<double>, kr, INPUT, OPTIONAL, DocString{"List of kr values."});
  ADD_SLOT(std::vector<double>, mu, INPUT, OPTIONAL, DocString{"List of mu values."});
  ADD_SLOT(std::vector<double>, fc, INPUT, OPTIONAL, DocString{"List of fc values."});
  ADD_SLOT(std::vector<double>, gamma, INPUT, OPTIONAL, DocString{"List of gamma values."});
  ADD_SLOT(std::vector<double>, damprate, INPUT, OPTIONAL, DocString{"List of damprate values."});
  ADD_SLOT(HertzParams, default_config, INPUT, OPTIONAL,
           DocString{"Hertz contact parameters of the pairs (group, driver) which are not listed."});
  ADD_SLOT(bool, verbosity, INPUT, false, DocString{"Print force field parameter details"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator fills the Hertz contact parameters between the groups (materials) of spheres and the drivers.
        The materials of the groups come from multimat_contact_params_hertz (young, poisson), the materials of the
        drivers are given with driver_young and driver_poisson (one value per driver).
        See drivers_contact_params for the Hooke law.

        YAML example:

          - drivers_contact_params_hertz:
             group:          [      0,     1 ]
             driver_id:      [      0,     0 ]
             kt:             [   8000, 12000 ]
             kr:             [    0.0,   0.1 ]
             mu:             [    0.5,   0.5 ]
             damprate:       [  0.999, 0.999 ]
             driver_young:   [ 200e9 ]
             driver_poisson: [  0.30 ]

        )EOF";
  }

  inline std::string operator_name() { return "drivers_contact_params_hertz"; }

 public:
  inline void execute() final {
    MultiMatParamsT<HertzParams>& cp = *multimat_hertz_cp;

    Drivers& drvs = *drivers;
    cp.setup_drivers(multimat_input::make_driver_map(drvs),
                     default_config.has_value() ? *default_config : HertzParams{});

    if (group.has_value()) { /** not default config */
      const auto& particle_groups = *group;
      const size_t number_of_pairs = particle_groups.size();
      multimat_input::check_required(driver_id, number_of_pairs, "driver_id", operator_name());
      hertz_cp_detail::check_lists(*this, number_of_pairs, operator_name());
      multimat_input::check_driver_ids(*driver_id, drvs, operator_name());

      for (size_t p = 0; p < number_of_pairs; p++) {
        cp.register_driver(static_cast<int>(particle_groups[p]), (*driver_id)[p],
                           hertz_cp_detail::make_pair_params(*this, p));
      }
    }

    // Reduced Young modulus of each pair (group, driver), from the materials
    if (driver_young.has_value() || driver_poisson.has_value()) {
      if (!driver_young.has_value() || !driver_poisson.has_value()) {
        color_log::error(operator_name(), "driver_young and driver_poisson must be defined together.");
      }
      const int nd = cp.number_of_drivers_;
      const int ng = cp.number_of_groups_;
      if (static_cast<int>(driver_young->size()) != nd || static_cast<int>(driver_poisson->size()) != nd) {
        color_log::error(operator_name(), "driver_young and driver_poisson must have one value per driver (" +
                                              std::to_string(nd) + " drivers).");
      }
      hertz_cp_detail::check_materials(*driver_young, *driver_poisson, operator_name());
      for (int g = 0; g < ng; g++) {
        // The material of a group is kept in the parameters of the pair (group, group)
        const HertzParams& group_material = cp.multimat_cp_[cp.get_idx_multimat(g, g)];
        if (group_material.young_ <= 0.0) {
          color_log::error(operator_name(),
                           "The material of the group " + std::to_string(g) +
                               " is not defined: please use young and poisson in multimat_contact_params_hertz "
                               "before drivers_contact_params_hertz.");
        }
        for (int d = 0; d < nd; d++) {
          HertzParams& params = cp.drivers_cp_[cp.get_idx_drivers(g, d)];
          params.estar_ = compute_reduced_young_modulus(group_material.young_, group_material.poisson_,
                                                        (*driver_young)[d], (*driver_poisson)[d]);
          params.young_ = group_material.young_;
          params.poisson_ = group_material.poisson_;
        }
      }
    }

    cp.check_completeness(false, true);
    if (*verbosity) {
      cp.display(false, true);
    }
  }

  template <typename OpT>
  friend HertzParams hertz_cp_detail::make_pair_params(OpT&, size_t);
  template <typename OpT>
  friend void hertz_cp_detail::check_lists(OpT&, size_t, const std::string&);
};

// === register factories ===
ONIKA_AUTORUN_INIT(hertz_contact_params) {
  OperatorNodeFactory::instance()->register_factory("multimat_contact_params_hertz",
                                                    make_simple_operator<MultiMatHertzContactParams>);
  OperatorNodeFactory::instance()->register_factory("drivers_contact_params_hertz",
                                                    make_simple_operator<DriversHertzContactParams>);
}
}  // namespace exaDEM
