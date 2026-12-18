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
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <exaDEM/drivers.hpp>

namespace exaDEM {
using namespace onika::scg;
class RegisterCylinder : public OperatorNode {
  const Driver_params default_params = Driver_params();

  ADD_SLOT(Drivers, drivers, INPUT_OUTPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(int, id, INPUT, REQUIRED, DocString{"Driver index"});
  ADD_SLOT(CylinderFields, state, INPUT, REQUIRED,
           DocString{
               "Current cylinder state, default is {radius: REQUIRED, axis: REQUIRED, center: REQUIRED, vel: [0,0,0], "
               "vrot: [0,0,0], rv: 0, ra: 0}. You need to specify the radius and center. axis is a component mask: "
               "[0,1,1] (x), [1,0,1] (y) or [1,1,0] (z)."});
  ADD_SLOT(Driver_params, params, INPUT, default_params,
           DocString{"List of params, motion type, motion vectors .... Default is { motion_type: STATIONARY}."});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator add a cylinder to the drivers list.

        axis is a component mask, not a direction: the component set to 0 is the cylinder axis,
        i.e. [0,1,1] for x, [1,0,1] for y and [1,1,0] for z. Other values are rejected.

        YAML example (cylinder along y):

          - register_cylinder:
             id: 0
             state: {center: [10, 3.75, 10], axis: [1, 0, 1], radius: 16}
             params: { motion_type: STATIONARY }
        )EOF";
  }

  inline void execute() final {
    // proj center over axis
    exaDEM::Cylinder driver = {*state, params->input_motion_type_};
    driver.initialize(*params);
    drivers->add_driver(*id, driver, *params);
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(register_cylinder) {
  OperatorNodeFactory::instance()->register_factory("register_cylinder", make_simple_operator<RegisterCylinder>);
}
}  // namespace exaDEM
