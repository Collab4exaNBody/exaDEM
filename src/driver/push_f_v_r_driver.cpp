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
using namespace exanb;

struct PushFVRDriverFunc {
  double time_;
  double delta_t_;
  template <typename VectorT>
  void operator()(VectorT& driver, const Driver_params& motion) {
    if (motion.is_motion_triggered(time_ + delta_t_)) {
      driver.push_f_v_r(motion, time_, delta_t_);
    }
  }
};

class PushAccVelocityToPositionDriver : public OperatorNode {
  ADD_SLOT(Drivers, drivers, INPUT_OUTPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(double, physical_time, INPUT, REQUIRED);
  ADD_SLOT(double, dt, INPUT, REQUIRED, DocString{"dt is the time increment of the timeloop"});
  ADD_SLOT(double, dt_scale, INPUT, 1.0);

 public:
  inline std::string documentation() const final {
    return R"EOF(
          This operator updates driver positions (center, offset, radius, ...) from their velocities and
          accelerations, according to their motion type (tabulated, shaker, pendulum, expression, ...).

          YAML example:

            - push_f_v_r_driver: { dt_scale: 1.0 }
        )EOF";
  }

  inline void execute() final {
    auto& drvs = *drivers;
    double delta_t = (*dt) * (*dt_scale);
    PushFVRDriverFunc func = {*physical_time, delta_t};
    for (size_t id = 0; id < drivers->get_size(); id++) {
      drvs.apply(id, func);
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(push_f_v_r_driver) {
  OperatorNodeFactory::instance()->register_factory("push_f_v_r_driver",
                                                    make_simple_operator<PushAccVelocityToPositionDriver>);
}
}  // namespace exaDEM
