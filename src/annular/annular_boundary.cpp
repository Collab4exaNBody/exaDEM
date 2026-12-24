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
#include <onika/math/basic_types_yaml.h>
#include <onika/log.h>
#include <exanb/core/domain.h>
#include <exaDEM/annular/annular_boundary.hpp>

namespace exaDEM {
using namespace exanb;

class AnnularBoundaryNode : public OperatorNode {
  ADD_SLOT(Vec3d, center, INPUT, Vec3d{0, 0, 0}, DocString{"point of the rotation axis (parallel to z)"});
  ADD_SLOT(double, angle, INPUT, REQUIRED, DocString{"sector angle in degrees, in (0,180]"});
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(AnnularBoundary, annular_bc, OUTPUT);

 public:
  inline std::string documentation() const final {
    return R"EOF(
Defines an angular periodic sector around an axis parallel to z: particles leaving the sector through one edge
re-enter through the other one, rotated (position, velocities, orientation, moments).
The sector starts on the +x direction from the axis. The domain y-min must contain the axis, x and y must not be
periodic, and the domain extension must be disabled. Cells are not deformed: the cells of the domain outside the
sector stay empty.

YAML example:

  annular_boundary:
    center: [0, 0, 0]
    angle: 30
)EOF";
  }

  inline void execute() final {
    const AnnularBoundary bc(*center, *angle * M_PI / 180.0);
    const std::string err = bc.check(*domain);
    if (!err.empty()) {
      fatal_error() << "annular_boundary: " << err << std::endl;
    }
    lout << "Annular boundary: axis (" << bc.center.x << ", " << bc.center.y << ") // z, angle " << *angle << " deg"
         << std::endl;
    *annular_bc = bc;
  }
};

ONIKA_AUTORUN_INIT(annular_boundary) {
  OperatorNodeFactory::instance()->register_factory("annular_boundary", make_simple_operator<AnnularBoundaryNode>);
}
}  // namespace exaDEM
