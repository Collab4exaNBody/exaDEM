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
#include <onika/math/basic_types.h>
#include <onika/math/basic_types_operators.h>
#include <onika/math/basic_types_stream.h>
#include <exanb/core/particle_type_id.h>
#include <exaDEM/shapes.hpp>
#include <exaDEM/shape/basic_shape/sphere.hpp>

namespace exaDEM {
using namespace exanb;
class AddShapeSphereOperator : public OperatorNode {
  ADD_SLOT(shapes, shapes_collection, INPUT_OUTPUT, DocString{"Collection of shapes"});
  ADD_SLOT(ParticleTypeMap, particle_type_map, INPUT_OUTPUT);
  ADD_SLOT(std::string, name, INPUT, "sphere", DocString{"Set Shape name."});
  ADD_SLOT(double, minkowski, INPUT, OPTIONAL, DocString{"Sphere radius (Minkowski radius). Default: 0.01."});
  ADD_SLOT(double, length, INPUT, OPTIONAL, DocString{"Sphere diameter, alternative to minkowski."});

 public:
  inline std::string documentation() const override final {
    return R"EOF( 
        This operator adds a sphere to the shape lists.

        YAML example:

					- add_sphere:
             name: MySphere
             minkowski: 0.0001

					- add_sphere:
             name: MySphere
             length: 0.0002
    )EOF";
  }

  inline void execute() override final {
    auto& ptm = *particle_type_map;
    if (minkowski.has_value() && length.has_value()) {
      color_log::error("add_sphere", "Define either minkowski (radius) or length (diameter), not both.");
    }
    double radius = 0.01;
    if (minkowski.has_value()) {
      radius = *minkowski;
    } else if (length.has_value()) {
      radius = 0.5 * (*length);
    }
    if (radius <= 0.0) {
      color_log::error("add_sphere", "The sphere radius must be strictly positive.");
    }
    lout << "Add Shape: " << *name << " radius: " << radius << std::endl;
    shape shp = basic_shape::create_sphere(*name, radius);
    register_shape(ptm, *shapes_collection, shp);
  };
};

// === register factories ===
ONIKA_AUTORUN_INIT(add_sphere_file) {
  OperatorNodeFactory::instance()->register_factory("add_sphere", make_simple_operator<AddShapeSphereOperator>);
}
}  // namespace exaDEM
