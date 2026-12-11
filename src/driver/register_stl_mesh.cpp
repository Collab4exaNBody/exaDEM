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
#include <mpi.h>
#include <onika/math/quaternion.h>
#include <onika/math/quaternion_yaml.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <exaDEM/drivers.hpp>
#include <exaDEM/shape.hpp>
#include <exaDEM/shape_reader.hpp>
#include <exaDEM/stl_mesh_to_driver.hpp>

namespace exaDEM {
using namespace onika::scg;
class RegisterRShapeDriver : public OperatorNode {
  const Driver_params default_params = Driver_params();
  static constexpr RShapeDriverFields default_rshape_fields = RShapeDriverFields();

  ADD_SLOT(Drivers, drivers, INPUT_OUTPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(int, id, INPUT, REQUIRED, DocString{"Driver index"});
  ADD_SLOT(std::string, filename, INPUT, REQUIRED, DocString{"Input filename"});
  ADD_SLOT(
      RShapeDriverFields, state, INPUT, default_rshape_fields,
      DocString{
          "Define the center, velocity, angular velocity and the orientatation. Default is: state: {center: [0,0,0], "
          "vel: [0,0,0], vrot: [0,0,0], quat: [1,0,0,0]}."});
  ADD_SLOT(Driver_params, params, INPUT, default_params,
           DocString{"List of params, motion type, motion vectors .... Default is { motion_type: STATIONARY}."});
  ADD_SLOT(double, minkowski, INPUT, REQUIRED, DocString{"Minkowski radius value"});
  ADD_SLOT(bool, binary, INPUT, false,
           DocString{"Binary mode, it only works if the shape is composed of triangles. Default is false."});
  ADD_SLOT(double, scale, INPUT, OPTIONAL, DocString{"Rescale your RShapeDriver"});
  ADD_SLOT(Vec3d, deform, INPUT, OPTIONAL, DocString{"Deform your shape [uniaxial]. Usage: deform: [x, y, z]"});
  ADD_SLOT(double, rcut_inc, INPUT,
           DocString{"value added to the search distance to update neighbor list less frequently. in physical space"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator add a R-Shape driver to the drivers list.

        YAML example (piston above the particles):

          - register_stl_mesh:
             id: 2
             filename: piston_haut.stl
             minkowski: 0.001
             state: { center: [0.0, 0.0, 9.], quat: [1,0,0,0], mass: 1, surface: 161.47 }
             params: { motion_type: LINEAR_COMPRESSIVE_MOTION, motion_vector: [0,0,-1], sigma: 0.5, damprate: 0.5 }
             )EOF";
  }

  inline std::string operator_name() { return "register_stl_mesh/rshape"; }

  inline void execute() final {
    std::string output_name = *filename;
    std::string old_extension_stl = ".stl";
    std::string old_extension_shp = ".shp";
    bool is_stl(false), is_shp(false);
    std::string::size_type it_stl = output_name.find(old_extension_stl);
    std::string::size_type it_shp = output_name.find(old_extension_shp);
    if (it_stl != std::string::npos) {
      is_stl = true;
    }
    if (it_shp != std::string::npos) {
      is_shp = true;
    }
    if ((is_stl == false) && (is_shp == false)) {
      color_log::error(operator_name(), "Wrong file extension, available formats: [shp or stl]");
    }
    if ((is_stl == true) && (is_shp == true)) {
      color_log::error(operator_name(),
                       "The file name contains the stings \"shp\" and \"stl\", impossible to deduce the file format.");
    }

    assert(is_stl != is_shp);
    shape shp;

    if (is_stl) {
      STLMeshReader reader;
      reader(*filename, *binary);
      output_name.erase(it_stl, old_extension_stl.length());
      shp = build_shape(reader, output_name);
    } else if (is_shp) {
      // not optimized
      bool big_shape = true;
      shp = read_shp(output_name, big_shape);
      if (shp.compute_Im() != Vec3d{0, 0, 0}) {
        if (state->mass_ < 1e100) {  // mass defined by the user (see RShapeDriverFields::mass_)
          color_log::warning(operator_name(), "Override inertia using shape I/m");
          state->inertia_ = shp.compute_Im() * state->mass_;
        } else {
          color_log::warning(operator_name(), "Shape I/m is ignored because the mass is not defined");
        }
      }
    }

    if (scale.has_value()) {
      if (*scale != 1.0 && *scale > 0.0) {
        shp.rescale(*scale, false);
        shp.write_paraview();  // replace
      } else {
        if (*scale <= 0.0) {
          color_log::error(operator_name(), "Impossible to rescale the mesh, scale <= 0.0.");
        } else if (*scale == 1.0) {
          color_log::warning(operator_name(), "rescale mesh option is ignored, scale = 1.0.");
        }
      }
    }

    if (deform.has_value()) {
      const Vec3d d = *deform;

      if (d.x <= 0.0 || d.y <= 0.0 || d.z <= 0.0) {
        color_log::error(operator_name(), "Impossible to deform: factors must be strictly positive (x,y,z > 0).");
      }

      if (d.x != 1.0 || d.y != 1.0 || d.z != 1.0) {
        shp.deform(d);
        shp.write_paraview();
      }
    }

    shp.set_radius(*minkowski);
    // shp.increase_obb(*rcut_inc);
    shp.increase_obb(shp.minkowski());

    exaDEM::RShapeDriver driver = {*state, params->input_motion_type_};
    driver.shp_ = shp;
    driver.initialize(*params);
    drivers->add_driver(*id, driver, *params);
    exanb::lout << "========= STL Mesh ==============" << std::endl;
    exanb::lout << "Name     = " << *filename << std::endl;
    exanb::lout << "=================================" << std::endl;
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(register_rshape_driver) {
  OperatorNodeFactory::instance()->register_factory("register_stl_mesh", make_simple_operator<RegisterRShapeDriver>);
  OperatorNodeFactory::instance()->register_factory("register_rshape", make_simple_operator<RegisterRShapeDriver>);
}
}  // namespace exaDEM
