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
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <onika/string_utils.h>
#include <exanb/core/domain.h>

#include <exaDEM/drivers.hpp>
#include <exaDEM/paraview_driver.hpp>

namespace exaDEM {
using namespace exanb;
class ParaviewDriver : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(Drivers, drivers, INPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(long, timestep, INPUT, REQUIRED, DocString{"Iteration number"});
  ADD_SLOT(std::string, dir_name, INPUT, REQUIRED, DocString{"Main output directory."});

 public:
  inline std::string documentation() const final {
    return R"EOF(
           This operator creates a parview file of RShapeDriver(s).)EOF";
  }

  inline void execute() final {
    std::string path = *dir_name + "/ParaviewOutputFiles/";

    int mpi_rank;
    int mpi_size;
    MPI_Comm_rank(*mpi, &mpi_rank);
    MPI_Comm_size(*mpi, &mpi_size);

    if (mpi_rank == 0) {
      std::filesystem::create_directories(path);
    }
    MPI_Barrier(*mpi);

    std::vector<info_ball> balls;
    std::vector<info_surface> surfaces;
    std::vector<info_cylinder> cylinders;
    for (size_t id = 0; id < drivers->get_size(); id++) {
      if (drivers->type(id) == DRIVER_TYPE::UNDEFINED) {
        continue;
      }
      const int idx = static_cast<int>(id);
      drivers->apply(idx, [&](auto& drv) {
        using DriverT = std::decay_t<decltype(drv)>;
        if constexpr (std::is_same_v<DriverT, RShapeDriver>) {
          if (static_cast<int>(id % mpi_size) == mpi_rank) {
            drv.shp_.write_move_paraview(path, *timestep, drv.fields_.center_, drv.fields_.quat_,
                                         drv.shp_.name_ + "_" + std::to_string(idx));
          }
        } else if (mpi_rank == 0) {
          if constexpr (std::is_same_v<DriverT, Ball>) {
            balls.push_back({idx, drv.fields_.center_, drv.fields_.radius_, drv.fields_.vel_});
          } else if constexpr (std::is_same_v<DriverT, Surface>) {
            surfaces.push_back({idx, drv.fields_.normal_, drv.fields_.offset_, drv.fields_.vel_});
          } else if constexpr (std::is_same_v<DriverT, Cylinder>) {
            cylinders.push_back({idx, drv.fields_.center_, drv.compute_normal(), drv.fields_.radius_});
          }
        }
      });
    }

    if (balls.size() > 0) {
      std::filesystem::path dir(path);
      std::string driver_ball_name = "driver_balls_%010d.vtk";
      driver_ball_name = onika::format_string(driver_ball_name, *timestep);
      write_balls_paraview(balls, path, driver_ball_name);
    }
    if (surfaces.size() > 0) {
      std::filesystem::path dir(path);
      std::string driver_surface_name = "driver_surfaces_%010d.vtk";
      driver_surface_name = onika::format_string(driver_surface_name, *timestep);
      write_surfaces_paraview(*domain, surfaces, path, driver_surface_name);
    }
    if (cylinders.size() > 0) {
      std::filesystem::path dir(path);
      std::string driver_cylinder_name = "driver_cylinders_%010d.vtk";
      driver_cylinder_name = onika::format_string(driver_cylinder_name, *timestep);
      write_cylinder_paraview(*domain, cylinders, path, driver_cylinder_name);
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(paraview_driver) {
  OperatorNodeFactory::instance()->register_factory("paraview_driver", make_simple_operator<ParaviewDriver>);
}
}  // namespace exaDEM
