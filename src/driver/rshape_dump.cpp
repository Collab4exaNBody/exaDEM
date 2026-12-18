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
#include <exaDEM/rshape.hpp>
#include <exaDEM/shape_writer.hpp>

namespace exaDEM {
void RShapeDriver::dump_state(std::stringstream& stream) const {
  stream << "{ center: [" << fields_.center_ << "]";
  stream << ", vel: [" << fields_.vel_ << "]";
  stream << ", vrot: [" << fields_.vrot_ << "]";
  if (fields_.surface_ > 0) {
    stream << ", surface: " << fields_.surface_;
  }
  if (fields_.drive_by_mom_) {
    stream << ", moment: [" << fields_.applied_mom_ << "], inertia: [" << fields_.inertia_ << "]";
  }
  stream << ", quat: [" << fields_.quat_.w << "," << fields_.quat_.x << "," << fields_.quat_.y << "," << fields_.quat_.z
         << "]";
  if (is_force_motion(motion_type_)) {
    stream << ", mass: " << fields_.mass_;
  }
  stream << " }";
}

void RShapeDriver::dump(const std::string& header, int indent, const Driver_params& motion, int id,
                        const std::string& path, std::stringstream& stream) const {
  const std::string filename = path + shp_.name_ + ".shp";
  dump_driver(*this, header, indent, motion, id, stream, [&](const std::string& pad) {
    stream << pad << "filename: " << filename << std::endl;
    stream << pad << "minkowski: " << shp_.minkowski() << std::endl;
  });
  write_shp(shp_, filename);
}
}  // namespace exaDEM
