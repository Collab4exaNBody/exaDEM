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

#include <exaDEM/shapes.hpp>

namespace exaDEM {
using namespace exanb;
class EnableOBBTree : public OperatorNode {
  ADD_SLOT(shapes, shapes_collection, INPUT_OUTPUT, REQUIRED, DocString{"Collection of shapes"});
  ADD_SLOT(bool, verbosity, INPUT, false, PRIVATE);

 public:
  inline std::string documentation() const final {
    return R"EOF( 
        This operator builds the OBB tree of every shape. It is optional: nbh_polyhedron builds the missing
        OBB trees itself when the global variable enable_obb_tree is true.

        YAML example:

          - enable_obb_tree:
             verbosity: false
    	)EOF";
  }

  inline void execute() final { shapes_collection->build_missing_obb_trees(*verbosity); }
};

// === register factories ===
ONIKA_AUTORUN_INIT(enable_obb_tree) {
  OperatorNodeFactory::instance()->register_factory("enable_obb_tree", make_simple_operator<EnableOBBTree>);
}
}  // namespace exaDEM
