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
#pragma once

namespace exaDEM {
/** Common API to access contact force parameters. */

template <typename ContactParamsT>
struct SingleMatContactParamsTAccessor {
  const ContactParamsT cpt_;
  ONIKA_HOST_DEVICE_FUNC inline const ContactParamsT& operator()(int typeA, int typeB) const { return cpt_; }
};

// Row-major table: n_rows_ groups x size_ (groups or drivers)
template <typename ContactParamsT>
struct MultiMatContactParamsTAccessor {
  const ContactParamsT* cpt_;
  const int n_rows_;
  const int size_;
  ONIKA_HOST_DEVICE_FUNC inline const ContactParamsT& operator()(int typeA, int typeB) const {
    assert(typeA < n_rows_);
    assert(typeB < size_);
    return cpt_[typeA * size_ + typeB];
  }
};
}  // namespace exaDEM
