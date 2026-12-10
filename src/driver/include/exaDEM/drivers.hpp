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

#include <onika/flat_tuple.h>

#include <algorithm>
#include <array>
#include <exaDEM/ball.hpp>
#include <exaDEM/cylinder.hpp>
#include <exaDEM/driver_base.hpp>
#include <exaDEM/rshape.hpp>
#include <exaDEM/surface.hpp>
#include <iomanip>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace exaDEM {
namespace driver_detail {
template <class TupleT, template <class> class WrapT>
struct FlatTupleOf;
template <class... T, template <class> class WrapT>
struct FlatTupleOf<std::tuple<T...>, WrapT> {
  using type = onika::FlatTuple<WrapT<T>...>;
};
template <class T>
using RestrictPtr = T* __restrict__;
template <class T>
using SizeOf = size_t;

// Calls func(driver, motion) if the functor accepts the motion parameters, func(driver) otherwise.
template <class FuncT, class DriverT, class MotionT>
inline decltype(auto) invoke(FuncT& func, DriverT& driver, MotionT& motion) {
  if constexpr (std::is_invocable_v<FuncT&, DriverT&, MotionT&>) {
    return func(driver, motion);
  } else {
    return func(driver);
  }
}
}  // namespace driver_detail

struct Drivers {
  /**
   * @brief Alias template for a CUDA memory managed vector.
   * @tparam T The type of elements in the vector.
   */
  template <typename T>
  using vector_t = onika::memory::CudaMMVector<T>;

  struct DriverTypeAndIndex {
    DRIVER_TYPE type_ = DRIVER_TYPE::UNDEFINED;
    int index_ = -1;
  };

  vector_t<DriverTypeAndIndex> type_index_; /**< Vector storing the types of drivers. */
  /** just a duplicate on CPU to avoid weird copies from GPU */
  std::vector<DriverTypeAndIndex> type_index_cpu_; /**< Vector storing the types of drivers. */
  // vector_t<Driver_params> motion_; /**< Vector storing the motion drivers parameters. */
  std::vector<Driver_params> motion_; /**< Vector storing the motion data drivers. */
  typename driver_detail::FlatTupleOf<DriverTypes, vector_t>::type data_; /**< One vector per driver type. */

  /**
   * @brief Get the size of the Drivers collection.
   * @return The size of the Drivers collection.
   */
  inline size_t get_size() const { return type_index_.size(); }

  template <size_t driver_type>
  inline const auto& get_driver_vec() const {
    static_assert(driver_type != DRIVER_TYPE::UNDEFINED);
    return data_.get_nth_const<driver_type>();
  }

  template <size_t driver_type>
  inline auto& get_driver_vec() {
    static_assert(driver_type != DRIVER_TYPE::UNDEFINED);
    return data_.get_nth<driver_type>();
  }

  template <class T>
  inline const T& get_typed_driver(const int idx) const {
    constexpr DRIVER_TYPE t = get_type<T>();
    static_assert(t != DRIVER_TYPE::UNDEFINED);
    const auto& driver_vec = data_.get_nth_const<t>();
    assert(idx >= 0 && idx < type_index_.size());
    assert(type_index_[idx].type_ == t);
    assert(type_index_[idx].index_ >= 0 && type_index_[idx].index_ < driver_vec.size());
    return driver_vec[type_index_[idx].index_];
  }

  template <class T>
  inline T& get_typed_driver(const int idx) {
    constexpr DRIVER_TYPE t = get_type<T>();
    static_assert(t != DRIVER_TYPE::UNDEFINED);
    auto& driver_vec = data_.get_nth<t>();
    assert(idx >= 0 && idx < static_cast<int>(type_index_.size()));
    assert(type_index_[idx].type_ == t);
    assert(type_index_[idx].index_ >= 0 && type_index_[idx].index_ < static_cast<int>(driver_vec.size()));
    return driver_vec[type_index_[idx].index_];
  }

  /**
   * @brief Calls func on the driver idx with its concrete type, i.e. func(driver, motion) if func accepts the
   * motion parameters, func(driver) otherwise.
   */
  template <class FuncT>
  inline decltype(auto) apply(const int idx, FuncT&& func) {
    return apply_impl(*this, idx, func);
  }

  template <class FuncT>
  inline decltype(auto) apply(const int idx, FuncT&& func) const {
    return apply_impl(*this, idx, func);
  }

 private:
  template <size_t N = 0, class SelfT, class FuncT>
  static inline decltype(auto) apply_impl(SelfT& self, const int idx, FuncT& func) {
    assert(idx >= 0 && idx < static_cast<int>(self.type_index_cpu_.size()));
    const DriverTypeAndIndex& ti = self.type_index_cpu_[idx];
    if constexpr (N + 1 < DRIVER_TYPE_SIZE) {
      if (ti.type_ != N) {
        return apply_impl<N + 1>(self, idx, func);
      }
    } else if (ti.type_ != N) {
      exanb::fatal_error() << "Internal error: unsupported driver type encountered" << std::endl;
    }
    if constexpr (std::is_const_v<SelfT>) {
      return driver_detail::invoke(func, self.data_.template get_nth_const<N>()[ti.index_], self.motion_[idx]);
    } else {
      return driver_detail::invoke(func, self.data_.template get_nth<N>()[ti.index_], self.motion_[idx]);
    }
  }

 public:
  /**
   * @brief Adds a driver to the Drivers collection at the specified index.
   * @tparam T The type of driver to be added.
   * @param idx The index at which to add the driver.
   * @param Driver The driver to be added.
   * @details If the specified index is beyond the current size of the
   * collection, it will resize the collection accordingly. If a driver already
   * exists at the specified index, it will be replaced. If the type of driver
   * is undefined, it will throw a static assertion error.
   */
  template <typename T>
  inline void add_driver(const int idx, T& Driver, Driver_params& motion) {
    constexpr DRIVER_TYPE t = get_type<T>();
    static_assert(t != DRIVER_TYPE::UNDEFINED);
    const int size = type_index_.size();
    if (idx < size) {  // reallocation
      if (type(idx) != DRIVER_TYPE::UNDEFINED) {
        exanb::lout << "You are currently replacing the driver at index " << idx << ":" << std::endl;
        apply(idx, [](const auto& drv) { drv.print(); });
        remove_driver(idx);
      }
    } else {  // allocate
      type_index_.resize(idx + 1);
      type_index_cpu_.resize(idx + 1);
      motion_.resize(idx + 1);
    }
    type_index_[idx].type_ = t;
    type_index_cpu_[idx].type_ = t;
    auto& driver_vec = get_driver_vec<t>();
    type_index_[idx].index_ = driver_vec.size();
    type_index_cpu_[idx].index_ = driver_vec.size();
    driver_vec.push_back(Driver);
    motion_[idx] = motion;
  }

  /**
   * @brief Removes the driver idx from its type vector (the slot idx becomes UNDEFINED).
   */
  inline void remove_driver(const int idx) {
    const DriverTypeAndIndex removed = type_index_cpu_[idx];
    if (removed.type_ == DRIVER_TYPE::UNDEFINED) {
      return;
    }
    [&]<size_t... N>(std::index_sequence<N...>) {
      ((removed.type_ == N ? (void)data_.get_nth<N>().erase(data_.get_nth<N>().begin() + removed.index_) : void()),
       ...);
    }(std::make_index_sequence<DRIVER_TYPE_SIZE>{});
    for (size_t i = 0; i < type_index_cpu_.size(); i++) {
      if (type_index_cpu_[i].type_ == removed.type_ && type_index_cpu_[i].index_ > removed.index_) {
        type_index_cpu_[i].index_--;
        type_index_[i].index_--;
      }
    }
    type_index_cpu_[idx] = DriverTypeAndIndex{};
    type_index_[idx] = DriverTypeAndIndex{};
  }

  /**
   * @brief Clears the Drivers collection, removing all drivers.
   */
  void clear() {
    type_index_.clear();
    type_index_cpu_.clear();
    motion_.clear();
    [this]<size_t... N>(std::index_sequence<N...>) {
      (data_.get_nth<N>().clear(), ...);
    }(std::make_index_sequence<DRIVER_TYPE_SIZE>{});
  }

  // Accessors

  /**
   * @brief Returns the type of driver at the specified index.
   * @param idx The index of the driver.
   * @return The type of the driver at the specified index.
   */
  inline DRIVER_TYPE type(size_t idx) const {
    assert(idx < type_index_cpu_.size());
    return type_index_cpu_[idx].type_;
  }

  /**
   * @brief Returns the data related to the drvier motion of driver at the specified index.
   * @param idx The index of the driver.
   * @return The data related to the motion at the specified index.
   */
  inline Driver_params& get_motion(const int idx) {
    assert(idx < static_cast<int>(motion_.size()));
    assert(motion_.size() == type_index_.size());
    return motion_[idx];
  }

  /**
   * @brief Checks if all drivers in the collection are well-defined.
   * @return True if all drivers are well-defined, false otherwise.
   */
  inline bool well_defined() const {
    for (const auto& it : type_index_) {
      if (it.type_ == DRIVER_TYPE::UNDEFINED) {
        return false;
      }
    }
    return true;
  }

  /**
   * @brief Checks whether every driver in the collection is stationary.
   * @return True if all drivers were set up with a STATIONARY motion type,
   * false otherwise. An empty collection is considered stationary.
   */
  inline bool is_stationary() const {
    for (size_t i = 0; i < type_index_cpu_.size(); i++) {
      if (type_index_cpu_[i].type_ == DRIVER_TYPE::UNDEFINED) continue;
      if (!exaDEM::is_stationary(motion_[i].input_motion_type_)) return false;
    }
    return true;
  }

  /**
   * @brief Checks that the host-side cache used by is_stationary() (i.e.
   * motion_[i].input_motion_type_) still matches the motion type effectively
   * stored on each driver in data_ (the one GPU kernels read/write through
   * DriversGPUAccessor).
   * @return True if every driver agrees, false if at least one mismatch is found
   * (details are printed to exanb::lout).
   */
  inline bool check_motion_type_coherence() const {
    bool coherent = true;
    for (size_t i = 0; i < type_index_cpu_.size(); i++) {
      if (type_index_cpu_[i].type_ == DRIVER_TYPE::UNDEFINED) {
        continue;
      }
      const MotionType effective = apply(i, [](const auto& drv) { return drv.motion_type_; });
      if (effective != motion_[i].input_motion_type_) {
        exanb::lout << "Driver [" << i << "]: motion type mismatch between the CPU cache ("
                    << motion_type_to_string(motion_[i].input_motion_type_) << ") and the driver data ("
                    << motion_type_to_string(effective) << ")" << std::endl;
        coherent = false;
      }
    }
    return coherent;
  }

  /**
   * @brief Prints Drivers informations (one detailed block per driver) into the given stream.
   */
  template <class StreamT>
  inline void print_drivers_detailed(StreamT& out) const {
    for (size_t i = 0; i < this->get_size(); i++) {
      if (type_index_cpu_[i].type_ == DRIVER_TYPE::UNDEFINED) {
        continue;
      }
      out << "Driver [" << i << "]:" << std::endl;
      apply(i, [&out](const auto& drv, const Driver_params& motion) {
        drv.print(out);
        motion.print_driver_params(drv.motion_type_, out);
      });
    }
  }

  /**
   * @brief Prints Drivers informations, one detailed block per driver, to exanb::lout.
   */
  inline void print_drivers() const { print_drivers_detailed(exanb::lout); }

  /**
   * @brief Prints a compact table of the drivers (one column per driver, one label column) to exanb::lout.
   * @details Rows that do not apply to a given driver type are filled with "-".
   */
  inline void print_drivers_table() const {
    const size_t n = this->get_size();
    if (n == 0) {
      return;
    }

    static constexpr std::array<const char*, 11> row_labels = {
        "Index", "Type", "Motion Type", "Center", "Velocity", "AngVel", "Radius", "Axis", "Offset", "Normal", "Name"};

    std::vector<std::array<std::string, 11>> columns(n);
    for (size_t i = 0; i < n; i++) {
      auto& col = columns[i];
      col.fill("-");
      col[0] = std::to_string(i);
      auto t = type_index_cpu_[i].type_;
      col[1] = print(t);
      if (t == DRIVER_TYPE::UNDEFINED) {
        continue;
      }
      std::ostringstream oss;
      auto fmt = [&oss](const auto& v) -> std::string {
        oss.str("");
        oss << v;
        return oss.str();
      };
      col[2] = apply(i, [&](const auto& d) {
        using DriverT = std::decay_t<decltype(d)>;
        col[3] = fmt(d.fields_.center_);
        col[4] = fmt(d.fields_.vel_);
        col[5] = fmt(d.fields_.vrot_);
        if constexpr (std::is_same_v<DriverT, Cylinder>) {
          col[6] = fmt(d.fields_.radius_);
          col[7] = fmt(d.fields_.axis_);
        } else if constexpr (std::is_same_v<DriverT, Surface>) {
          col[8] = fmt(d.fields_.offset_);
          col[9] = fmt(d.fields_.normal_);
        } else if constexpr (std::is_same_v<DriverT, Ball>) {
          col[6] = fmt(d.fields_.radius_);
        } else if constexpr (std::is_same_v<DriverT, RShapeDriver>) {
          col[10] = d.shp_.name_;
        }
        return motion_type_to_string(d.motion_type_);
      });
    }

    size_t label_w = 0;
    for (auto* label : row_labels) {
      label_w = std::max(label_w, std::string(label).size());
    }
    std::vector<size_t> col_w(n, 0);
    for (size_t i = 0; i < n; i++) {
      for (size_t r = 0; r < row_labels.size(); r++) {
        col_w[i] = std::max(col_w[i], columns[i][r].size());
      }
    }

    std::ostringstream table;
    auto print_separator = [&]() {
      table << "+" << std::string(label_w + 2, '-');
      for (size_t i = 0; i < n; i++) {
        table << "+" << std::string(col_w[i] + 2, '-');
      }
      table << "+" << std::endl;
    };

    print_separator();
    for (size_t r = 0; r < row_labels.size(); r++) {
      table << "| " << std::left << std::setw(static_cast<int>(label_w)) << row_labels[r] << " ";
      for (size_t i = 0; i < n; i++) {
        table << "| " << std::left << std::setw(static_cast<int>(col_w[i])) << columns[i][r] << " ";
      }
      table << "|" << std::endl;
    }
    print_separator();

    exanb::lout << table.str();
  }

  /**
   * @brief Prints statistics about the drivers in the collection on a single line.
   * @details This function prints the total number of drivers and the count of
   * each driver type.
   */
  inline void stats_drivers() const {
    std::array<int, DRIVER_TYPE_SIZE> Count;  // defined in driver_base.h
    for (auto& it : Count) {
      it = 0;
    }
    for (const auto& it : type_index_cpu_) {
      ++Count[it.type_];
    }
    exanb::lout << "Drivers Stats: " << type_index_cpu_.size() << " drivers (";
    for (size_t t = 0; t < DRIVER_TYPE_SIZE; t++) {
      if (t != 0) {
        exanb::lout << ", ";
      }
      exanb::lout << print(DRIVER_TYPE(t)) << "s: " << Count[t];
    }
    exanb::lout << ")" << std::endl;
  }
};

// read only proxy for drivers list
struct DriversGPUAccessor {
  size_t nb_drivers_ = 0;
  Drivers::DriverTypeAndIndex* const __restrict__ type_index_ = nullptr;
  typename driver_detail::FlatTupleOf<DriverTypes, driver_detail::RestrictPtr>::type data_ = {};
  typename driver_detail::FlatTupleOf<DriverTypes, driver_detail::SizeOf>::type data_size_ = {};

  DriversGPUAccessor() = default;
  DriversGPUAccessor(const DriversGPUAccessor&) = default;
  DriversGPUAccessor(DriversGPUAccessor&&) = default;
  inline DriversGPUAccessor(Drivers& drvs)
      : nb_drivers_(drvs.type_index_.size()), type_index_(drvs.type_index_.data()) {
    [&]<size_t... N>(std::index_sequence<N...>) {
      ((data_.get_nth<N>() = drvs.data_.get_nth<N>().data(), data_size_.get_nth<N>() = drvs.data_.get_nth<N>().size()),
       ...);
    }(std::make_index_sequence<DRIVER_TYPE_SIZE>{});
  }

  /**
   * @brief Calls func(driver) on the driver idx with its concrete type. idx must be a defined driver.
   */
  template <size_t N = 0, class FuncT>
  ONIKA_HOST_DEVICE_FUNC inline decltype(auto) apply(const int idx, FuncT&& func) const {
    assert(idx >= 0 && idx < static_cast<int>(nb_drivers_));
    const Drivers::DriverTypeAndIndex& ti = type_index_[idx];
    if constexpr (N + 1 < DRIVER_TYPE_SIZE) {
      if (ti.type_ != N) {
        return apply<N + 1>(idx, func);
      }
    }
    assert(ti.type_ == N);
    return func(data_.get_nth_const<N>()[ti.index_]);
  }

  template <class T>
  ONIKA_HOST_DEVICE_FUNC inline T& get_typed_driver(const int idx) const {
    constexpr DRIVER_TYPE t = get_type<T>();
    static_assert(t != DRIVER_TYPE::UNDEFINED);
    auto* __restrict__ driver_vec = data_.get_nth_const<t>();
    [[maybe_unused]] const size_t driver_vec_size = data_size_.get_nth_const<t>();
    assert(idx >= 0 && idx < static_cast<int>(nb_drivers_));
    assert(type_index_[idx].type_ == t);
    assert(type_index_[idx].index_ >= 0 && type_index_[idx].index_ < static_cast<int>(driver_vec_size));
    return driver_vec[type_index_[idx].index_];
  }
};
}  // namespace exaDEM
