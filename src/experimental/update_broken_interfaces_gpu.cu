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

#ifdef ONIKA_CUDA_VERSION

#include <mpi.h>
#include <algorithm>

// onika
#include <onika/cuda/cuda_context.h>
#include <onika/parallel/parallel_for.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// exaNBody
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>

// exaDEM
#include <exaDEM/classifier/classifier.hpp>
#include <exaDEM/experimental/gpu_compat.hpp>
#include <exaDEM/experimental/polyhedron/nbh_gpu/nbh_gpu_pccp.hpp>
#include <exaDEM/experimental/polyhedron/nbh_gpu/nbh_utils.hpp>
#include <exaDEM/forcefield/contact_force_accessor.hpp>
#include <exaDEM/forcefield/contact_parameters.hpp>
#include <exaDEM/forcefield/multimat_parameters.hpp>
#include <exaDEM/interface/broken_ghost_exchange.hpp>
#include <exaDEM/interface/interface.hpp>
#include <exaDEM/shapes.hpp>

namespace exaDEM {
using namespace exanb;

namespace broken_gpu {

/** @brief Raw device buffer (no host initialization, unlike CudaMMVector). */
template <typename T>
struct DeviceBuffer {
  T* ptr_ = nullptr;
  size_t capacity_ = 0;

  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() {
    if (ptr_) ONIKA_CU_FREE(ptr_);
  }
  T* reserve(size_t n) {
    if (n > capacity_) {
      if (ptr_) ONIKA_CU_CHECK_ERRORS(ONIKA_CU_FREE(ptr_));
      capacity_ = std::max(n, 2 * capacity_);
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MALLOC(&ptr_, capacity_ * sizeof(T)));
    }
    return ptr_;
  }
  T* data() const { return ptr_; }
};

template <typename T>
inline T read_device(const T* ptr, onikaStream_t st) {
  T value;
  ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MEMCPY(&value, ptr, sizeof(T), st));
  ONIKA_CU_CHECK_ERRORS(ONIKA_CU_STREAM_SYNCHRONIZE(st));
  return value;
}

/** @brief Broken bond of an OwnerGhost interface, sent to the PartnerGhost copies (48 bytes). */
struct BrokenGhostBond {
  uint64_t id_i;
  uint64_t id_j;
  uint32_t sub_i;
  uint32_t sub_j;
  Vec3d friction;
};
static_assert(sizeof(BrokenGhostBond) == 48);

/** @brief Raw pointers on the InnerBond fields used by this pipeline. */
struct BondFields {
  const uint64_t* id_i;
  const uint64_t* id_j;
  const uint32_t* cell_i;
  const uint32_t* cell_j;
  const uint16_t* p_i;
  const uint16_t* p_j;
  const uint32_t* sub_i;
  const uint32_t* sub_j;
  const uint8_t* swap;
  const uint8_t* ghost;
  Vec3d* friction;
  uint8_t* unbroken;

  ONIKA_HOST_DEVICE_FUNC inline void owner_partner(size_t b, uint32_t& cell_a, uint16_t& p_a, uint32_t& cell_b,
                                                   uint16_t& p_b) const {
    if (!swap[b]) {
      cell_a = cell_i[b], p_a = p_i[b], cell_b = cell_j[b], p_b = p_j[b];
    } else {
      cell_a = cell_j[b], p_a = p_j[b], cell_b = cell_i[b], p_b = p_i[b];
    }
  }
};

inline BondFields make_bond_fields(Classifier::WaveIB::View& v) {
  return {v[attr::id_i].data(), v[attr::id_j].data(),  v[attr::cell_i].data(),   v[attr::cell_j].data(),
          v[attr::p_i].data(),  v[attr::p_j].data(),   v[attr::sub_i].data(),    v[attr::sub_j].data(),
          v[attr::swap].data(), v[attr::ghost].data(), v[attr::friction].data(), v[attr::unbroken].data()};
}

/** @brief Where the friction history of a broken pair comes from: local bonds or received ghost bonds. */
struct PairHistoryRef {
  uint32_t begin;
  uint32_t size;
  uint8_t from_ghost;
};

struct Plus {
  ONIKA_HOST_DEVICE_FUNC inline uint32_t operator()(uint32_t a, uint32_t b) const { return a + b; }
  // CountInteractionsPPKernel only writes the PP counters.
  ONIKA_HOST_DEVICE_FUNC inline InteractionTypePerCellCounter operator()(const InteractionTypePerCellCounter& a,
                                                                         const InteractionTypePerCellCounter& b) const {
    InteractionTypePerCellCounter r = {};
    for (int t = 0; t < InteractionTypeId::NTypesPP; t++) r[t] = a[t] + b[t];
    return r;
  }
};

/** @brief cub primitives with persistent temporary storage, one host sync each. */
struct DeviceOps {
  DeviceBuffer<char> tmp_;
  DeviceBuffer<uint64_t> num_;

  void* tmp(size_t bytes) { return tmp_.reserve(std::max<size_t>(bytes, 1)); }

  /** @brief out[k] = i for every i < n such that pred(i). Returns the count. */
  template <typename PredT>
  size_t select(size_t n, PredT pred, DeviceBuffer<uint32_t>& out, onikaStream_t st) {
    if (n == 0) return 0;
    gpu::counting_iterator<uint32_t> in(0);
    size_t bytes = 0;
    ONIKA_CU_CHECK_ERRORS(cub::DeviceSelect::If(nullptr, bytes, in, out.reserve(n), num_.reserve(1), n, pred, st));
    ONIKA_CU_CHECK_ERRORS(cub::DeviceSelect::If(tmp(bytes), bytes, in, out.data(), num_.data(), n, pred, st));
    return read_device(num_.data(), st);
  }

  /** @brief Selected indices first (in order), rejected ones at the rear in reverse order. Returns the count. */
  template <typename PredT>
  size_t partition(size_t n, PredT pred, DeviceBuffer<uint32_t>& out, onikaStream_t st) {
    if (n == 0) return 0;
    gpu::counting_iterator<uint32_t> in(0);
    size_t bytes = 0;
    ONIKA_CU_CHECK_ERRORS(cub::DevicePartition::If(nullptr, bytes, in, out.reserve(n), num_.reserve(1), n, pred, st));
    ONIKA_CU_CHECK_ERRORS(cub::DevicePartition::If(tmp(bytes), bytes, in, out.data(), num_.data(), n, pred, st));
    return read_device(num_.data(), st);
  }

  /** @brief Exclusive prefix sum, returns the total. */
  template <typename T>
  T exclusive_sum(const T* in, T* out, size_t n, onikaStream_t st) {
    if (n == 0) return T{};
    ONIKA_CU_CHECK_ERRORS(gpu::get_last_error());
    size_t bytes = 0;
    ONIKA_CU_CHECK_ERRORS(cub::DeviceScan::ExclusiveScan(nullptr, bytes, in, out, Plus{}, T{}, n, st));
    ONIKA_CU_CHECK_ERRORS(cub::DeviceScan::ExclusiveScan(tmp(bytes), bytes, in, out, Plus{}, T{}, n, st));
    T last[2];
    ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MEMCPY(&last[0], in + n - 1, sizeof(T), st));
    ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MEMCPY(&last[1], out + n - 1, sizeof(T), st));
    ONIKA_CU_CHECK_ERRORS(ONIKA_CU_STREAM_SYNCHRONIZE(st));
    return Plus{}(last[1], last[0]);
  }
};

struct IsBroken {
  const uint8_t* break_interface;
  ONIKA_HOST_DEVICE_FUNC inline bool operator()(size_t i) const { return break_interface[i] != 0; }
};

struct IsOwnerGhost {
  const uint32_t* broken;
  const Interface* interfaces;
  const uint8_t* ghost;
  ONIKA_HOST_DEVICE_FUNC inline bool operator()(size_t i) const {
    return ghost[interfaces[broken[i]].loc_] == InteractionPair::OwnerGhost;
  }
};

struct IsMatched {
  const int* first;
  ONIKA_HOST_DEVICE_FUNC inline bool operator()(size_t i) const { return first[i] >= 0; }
};

// Same rule as broken_interface_friction_updater.
template <typename CellsT, typename CpT>
struct FrictionUpdateFunc {
  const uint32_t* broken;
  const Interface* interfaces;
  BondFields b;
  CellsT cells;
  CpT cp;
  const double* dn;
  const Vec3d* fn;
  const Vec3d* ft;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t t) const {
    const Interface itf = interfaces[broken[t]];
    const size_t o = itf.loc_;
    const auto type_a = cells[b.cell_i[o]][field::group][b.p_i[o]];
    const auto type_b = cells[b.cell_j[o]][field::group][b.p_j[o]];
    const double mu = cp(type_a, type_b).mu_;
    for (size_t j = o; j < o + itf.size_; j++) {
      b.unbroken[j] = false;
      const double ftn = norm(ft[j]);
      const double threshold = mu * norm(fn[j]);
      if (ftn > threshold && ftn > 0) b.friction[j] = ft[j] * threshold / ftn;
      if (dn[j] > 0) b.friction[j] = Vec3d{0, 0, 0};
    }
  }
};

struct GhostSizesFunc {
  const uint32_t* ghost_sel;
  const uint32_t* broken;
  const Interface* interfaces;
  uint32_t* sizes;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t t) const { sizes[t] = interfaces[broken[ghost_sel[t]]].size_; }
};

struct PackGhostFunc {
  const uint32_t* ghost_sel;
  const uint32_t* broken;
  const Interface* interfaces;
  const uint32_t* offsets;
  BondFields b;
  BrokenGhostBond* send;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t t) const {
    const Interface itf = interfaces[broken[ghost_sel[t]]];
    BrokenGhostBond* out = send + offsets[t];
    for (size_t j = 0; j < itf.size_; j++) {
      const size_t s = itf.loc_ + j;
      out[j] = {b.id_i[s], b.id_j[s], b.sub_i[s], b.sub_j[s], b.friction[s]};
    }
  }
};

ONIKA_HOST_DEVICE_FUNC inline bool key_less(const BrokenGhostBond& a, uint64_t id_i, uint64_t id_j) {
  return a.id_i < id_i || (a.id_i == id_i && a.id_j < id_j);
}

// recv is sorted by (id_i, id_j): first[p] = first received bond of the PartnerGhost interface p, or -1.
struct MatchPartnerFunc {
  const Interface* partner;
  BondFields b;
  const BrokenGhostBond* recv;
  size_t n_recv;
  int* first;
  uint32_t* count;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t p) const {
    first[p] = -1;
    const Interface itf = partner[p];
    const size_t o = itf.loc_;
    if (!b.unbroken[o]) return;
    const uint64_t id_i = b.id_i[o], id_j = b.id_j[o];
    size_t lo = 0, hi = n_recv;
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      if (key_less(recv[mid], id_i, id_j))
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo == n_recv || recv[lo].id_i != id_i || recv[lo].id_j != id_j) return;
    size_t end = lo;
    while (end < n_recv && recv[end].id_i == id_i && recv[end].id_j == id_j) end++;
    first[p] = lo;
    count[p] = end - lo;
    for (size_t j = o; j < o + itf.size_; j++) {
      b.unbroken[j] = false;
      b.friction[j] = Vec3d{0, 0, 0};
    }
  }
};

struct PairArrays {
  uint32_t* cell_i;
  uint32_t* cell_j;
  uint16_t* p_i;
  uint16_t* p_j;
  uint8_t* ghost;
  PairHistoryRef* hist;
};

struct LocalPairsFunc {
  const uint32_t* broken;
  const Interface* interfaces;
  BondFields b;
  PairArrays pairs;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t t) const {
    const Interface itf = interfaces[broken[t]];
    const size_t o = itf.loc_;
    b.owner_partner(o, pairs.cell_i[t], pairs.p_i[t], pairs.cell_j[t], pairs.p_j[t]);
    pairs.ghost[t] = b.ghost[o];
    pairs.hist[t] = {static_cast<uint32_t>(o), static_cast<uint32_t>(itf.size_), 0};
  }
};

struct PartnerPairsFunc {
  size_t shift;
  const uint32_t* matched;
  const Interface* partner;
  const int* first;
  const uint32_t* count;
  BondFields b;
  PairArrays pairs;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t t) const {
    const uint32_t p = matched[t];
    const size_t o = partner[p].loc_;
    const size_t d = shift + t;
    b.owner_partner(o, pairs.cell_i[d], pairs.p_i[d], pairs.cell_j[d], pairs.p_j[d]);
    pairs.ghost[d] = InteractionPair::PartnerGhost;
    pairs.hist[d] = {static_cast<uint32_t>(first[p]), count[p], 1};
  }
};

struct TypeBase {
  int v[InteractionTypeId::NTypesPP];
};

struct AddBaseFunc {
  InteractionTypePerCellCounter* prefix;
  TypeBase base;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t i) const {
    for (int t = 0; t < InteractionTypeId::NTypesPP; t++) prefix[i][t] += base.v[t];
  }
};

// Same matching rules as add_broken_interface_contacts (local) and add_broken_interface_ghost_contacts (ghost).
struct BrokenPairHistory {
  const PairHistoryRef* hist;
  BondFields b;
  const BrokenGhostBond* recv;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t pair, PlaceholderInteraction& item) const {
    const PairHistoryRef r = hist[pair];
    const auto& pi = item.pair_.pi_;
    const auto& pj = item.pair_.pj_;
    for (uint32_t j = r.begin; j < r.begin + r.size; j++) {
      if (r.from_ghost) {
        if (recv[j].sub_i == pi.sub_ && recv[j].sub_j == pj.sub_) {
          item.as<Interaction>()[attr::friction] = recv[j].friction;
          return;
        }
      } else if (!b.swap[j] && b.id_i[j] == pi.id_ && b.id_j[j] == pj.id_ && b.sub_i[j] == pi.sub_ &&
                 b.sub_j[j] == pj.sub_) {
        item.as<Interaction>()[attr::friction] = b.friction[j];
        return;
      }
    }
  }
};

/** @brief Device copy of a BrokenPairHistory: keeps FillInteractionsPPFunc within onika's functor size limit. */
struct BrokenPairHistoryPtr {
  const BrokenPairHistory* h;
  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t pair, PlaceholderInteraction& item) const { (*h)(pair, item); }
};

struct ClearFrictionFunc {
  const uint32_t* broken;
  const Interface* interfaces;
  Vec3d* friction;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t t) const {
    const Interface itf = interfaces[broken[t]];
    for (size_t j = itf.loc_; j < itf.loc_ + itf.size_; j++) friction[j] = Vec3d{0, 0, 0};
  }
};

// kept_rev: kept indices in reverse order (rear of the partition).
struct GatherKeptFunc {
  size_t n;
  const uint32_t* kept_rev;
  const Interface* in;
  Interface* out;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t i) const { out[i] = in[kept_rev[n - 1 - i]]; }
};

struct Scratch {
  DeviceOps ops_;
  DeviceBuffer<uint32_t> part_;       // broken local interfaces, then the kept ones (reversed)
  DeviceBuffer<uint32_t> ghost_sel_;  // indices (in broken_) of the OwnerGhost ones
  DeviceBuffer<uint32_t> sizes_;
  DeviceBuffer<uint32_t> offsets_;
  DeviceBuffer<BrokenGhostBond> send_;
  DeviceBuffer<BrokenGhostBond> recv_;
  DeviceBuffer<int> first_;
  DeviceBuffer<uint32_t> count_;
  DeviceBuffer<uint32_t> matched_;
  DeviceBuffer<uint32_t> cell_i_, cell_j_;
  DeviceBuffer<uint16_t> p_i_, p_j_;
  DeviceBuffer<uint8_t> ghost_;
  DeviceBuffer<PairHistoryRef> hist_;
  DeviceBuffer<InteractionTypePerCellCounter> counts_, prefix_;
  DeviceBuffer<Interface> interfaces_;
  DeviceBuffer<BrokenPairHistory> history_;
  BrokenPairHistory host_history_;  // source of the async copy into history_
  std::vector<BrokenGhostBond> host_send_, host_recv_;
};
}  // namespace broken_gpu
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <typename CellsT, typename CpT>
struct ParallelForFunctorTraits<exaDEM::broken_gpu::FrictionUpdateFunc<CellsT, CpT>> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
#define EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(F)                            \
  template <>                                                          \
  struct ParallelForFunctorTraits<exaDEM::broken_gpu::F> {             \
    static inline constexpr bool RequiresBlockSynchronousCall = false; \
    static inline constexpr bool CudaCompatible = true;                \
  };
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(GhostSizesFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(PackGhostFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(MatchPartnerFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(LocalPairsFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(PartnerPairsFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(AddBaseFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(ClearFrictionFunc)
EXADEM_BROKEN_GPU_FUNCTOR_TRAITS(GatherKeptFunc)
#undef EXADEM_BROKEN_GPU_FUNCTOR_TRAITS
}  // namespace parallel
}  // namespace onika

namespace exaDEM {
using namespace exanb;

template <typename GridT, class = AssertGridHasFields<GridT>>
class UpdateBrokenInterfacesGPU : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(GhostCommunicationScheme, ghost_comm_scheme, INPUT, REQUIRED);
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(CellVertexField, cvf, INPUT, REQUIRED, DocString{"Store vertex positions for every polyhedron"});
  ADD_SLOT(shapes, shapes_collection, INPUT, REQUIRED, DocString{"Collection of shapes"});
  ADD_SLOT(double, rcut_inc, INPUT, REQUIRED,
           DocString{"value added to the search distance to update neighbor list less frequently. in physical space"});
  ADD_SLOT(MultiMatParamsT<ContactParams>, multimat_cp, INPUT, REQUIRED,
           DocString{"List of contact parameters for simulations with multiple materials"});
  ADD_SLOT(Classifier, ic, INPUT_OUTPUT, DocString{"Interaction lists classified according to their types"});
  ADD_SLOT(InterfaceManager, im, INPUT_OUTPUT, DocString{"Interfaces built from the InnerBond interactions"});
  ADD_SLOT(bool, enable_broken_interface_contacts, INPUT, true,
           DocString{"If false, every broken interface requests a neighbor-list rebuild (previous behavior)."});
  ADD_SLOT(bool, broken_interface, INPUT_OUTPUT, REQUIRED,
           DocString{"In: an interface is broken. Out: a neighbor-list rebuild is required."});
  ADD_SLOT(bool, check_ghost_balance, INPUT, false,
           DocString{"Debug: global check that every broken OwnerGhost interface updated one PartnerGhost copy."});
  ADD_SLOT(broken_gpu::Scratch, scratch, PRIVATE, DocString{"Persistent device buffers"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        GPU version of broken_interface_friction_updater + add_broken_interface_ghost_contacts +
        add_broken_interface_contacts. Must run after apply_interface_fracture_criterion.

        YAML example:

          - update_broken_interfaces_gpu
      )EOF";
  }

  inline void execute() final {
    using namespace broken_gpu;
    using onika::parallel::block_parallel_for;
    using onika::parallel::flush;
    using onika::parallel::parallel_for;
    using onika::parallel::ParallelForOptions;
    using onika::parallel::set_lane;
    if (!(*broken_interface)) {
      return;  // globally consistent
    }
    if (global_cuda_ctx() == nullptr || !global_cuda_ctx()->has_devices()) {
      color_log::error("update_broken_interfaces_gpu", "This operator only works on GPU.");
    }

    ONIKA_CU_DEVICE_SYNCHRONIZE();
    // Clear a non-sticky error left by an unchecked call (e.g. a memory prefetch unsupported on WSL).
    if (onikaError_t pending = gpu::get_last_error(); pending != onikaSuccess) {
      ldbg << "update_broken_interfaces_gpu: clearing pending GPU error: " << gpu::error_string(pending) << std::endl;
    }

    // onika kernels, cub calls and copies all go through the stream of this lane, in order.
    constexpr int kLane = 0;
    auto& queue = parallel_execution_queue();
    onikaStream_t st = global_cuda_ctx()->getThreadStream(kLane);
    const ParallelForOptions opts;
    auto launch = [&](size_t n, const auto& func, const char* tag) {
      queue << set_lane(kLane) << parallel_for(n, func, parallel_execution_context(tag), opts) << flush;
    };

    Scratch& s = *scratch;
    InterfaceManager& interfaces = *im;
    const size_t n_interfaces = interfaces.size();
    auto ib_view = ic->get_sticked_interaction_wrapper();
    BondFields bonds = make_bond_fields(ib_view);
    const auto contact_state = ic->contact_state(InteractionTypeId::InnerBondId);
    const auto cells = grid->cells();
    const Interface* itf = interfaces.data_.data();

    // 1. Compaction + friction update
    const size_t k = s.ops_.partition(n_interfaces, IsBroken{interfaces.break_interface_.data()}, s.part_, st);
    const uint32_t* broken = s.part_.data();
    if (k > 0) {
      const auto cp = multimat_cp->get_multimat_accessor();
      FrictionUpdateFunc<decltype(cells), decltype(cp)> func = {broken,
                                                                itf,
                                                                bonds,
                                                                cells,
                                                                cp,
                                                                std::get<0>(contact_state),
                                                                std::get<2>(contact_state),
                                                                std::get<3>(contact_state)};
      launch(k, func, "friction_update");
    }

    *broken_interface = !(*enable_broken_interface_contacts);
    if (*broken_interface) {
      queue.wait(kLane);
      return;  // rebuild
    }

    // 2. Pack the bonds of the broken OwnerGhost interfaces
    const size_t m = s.ops_.select(k, IsOwnerGhost{broken, itf, bonds.ghost}, s.ghost_sel_, st);
    size_t n_send = 0;
    if (m > 0) {
      launch(m, GhostSizesFunc{s.ghost_sel_.data(), broken, itf, s.sizes_.reserve(m)}, "ghost_sizes");
      n_send = s.ops_.exclusive_sum(s.sizes_.data(), s.offsets_.reserve(m), m, st);
      launch(m, PackGhostFunc{s.ghost_sel_.data(), broken, itf, s.offsets_.data(), bonds, s.send_.reserve(n_send)},
             "pack_ghost");
      s.host_send_.resize(n_send);
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MEMCPY(s.host_send_.data(), s.send_.data(), n_send * sizeof(BrokenGhostBond), st));
      queue.wait(kLane);
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_STREAM_SYNCHRONIZE(st));
    }

    // 3. Neighbor exchange (host staging)
    exchange_with_ghost_neighbors(*mpi, *ghost_comm_scheme, s.host_send_.data(), n_send, s.host_recv_);
    const size_t n_recv = s.host_recv_.size();
    size_t q = 0;
    const size_t n_partner = interfaces.partner_ghost_data_.size();
    if (n_recv > 0) {
      std::stable_sort(s.host_recv_.begin(), s.host_recv_.end(),
                       [](const BrokenGhostBond& a, const BrokenGhostBond& b) { return key_less(a, b.id_i, b.id_j); });

      // 4. Match the PartnerGhost copies
      if (n_partner > 0) {
        ONIKA_CU_CHECK_ERRORS(
            ONIKA_CU_MEMCPY(s.recv_.reserve(n_recv), s.host_recv_.data(), n_recv * sizeof(BrokenGhostBond), st));
        launch(n_partner,
               MatchPartnerFunc{interfaces.partner_ghost_data_.data(), bonds, s.recv_.data(), n_recv,
                                s.first_.reserve(n_partner), s.count_.reserve(n_partner)},
               "match_partner");
        q = s.ops_.select(n_partner, IsMatched{s.first_.data()}, s.matched_, st);
      }
    }

    if (*check_ghost_balance) {
      check_broken_ghost_balance(*mpi, m, q, "update_broken_interfaces_gpu");
    }

    // 5. Contacts of the broken pairs (local first, then PartnerGhost)
    const size_t n_pairs = k + q;
    size_t n_contacts = 0;
    if (n_pairs > 0) {
      PairArrays pairs = {s.cell_i_.reserve(n_pairs), s.cell_j_.reserve(n_pairs), s.p_i_.reserve(n_pairs),
                          s.p_j_.reserve(n_pairs),    s.ghost_.reserve(n_pairs),  s.hist_.reserve(n_pairs)};
      if (k > 0) {
        launch(k, LocalPairsFunc{broken, itf, bonds, pairs}, "local_pairs");
      }
      if (q > 0) {
        launch(q,
               PartnerPairsFunc{k, s.matched_.data(), interfaces.partner_ghost_data_.data(), s.first_.data(),
                                s.count_.data(), bonds, pairs},
               "partner_pairs");
      }

      auto* vertex_fields = cvf->data();
      const shape* shps = shapes_collection->data();
      CountInteractionsPPFunc<decltype(cells)> count_pp = {cells,     vertex_fields, shps,
                                                           *rcut_inc, pairs.cell_i,  pairs.cell_j,
                                                           pairs.p_i, pairs.p_j,     s.counts_.reserve(n_pairs)};
      queue << set_lane(kLane)
            << block_parallel_for(n_pairs, count_pp, parallel_execution_context("count_interactions_pp"),
                                  pair_block_options())
            << flush;

      InteractionTypePerCellCounter* prefix = s.prefix_.reserve(n_pairs);
      const InteractionTypePerCellCounter totals = s.ops_.exclusive_sum(s.counts_.data(), prefix, n_pairs, st);
      TypeBase base;
      InteractionParticleAccessor accessor;
      for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
        const int typeID = InteractionTypeId::FirstIdParticle + t;
        base.v[t] = ic->extend_pp_tail(typeID, totals[t]);
        n_contacts += totals[t];
      }
      for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
        accessor[InteractionTypeId::FirstIdParticle + t] =
            ic->get_data<InteractionType::ParticleParticle>(InteractionTypeId::FirstIdParticle + t).view();
      }
      launch(n_pairs, AddBaseFunc{prefix, base}, "add_base");
      s.host_history_ = {pairs.hist, bonds, s.recv_.data()};
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MEMCPY(s.history_.reserve(1), &s.host_history_, sizeof(BrokenPairHistory), st));
      FillInteractionsPPFunc<decltype(cells), BrokenPairHistoryPtr> fill_pp = {
          cells,     vertex_fields, shps,        *rcut_inc, pairs.cell_i, pairs.cell_j,
          pairs.p_i, pairs.p_j,     pairs.ghost, prefix,    accessor,     {s.history_.data()}};
      queue << set_lane(kLane)
            << block_parallel_for(n_pairs, fill_pp, parallel_execution_context("fill_interactions_pp"),
                                  pair_block_options())
            << flush;
      ONIKA_CU_CHECK_ERRORS(gpu::get_last_error());
    }

    // 6. The friction now lives in the tail; drop the broken local interfaces.
    if (k > 0) {
      launch(k, ClearFrictionFunc{broken, itf, bonds.friction}, "clear_friction");
      const size_t n_kept = n_interfaces - k;
      if (n_kept > 0) {
        launch(n_kept, GatherKeptFunc{n_kept, broken + k, itf, s.interfaces_.reserve(n_kept)}, "gather_kept");
        ONIKA_CU_CHECK_ERRORS(
            ONIKA_CU_MEMCPY(interfaces.data_.data(), s.interfaces_.data(), n_kept * sizeof(Interface), st));
      }
      queue.wait(kLane);
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_STREAM_SYNCHRONIZE(st));
      interfaces.data_.resize(n_kept);
      interfaces.break_interface_.resize(n_kept);
      if (n_kept > 0) {
        ONIKA_CU_CHECK_ERRORS(gpu::memset_async(interfaces.break_interface_.data(), 0, n_kept, st));
      }
    }
    queue.wait(kLane);
    ONIKA_CU_CHECK_ERRORS(ONIKA_CU_STREAM_SYNCHRONIZE(st));
    ONIKA_CU_CHECK_ERRORS(gpu::get_last_error());

    ldbg << "update_broken_interfaces_gpu: " << k << " broken interfaces (" << m << " OwnerGhost, " << n_send
         << " bonds sent), " << n_recv << " bonds received, " << q << " PartnerGhost interfaces updated, " << n_contacts
         << " contacts created" << std::endl;
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(update_broken_interfaces_gpu) {
  OperatorNodeFactory::instance()->register_factory("update_broken_interfaces_gpu",
                                                    make_grid_variant_operator<UpdateBrokenInterfacesGPU>);
}
}  // namespace exaDEM
#endif
