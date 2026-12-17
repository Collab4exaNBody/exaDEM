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

// exaNBody

#include <exanb/core/grid_fields.h>

// exaDEM

#include <exaDEM/experimental/gpu_compat.hpp>
#include <onika/parallel/block_parallel_for.h>
#include <exaDEM/experimental/filter_pair_particle.hpp>
#include <exaDEM/experimental/polyhedron/nbh_gpu/nbh_storage.hpp>
#include <exaDEM/polyhedron/vertices.hpp>
#include <exaDEM/shape_detection.hpp>
#include <exaDEM/shapes.hpp>

namespace exaDEM {

/* Run an exclusive prefix sum on device memory using CUB (synchronous). */
template <typename T>
inline void exclusive_scan_device(const T* input, T* output, size_t count, onikaStream_t st = 0) {
  void* d_tmp = nullptr;
  size_t tmp_bytes = 0;
  gpu::get_last_error();  // clear errors left by previous kernel launches
  ONIKA_CU_CHECK_ERRORS(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, input, output, count, st));
  ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MALLOC(&d_tmp, tmp_bytes));
  ONIKA_CU_CHECK_ERRORS(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, input, output, count, st));
  ONIKA_CU_STREAM_SYNCHRONIZE(st);
  ONIKA_CU_CHECK_ERRORS(ONIKA_CU_FREE(d_tmp));
}

/**
 * @brief Storage for particle pairs (output of neighbor search).
 *
 * Holds the cell and particle indices of each detected pair, along with
 * the ghost tag and a back-reference to the originating cell pair.
 */
struct ParticlePairStorage {
  template <typename T>
  using VectorT = onika::memory::CudaMMVector<T>;
  VectorT<uint32_t> cell_i_;         ///< Cell index of particle i
  VectorT<uint32_t> cell_j_;         ///< Cell index of particle j
  VectorT<uint16_t> p_i_;            ///< Index of particle i within its cell
  VectorT<uint16_t> p_j_;            ///< Index of particle j within its cell
  VectorT<uint8_t> ghost_;           ///< Ghost tag per pair
  VectorT<uint32_t> cell_pair_idx_;  ///< Index of the cell pair this particle pair came from
  size_t size_ = 0;                  ///< Current number of stored particle pairs

  /**
   * @brief Resize all internal vectors to hold n particle pairs.
   * @param n New number of particle pairs.
   */
  void resize(size_t n) {
    cell_i_.resize(n);
    cell_j_.resize(n);
    p_i_.resize(n);
    p_j_.resize(n);
    ghost_.resize(n);
    cell_pair_idx_.resize(n);
    size_ = n;
  }
};

/**
 * @brief Packed particle data for detection and initialization.
 */
struct ParticleDetectPack {
  Quaternion quat_;              ///< Particle orientation as a quaternion
  Vec3d r_;                      ///< Particle position
  uint64_t id_;                  ///< Unique particle ID
  exanb::ParticleTypeInt type_;  ///< Particle type (integer code)
  double radius_;                ///< Particle radius
  double homothety_;             ///< Scaling factor applied to particle size
};

/**
 * @brief Load a ParticleDetectPack from a cell container at index i.
 * @tparam CellsT Type of the cell container (must support field access via operator[])
 * @param cell Reference to the cell container
 * @param i Index of the particle in the cell
 * @return ParticleDetectPack with all particle information
 */
template <typename CellsT>
ONIKA_HOST_DEVICE_FUNC inline ParticleDetectPack load(CellsT& cell, size_t i) {
  ParticleDetectPack p;

  // Load orientation
  p.quat_ = cell[field::orient][i];

  // Load position
  p.r_.x = cell[field::rx][i];
  p.r_.y = cell[field::ry][i];
  p.r_.z = cell[field::rz][i];

  // Load identification and type
  p.id_ = cell[field::id][i];
  p.type_ = cell[field::type][i];

  // Load radius and scaling factor
  p.radius_ = cell[field::radius][i];
  p.homothety_ = cell[field::homothety][i];

  return p;
}

// ============================================================
// Stage 1: Count particle pairs per cell pair
// 1 block = 1 cell pair, threads iterate particle pairs
// ============================================================
template <int BLOCKX, int BLOCKY, bool IGNORE_PAIR, typename CellsT>
__global__ __launch_bounds__(64, 8) void CountParticlePairsKernel(CellsT cells, size_t* __restrict__ owner_cells,
                                                                  size_t* __restrict__ partner_cells,
                                                                  uint8_t* __restrict__ ghost_flags, double rcut_inc,
                                                                  const shape* __restrict__ shps,
                                                                  VertexField* __restrict__ vertex_fields,
                                                                  int* __restrict__ pair_counts, size_t num_cell_pairs,
                                                                  IgnorePairsGPU::View ignore_pairs) {
  using BlockReduce = cub::BlockReduce<int, BLOCKX, cub::BLOCK_REDUCE_RAKING, BLOCKY>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  size_t idx = blockIdx.x;
  if (idx >= num_cell_pairs) return;

  uint32_t cell_a = owner_cells[idx];
  uint32_t cell_b = partner_cells[idx];
  auto& cA = cells[cell_a];
  auto& cB = cells[cell_b];
  size_t nA = cA.size();
  size_t nB = cB.size();
  const bool check_ignore = IGNORE_PAIR && ignore_pairs.has_pairs_to_ignore(cell_a);

  int count = 0;

  for (size_t pa = threadIdx.y; pa < nA; pa += blockDim.y) {
    auto body_a = load(cA, pa);
    const auto& shpa = shps[body_a.type_];

    AABB aabb_a = {body_a.r_ - body_a.radius_ - rcut_inc, body_a.r_ + body_a.radius_ + rcut_inc};

    for (size_t pb = threadIdx.x; pb < nB; pb += blockDim.x) {
      const uint64_t id_b = cB[field::id][pb];
      if (body_a.id_ >= id_b) continue;
      if constexpr (IGNORE_PAIR) {  // Skip pairs that are flagged to be ignored
        if (check_ignore && ignore_pairs(cell_a, body_a.id_, id_b)) continue;
      }
      auto body_b = load(cB, pb);

      if (!exanb::is_inside_threshold(aabb_a, body_b.r_, body_b.radius_)) continue;

      Vec3d r = body_b.r_ - body_a.r_;
      double rmax = body_a.radius_ + body_b.radius_ + rcut_inc;
      if (dot(r, r) > rmax * rmax) continue;

      // OBB test
      const auto& shpb = shps[body_b.type_];
      OBB obb_a = compute_obb(shpa.obb_, body_a.r_, body_a.quat_, body_a.homothety_);
      obb_a.enlarge(rcut_inc);
      OBB obb_b = compute_obb(shpb.obb_, body_b.r_, body_b.quat_, body_b.homothety_);
      if (obb_a.intersect(obb_b)) {
        count++;
      }
    }
  }

  int aggregate = BlockReduce(temp_storage).Sum(count);
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0) pair_counts[idx] = aggregate;
}

// ============================================================
// Stage 2: Fill particle pair arrays
// 1 block = 1 cell pair
// ============================================================
template <int BLOCKX, int BLOCKY, bool IGNORE_PAIR, typename CellsT>
__global__ __launch_bounds__(64, 8) void FillParticlePairsKernel(
    CellsT cells, size_t* __restrict__ owner_cells, size_t* __restrict__ partner_cells,
    uint8_t* __restrict__ ghost_flags, double rcut_inc, const shape* __restrict__ shps,
    VertexField* __restrict__ vertex_fields, int* __restrict__ pair_offsets,
    // output
    uint32_t* __restrict__ out_cell_i, uint32_t* __restrict__ out_cell_j, uint16_t* __restrict__ out_p_i,
    uint16_t* __restrict__ out_p_j, uint8_t* __restrict__ out_ghost, uint32_t* __restrict__ out_cell_pair_idx,
    size_t num_cell_pairs, IgnorePairsGPU::View ignore_pairs) {
  using BlockScan = cub::BlockScan<int, BLOCKX, cub::BLOCK_SCAN_RAKING, BLOCKY>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  size_t idx = blockIdx.x;
  if (idx >= num_cell_pairs) return;

  uint32_t cell_a = owner_cells[idx];
  uint32_t cell_b = partner_cells[idx];
  uint8_t ghost_flag = ghost_flags[idx];
  auto& cA = cells[cell_a];
  auto& cB = cells[cell_b];
  size_t nA = cA.size();
  size_t nB = cB.size();
  const bool check_ignore = IGNORE_PAIR && ignore_pairs.has_pairs_to_ignore(cell_a);

  int count = 0;

  // First pass: count (for BlockScan)
  for (size_t pa = threadIdx.y; pa < nA; pa += blockDim.y) {
    auto body_a = load(cA, pa);
    const auto& shpa = shps[body_a.type_];
    AABB aabb_a = {body_a.r_ - body_a.radius_ - rcut_inc, body_a.r_ + body_a.radius_ + rcut_inc};

    for (size_t pb = threadIdx.x; pb < nB; pb += blockDim.x) {
      const uint64_t id_b = cB[field::id][pb];
      if (body_a.id_ >= id_b) continue;
      if constexpr (IGNORE_PAIR) {  // Skip pairs that are flagged to be ignored
        if (check_ignore && ignore_pairs(cell_a, body_a.id_, id_b)) continue;
      }
      auto body_b = load(cB, pb);
      if (!exanb::is_inside_threshold(aabb_a, body_b.r_, body_b.radius_)) continue;
      Vec3d r = body_b.r_ - body_a.r_;
      double rmax = body_a.radius_ + body_b.radius_ + rcut_inc;
      if (dot(r, r) > rmax * rmax) continue;
      const auto& shpb = shps[body_b.type_];
      OBB obb_a = compute_obb(shpa.obb_, body_a.r_, body_a.quat_, body_a.homothety_);
      obb_a.enlarge(rcut_inc);
      OBB obb_b = compute_obb(shpb.obb_, body_b.r_, body_b.quat_, body_b.homothety_);
      if (obb_a.intersect(obb_b)) count++;
    }
  }

  int prefix = 0;
  BlockScan(temp_storage).ExclusiveSum(count, prefix);
  __syncthreads();
  prefix += pair_offsets[idx];

  // Second pass: fill
  int write_idx = 0;
  for (size_t pa = threadIdx.y; pa < nA; pa += blockDim.y) {
    auto body_a = load(cA, pa);
    const auto& shpa = shps[body_a.type_];
    AABB aabb_a = {body_a.r_ - body_a.radius_ - rcut_inc, body_a.r_ + body_a.radius_ + rcut_inc};

    for (size_t pb = threadIdx.x; pb < nB; pb += blockDim.x) {
      const uint64_t id_b = cB[field::id][pb];
      if (body_a.id_ >= id_b) continue;
      if constexpr (IGNORE_PAIR) {  // Skip pairs that are flagged to be ignored
        if (check_ignore && ignore_pairs(cell_a, body_a.id_, id_b)) continue;
      }
      auto body_b = load(cB, pb);
      if (!exanb::is_inside_threshold(aabb_a, body_b.r_, body_b.radius_)) continue;
      Vec3d r = body_b.r_ - body_a.r_;
      double rmax = body_a.radius_ + body_b.radius_ + rcut_inc;
      if (dot(r, r) > rmax * rmax) continue;
      const auto& shpb = shps[body_b.type_];
      OBB obb_a = compute_obb(shpa.obb_, body_a.r_, body_a.quat_, body_a.homothety_);
      obb_a.enlarge(rcut_inc);
      OBB obb_b = compute_obb(shpb.obb_, body_b.r_, body_b.quat_, body_b.homothety_);
      if (obb_a.intersect(obb_b)) {
        int pos = prefix + write_idx;
        out_cell_i[pos] = cell_a;
        out_cell_j[pos] = cell_b;
        out_p_i[pos] = static_cast<uint16_t>(pa);
        out_p_j[pos] = static_cast<uint16_t>(pb);
        out_ghost[pos] = ghost_flag;
        out_cell_pair_idx[pos] = static_cast<uint32_t>(idx);
        write_idx++;
      }
    }
  }
}

// Stages 3 and 4: one onika block per particle pair (PCCP). On the GPU the block is kPairBlockThreads threads,
// seen as a kPairBlockX x kPairBlockY grid; on the host (block size 1) the pair is processed sequentially.
constexpr int kPairBlockX = 8;
constexpr int kPairBlockY = 8;
constexpr int kPairBlockThreads = kPairBlockX * kPairBlockY;

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define EXADEM_PAIR_BLOCK_DEVICE 1
#endif

struct PairBlockLayout {
  int tx, ty, bx, by;
  ONIKA_HOST_DEVICE_FUNC inline PairBlockLayout() {
    const int tid = ONIKA_CU_THREAD_IDX;
#ifdef EXADEM_PAIR_BLOCK_DEVICE
    bx = kPairBlockX;
    by = kPairBlockY;
#else
    bx = 1;
    by = 1;
#endif
    tx = tid % bx;
    ty = tid / bx;
  }
};

/// @brief Directional contact counts of one thread: VV, VE, VF (A->B), EE, VE, VF (B->A).
struct PairContactCounts {
  int c[6] = {0, 0, 0, 0, 0, 0};
};

template <typename BodyT>
ONIKA_HOST_DEVICE_FUNC inline PairContactCounts count_pair_contacts(const PairBlockLayout& l, double rcut_inc,
                                                                    const ParticleVertexView& va, const BodyT& a,
                                                                    const shape& shpa, const ParticleVertexView& vb,
                                                                    const BodyT& b, const shape& shpb) {
  const int nva = shpa.get_number_of_vertices();
  const int nea = shpa.get_number_of_edges();
  const int nfa = shpa.get_number_of_faces();
  const int nvb = shpb.get_number_of_vertices();
  const int neb = shpb.get_number_of_edges();
  const int nfb = shpb.get_number_of_faces();
  PairContactCounts r;
  for (int i = l.ty; i < nva; i += l.by) {
    for (int j = l.tx; j < nvb; j += l.bx)
      if (filter_vertex_vertex(rcut_inc, va, a.homothety_, i, &shpa, vb, b.homothety_, j, &shpb)) r.c[0]++;
    for (int j = l.tx; j < neb; j += l.bx)
      if (filter_vertex_edge(rcut_inc, va, a.homothety_, i, &shpa, vb, b.homothety_, j, &shpb)) r.c[1]++;
    for (int j = l.tx; j < nfb; j += l.bx)
      if (filter_vertex_face(rcut_inc, va, a.homothety_, i, &shpa, vb, b.homothety_, j, &shpb)) r.c[2]++;
  }
  for (int i = l.ty; i < nea; i += l.by)
    for (int j = l.tx; j < neb; j += l.bx)
      if (filter_edge_edge(rcut_inc, va, a.homothety_, i, &shpa, vb, b.homothety_, j, &shpb)) r.c[3]++;
  for (int j = l.ty; j < nvb; j += l.by) {
    for (int i = l.tx; i < nea; i += l.bx)
      if (filter_vertex_edge(rcut_inc, vb, b.homothety_, j, &shpb, va, a.homothety_, i, &shpa)) r.c[4]++;
    for (int i = l.tx; i < nfa; i += l.bx)
      if (filter_vertex_face(rcut_inc, vb, b.homothety_, j, &shpb, va, a.homothety_, i, &shpa)) r.c[5]++;
  }
  return r;
}

/// @brief Block-wide sum of NTypesPP counters (result valid on thread 0). Every thread of the block must call it.
ONIKA_HOST_DEVICE_FUNC inline void block_sum_pp(const int (&value)[InteractionTypeId::NTypesPP],
                                                int (&total)[InteractionTypeId::NTypesPP]) {
#ifdef EXADEM_PAIR_BLOCK_DEVICE
  using BlockReduce = cub::BlockReduce<int, kPairBlockThreads>;
  ONIKA_CU_BLOCK_SHARED typename BlockReduce::TempStorage tmp;
  for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
    total[t] = BlockReduce(tmp).Sum(value[t]);
    ONIKA_CU_BLOCK_SYNC();
  }
#else
  for (int t = 0; t < InteractionTypeId::NTypesPP; t++) total[t] = value[t];
#endif
}

/// @brief Block-wide exclusive prefix sum of NTypesPP counters, in thread order. Every thread of the block must call
/// it.
ONIKA_HOST_DEVICE_FUNC inline void block_exclusive_sum_pp(const int (&value)[InteractionTypeId::NTypesPP],
                                                          int (&prefix)[InteractionTypeId::NTypesPP]) {
#ifdef EXADEM_PAIR_BLOCK_DEVICE
  using BlockScan = cub::BlockScan<int, kPairBlockThreads, cub::BLOCK_SCAN_RAKING>;
  ONIKA_CU_BLOCK_SHARED typename BlockScan::TempStorage tmp;
  for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
    BlockScan(tmp).ExclusiveSum(value[t], prefix[t]);
    ONIKA_CU_BLOCK_SYNC();
  }
#else
  for (int t = 0; t < InteractionTypeId::NTypesPP; t++) prefix[t] = 0;
#endif
}

// ============================================================
// Stage 3: Count interactions per particle pair
// ============================================================
template <typename CellsT>
struct CountInteractionsPPFunc {
  CellsT cells;
  VertexField* vertex_fields;
  const shape* shps;
  double rcut_inc;
  const uint32_t* pp_cell_i;
  const uint32_t* pp_cell_j;
  const uint16_t* pp_p_i;
  const uint16_t* pp_p_j;
  InteractionTypePerCellCounter* count_data;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t idx) const {
    const PairBlockLayout l;
    const uint32_t cell_a = pp_cell_i[idx];
    const uint32_t cell_b = pp_cell_j[idx];
    const uint16_t pa = pp_p_i[idx];
    const uint16_t pb = pp_p_j[idx];
    const auto body_a = load(cells[cell_a], pa);
    const auto body_b = load(cells[cell_b], pb);
    const ParticleVertexView va = {pa, vertex_fields[cell_a]};
    const ParticleVertexView vb = {pb, vertex_fields[cell_b]};
    const PairContactCounts n =
        count_pair_contacts(l, rcut_inc, va, body_a, shps[body_a.type_], vb, body_b, shps[body_b.type_]);

    const int counts[InteractionTypeId::NTypesPP] = {n.c[0], n.c[1] + n.c[4], n.c[2] + n.c[5], n.c[3]};
    int total[InteractionTypeId::NTypesPP];
    block_sum_pp(counts, total);
    if (ONIKA_CU_THREAD_IDX == 0) {
      for (int t = 0; t < InteractionTypeId::NTypesPP; t++) count_data[idx][t] = total[t];
    }
  }
};

// ============================================================
// Stage 4: Fill Classifier per particle pair
// ============================================================
/// @brief Default history hook of FillInteractionsPPFunc: VV contacts start without friction.
struct NoPairHistory {
  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t, PlaceholderInteraction&) const {}
};

template <typename CellsT, typename HistoryT = NoPairHistory>
struct FillInteractionsPPFunc {
  CellsT cells;
  VertexField* vertex_fields;
  const shape* shps;
  double rcut_inc;
  const uint32_t* pp_cell_i;
  const uint32_t* pp_cell_j;
  const uint16_t* pp_p_i;
  const uint16_t* pp_p_j;
  const uint8_t* pp_ghost;
  const InteractionTypePerCellCounter* prefix_data;
  mutable InteractionParticleAccessor interactions;  // onika calls const functors
  HistoryT history = {};

  ONIKA_HOST_DEVICE_FUNC inline void add(int type, int& slot, PlaceholderInteraction& item) const {
    item.pair_.type_ = type;
    item.reset();
    interactions[type].set(slot, item);
    interactions[type].update(slot++, item);
  }

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t idx) const {
    const PairBlockLayout l;
    const uint32_t cell_a = pp_cell_i[idx];
    const uint32_t cell_b = pp_cell_j[idx];
    const uint16_t pa = pp_p_i[idx];
    const uint16_t pb = pp_p_j[idx];
    const auto body_a = load(cells[cell_a], pa);
    const auto body_b = load(cells[cell_b], pb);
    const shape& shpa = shps[body_a.type_];
    const shape& shpb = shps[body_b.type_];
    const ParticleVertexView vertices_a = {pa, vertex_fields[cell_a]};
    const ParticleVertexView vertices_b = {pb, vertex_fields[cell_b]};

    const int nva = shpa.get_number_of_vertices();
    const int nea = shpa.get_number_of_edges();
    const int nfa = shpa.get_number_of_faces();
    const int nvb = shpb.get_number_of_vertices();
    const int neb = shpb.get_number_of_edges();
    const int nfb = shpb.get_number_of_faces();

    const PairContactCounts n = count_pair_contacts(l, rcut_inc, vertices_a, body_a, shpa, vertices_b, body_b, shpb);
    const int count1 = n.c[0], count2 = n.c[1], count3 = n.c[2], count4 = n.c[3], count5 = n.c[4], count6 = n.c[5];

    // Slots of this thread in the classifier, per type
    const int counts[InteractionTypeId::NTypesPP] = {count1, count2 + count5, count3 + count6, count4};
    int prefix[InteractionTypeId::NTypesPP];
    block_exclusive_sum_pp(counts, prefix);
    const InteractionTypePerCellCounter sdata = prefix_data[idx];
    for (int t = 0; t < InteractionTypeId::NTypesPP; t++) prefix[t] += sdata[t];

    PlaceholderInteraction item = {};
    item.pair_.pi_.id_ = body_a.id_;
    item.pair_.pi_.cell_ = cell_a;
    item.pair_.pi_.p_ = pa;
    item.pair_.pj_.id_ = body_b.id_;
    item.pair_.pj_.cell_ = cell_b;
    item.pair_.pj_.p_ = pb;
    item.pair_.ghost_ = pp_ghost[idx];
    item.pair_.swap_ = false;

    // A -> B
    if (count1 > 0 || count2 > 0 || count3 > 0) {
      for (int i = l.ty; i < nva; i += l.by) {
        item.pair_.pi_.sub_ = i;
        if (count1 > 0) {
          for (int j = l.tx; j < nvb; j += l.bx) {
            if (filter_vertex_vertex(rcut_inc, vertices_a, body_a.homothety_, i, &shpa, vertices_b, body_b.homothety_,
                                     j, &shpb)) {
              item.pair_.pj_.sub_ = j;
              item.pair_.type_ = InteractionTypeId::VertexVertex;
              item.reset();
              history(idx, item);
              interactions[InteractionTypeId::VertexVertex].set(prefix[InteractionTypeId::VertexVertex], item);
              interactions[InteractionTypeId::VertexVertex].update(prefix[InteractionTypeId::VertexVertex]++, item);
            }
          }
        }
        if (count2 > 0) {
          for (int j = l.tx; j < neb; j += l.bx) {
            if (filter_vertex_edge(rcut_inc, vertices_a, body_a.homothety_, i, &shpa, vertices_b, body_b.homothety_, j,
                                   &shpb)) {
              item.pair_.pj_.sub_ = j;
              add(InteractionTypeId::VertexEdge, prefix[InteractionTypeId::VertexEdge], item);
            }
          }
        }
        if (count3 > 0) {
          for (int j = l.tx; j < nfb; j += l.bx) {
            if (filter_vertex_face(rcut_inc, vertices_a, body_a.homothety_, i, &shpa, vertices_b, body_b.homothety_, j,
                                   &shpb)) {
              item.pair_.pj_.sub_ = j;
              add(InteractionTypeId::VertexFace, prefix[InteractionTypeId::VertexFace], item);
            }
          }
        }
      }
    }

    // EE
    if (count4 > 0) {
      for (int i = l.ty; i < nea; i += l.by) {
        for (int j = l.tx; j < neb; j += l.bx) {
          if (filter_edge_edge(rcut_inc, vertices_a, body_a.homothety_, i, &shpa, vertices_b, body_b.homothety_, j,
                               &shpb)) {
            item.pair_.pi_.sub_ = i;
            item.pair_.pj_.sub_ = j;
            add(InteractionTypeId::EdgeEdge, prefix[InteractionTypeId::EdgeEdge], item);
          }
        }
      }
    }

    // B -> A
    if (count5 > 0 || count6 > 0) {
      gpu_swap(item.pair_.pi_.id_, item.pair_.pj_.id_);
      gpu_swap(item.pair_.pi_.cell_, item.pair_.pj_.cell_);
      gpu_swap(item.pair_.pi_.p_, item.pair_.pj_.p_);
      item.pair_.swap_ = true;
      for (int j = l.ty; j < nvb; j += l.by) {
        item.pair_.pi_.sub_ = j;
        if (count5 > 0) {
          for (int i = l.tx; i < nea; i += l.bx) {
            if (filter_vertex_edge(rcut_inc, vertices_b, body_b.homothety_, j, &shpb, vertices_a, body_a.homothety_, i,
                                   &shpa)) {
              item.pair_.pj_.sub_ = i;
              add(InteractionTypeId::VertexEdge, prefix[InteractionTypeId::VertexEdge], item);
            }
          }
        }
        if (count6 > 0) {
          for (int i = l.tx; i < nfa; i += l.bx) {
            if (filter_vertex_face(rcut_inc, vertices_b, body_b.homothety_, j, &shpb, vertices_a, body_a.homothety_, i,
                                   &shpa)) {
              item.pair_.pj_.sub_ = i;
              add(InteractionTypeId::VertexFace, prefix[InteractionTypeId::VertexFace], item);
            }
          }
        }
      }
    }
  }
};

/// @brief Launch options of the stage 3 and 4 functors: their cub block primitives need exactly kPairBlockThreads.
inline onika::parallel::BlockParallelForOptions pair_block_options() {
  if (onika::parallel::ParallelExecutionContext::gpu_block_size() < kPairBlockThreads) {
    color_log::error("nbh_gpu_pccp", "the GPU block size must be at least " + std::to_string(kPairBlockThreads));
  }
  onika::parallel::BlockParallelForOptions opts;
  opts.max_block_size = kPairBlockThreads;
  return opts;
}

}  // namespace exaDEM

namespace onika {
namespace parallel {
template <typename CellsT>
struct BlockParallelForFunctorTraits<exaDEM::CountInteractionsPPFunc<CellsT>> {
  static inline constexpr bool CudaCompatible = true;
};
template <typename CellsT, typename HistoryT>
struct BlockParallelForFunctorTraits<exaDEM::FillInteractionsPPFunc<CellsT, HistoryT>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

namespace exaDEM {

/// @brief Zeroes info_cell_pair.offset_/size_ for every cell pair, ahead of the atomic accumulation pass.
struct ResetCellPairCountsFunc {
  mutable onika::cuda::span<InteractionTypePerCellCounter> offset_;
  mutable onika::cuda::span<InteractionTypePerCellCounter> size_;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t cp) const {
    for (int t = 0; t < InteractionTypeId::NTypes; t++) {
      offset_[cp][t] = 0;
      size_[cp][t] = 0;
    }
  }
};

/// @brief Scatter-adds each particle pair's per-type interaction counts onto its owning cell pair.
struct AccumulateCellPairCountsFunc {
  onika::cuda::span<uint32_t> cell_pair_idx_;
  const InteractionTypePerCellCounter* __restrict__ count_per_pp_;
  mutable onika::cuda::span<InteractionTypePerCellCounter> size_;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t pp) const {
    const uint32_t cp = cell_pair_idx_[pp];
    for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
      ONIKA_CU_ATOMIC_ADD(size_[cp][t], count_per_pp_[pp][t]);
    }
  }
};

struct ExtractInteractionCountsFunc {
  onika::cuda::span<const InteractionTypePerCellCounter> counts_;
  // WARNING (TEMPORARY): todo remove mutable
  mutable onika::cuda::span<int> vv_;
  mutable onika::cuda::span<int> ve_;
  mutable onika::cuda::span<int> vf_;
  mutable onika::cuda::span<int> ee_;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t i) const {
    vv_[i] = counts_[i][0];
    ve_[i] = counts_[i][1];
    vf_[i] = counts_[i][2];
    ee_[i] = counts_[i][3];
  }
};

struct PackInteractionPrefixFunc {
  // WARNING (TEMPORARY): todo remove mutable
  mutable onika::cuda::span<InteractionTypePerCellCounter> prefix_;
  onika::cuda::span<const int> vv_;
  onika::cuda::span<const int> ve_;
  onika::cuda::span<const int> vf_;
  onika::cuda::span<const int> ee_;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(size_t i) const {
    prefix_[i][0] = vv_[i];
    prefix_[i][1] = ve_[i];
    prefix_[i][2] = vf_[i];
    prefix_[i][3] = ee_[i];
  }
};

template <typename ExecCtx>
inline void reconstruct_cell_pair_offsets(
    ParticlePairStorage& pp_storage, InteractionTypePerCellCounter* count_per_pp, size_t num_particle_pairs,
    size_t num_cell_pairs, CellPairStorage& info_cell_pair,
    onika::memory::CudaMMVector<int> (&cp_type_counts)[InteractionTypeId::NTypesPP],
    onika::memory::CudaMMVector<int> (&cp_type_prefix)[InteractionTypeId::NTypesPP],
    onika::parallel::ParallelExecutionQueue& queue, int lane, onikaStream_t st, ExecCtx& exec_ctx,
    const onika::parallel::ParallelForOptions& opts) {
  using onika::cuda::make_const_span;
  using onika::cuda::make_span;
  using onika::cuda::span;
  using onika::parallel::flush;
  using onika::parallel::set_lane;
  auto cp_accessor = info_cell_pair.view();

  for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
    cp_type_counts[t].resize(num_cell_pairs);
    cp_type_prefix[t].resize(num_cell_pairs);
  }

  ResetCellPairCountsFunc reset_func{cp_accessor.offset_, cp_accessor.size_};
  AccumulateCellPairCountsFunc accumulate_func{to_span(pp_storage.cell_pair_idx_), count_per_pp, cp_accessor.size_};
  ExtractInteractionCountsFunc extract_func{
      span<const InteractionTypePerCellCounter>{cp_accessor.size_.data(), num_cell_pairs}, make_span(cp_type_counts[0]),
      make_span(cp_type_counts[1]), make_span(cp_type_counts[2]), make_span(cp_type_counts[3])};

  queue << set_lane(lane) << parallel_for(num_cell_pairs, reset_func, exec_ctx("nbh_gpu::reset_cell_pair_counts"), opts)
        << parallel_for(num_particle_pairs, accumulate_func, exec_ctx("nbh_gpu::accumulate_cell_pair_counts"), opts)
        << parallel_for(num_cell_pairs, extract_func, exec_ctx("nbh_gpu::extract_cell_pair_counts"), opts) << flush;

  // Same stream as `lane` above: stream-ordered after extract_func, no host sync needed here.
  for (int t = 0; t < InteractionTypeId::NTypesPP; t++) {
    exclusive_scan_device(cp_type_counts[t].data(), cp_type_prefix[t].data(), num_cell_pairs, st);
  }

  PackInteractionPrefixFunc pack_func{cp_accessor.offset_, make_const_span(cp_type_prefix[0]),
                                      make_const_span(cp_type_prefix[1]), make_const_span(cp_type_prefix[2]),
                                      make_const_span(cp_type_prefix[3])};
  queue << set_lane(lane) << parallel_for(num_cell_pairs, pack_func, exec_ctx("nbh_gpu::pack_cell_pair_prefix"), opts)
        << flush;
}

}  // namespace exaDEM

namespace onika {
namespace parallel {
template <>
struct ParallelForFunctorTraits<exaDEM::ResetCellPairCountsFunc> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
template <>
struct ParallelForFunctorTraits<exaDEM::AccumulateCellPairCountsFunc> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
template <>
struct ParallelForFunctorTraits<exaDEM::ExtractInteractionCountsFunc> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
template <>
struct ParallelForFunctorTraits<exaDEM::PackInteractionPrefixFunc> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika