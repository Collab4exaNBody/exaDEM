// Copyright (C) <vincent.richefeu@3sr-grenoble.fr>
//
// This file is part of TOOFUS (TOols OFten USued)
//
// It can not be copied and/or distributed without the express
// permission of the authors.
// It is coded for academic purposes.
//
// Note
// Without a license, the code is copyrighted by default.
// People can read the code, but they have no legal right to use it.
// To use the code, you must contact the author directly and ask permission.

#ifndef OBB_TREE_HPP
#define OBB_TREE_HPP

#include <onika/math/basic_types.h>
#include <onika/math/basic_types_operators.h>
#include <onika/math/math_utils.h>
#include <onika/math/quaternion_operators.h>

#include <algorithm>  // for std::sort
#include <utility>    // for std::pair
#include <vector>

#include "OBB.hpp"
#include "obb_fit.hpp"

/**
 * This is simply an OBB with some additional data
 */
template <class T>
class OBBbundle {
 public:
  OBB obb;
  T data;
  std::vector<exanb::Vec3d> points;  // used for fitting sets of 'leafs'

  OBBbundle() {}
  OBBbundle(const OBB& obb_) : obb(obb_) {}
  OBBbundle(const OBB& obb_, T data_) : obb(obb_), data(data_) {}
};

template <class T>
class OBBnode {
 public:
  OBB boundary;
  OBBnode* first = nullptr;
  OBBnode* second = nullptr;
  T data;
  OBBnode() : boundary(), first(nullptr), second(nullptr) {}
  bool isLeaf() { return (first == nullptr && second == nullptr); }
  bool isLeaf() const { return (first == nullptr && second == nullptr); }
};

template <class T>
class OBBtree {
 public:
  OBBnode<T>* root = nullptr;  // the root of the OBB-tree

  OBBtree() : root(nullptr) {}
  ~OBBtree() { reset(root); }

  // exaDEM stores OBBtree as a by-value member of `shape`, which is routinely
  // copied (shapes::add_shape, container growth). Without an explicit deep
  // copy, the compiler-generated copy would duplicate the raw `root` pointer
  // and both instances would later delete the same nodes (double free).
  OBBtree(const OBBtree& other) : root(cloneTree(other.root)) {}

  OBBtree& operator=(const OBBtree& other) {
    if (this != &other) {
      reset(root);
      root = cloneTree(other.root);
    }
    return *this;
  }

  OBBtree(OBBtree&& other) noexcept : root(other.root) { other.root = nullptr; }

  OBBtree& operator=(OBBtree&& other) noexcept {
    if (this != &other) {
      reset(root);
      root = other.root;
      other.root = nullptr;
    }
    return *this;
  }

  static OBBnode<T>* cloneTree(const OBBnode<T>* node) {
    if (node == nullptr) {
      return nullptr;
    }
    OBBnode<T>* copy = new OBBnode<T>();
    copy->boundary = node->boundary;
    copy->data = node->data;
    copy->first = cloneTree(node->first);
    copy->second = cloneTree(node->second);
    return copy;
  }

  void reset(OBBnode<T>*& node) {
    if (node == nullptr) {
      return;
    }

    // first delete subtrees
    reset(node->first);
    reset(node->second);

    // then delete the node
    delete node;
    node = nullptr;
  }

  static void subdivide(std::vector<OBBbundle<T>>& OBBs, std::vector<OBBbundle<T>>& first_OBBs,
                        std::vector<OBBbundle<T>>& second_OBBs) {
    if (OBBs.size() <= 1) {
      return;
    } else if (OBBs.size() == 2) {
      first_OBBs.push_back(std::move(OBBs[0]));
      second_OBBs.push_back(std::move(OBBs[1]));
      return;
    }

    // find the axis of greatest extension
    exanb::Mat3d C = OBBtree::getCovarianceMatrix(OBBs);
    exanb::Vec3d eigvec[3];
    double eigval[3];
    // eigenvalues of a covariance matrix are >= 0, so sorting by absolute
    // value (as symmetric_matrix_eigensystem does, ascending) also sorts
    // them by value: eigvec[2] is the greatest-variance direction.
    exanb::symmetric_matrix_eigensystem(C, eigvec, eigval);
    const exanb::Vec3d& u = eigvec[2];

    // project onto this axis
    std::vector<std::pair<double, size_t>> proj;
    proj.reserve(OBBs.size());
    for (size_t i = 0; i < OBBs.size(); i++) {
      proj.push_back(std::make_pair(exanb::dot(OBBs[i].obb.center, u), i));
    }

    // By default the sort function sorts the vector elements on basis of first
    // element of pairs.
    std::sort(proj.begin(), proj.end());

    // distribute
    // OBBs is consumed: bundles are moved, not copied
    size_t half = proj.size() / 2;
    first_OBBs.reserve(half);
    second_OBBs.reserve(proj.size() - half);
    for (size_t i = 0; i < half; i++) {
      first_OBBs.push_back(std::move(OBBs[proj[i].second]));
    }
    for (size_t i = half; i < proj.size(); i++) {
      second_OBBs.push_back(std::move(OBBs[proj[i].second]));
    }
  }

  // Calls f(point) on every point of the bundles.
  static auto for_each_point(const std::vector<OBBbundle<T>>& OBBs) {
    return [&OBBs](auto&& f) {
      for (const auto& bundle : OBBs) {
        for (const auto& p : bundle.points) {
          f(p);
        }
      }
    };
  }

  // Build the covariance matrix with the points in OBB bundles
  static exanb::Mat3d getCovarianceMatrix(const std::vector<OBBbundle<T>>& OBBs) {
    return exaDEM::covariance_matrix(for_each_point(OBBs));
  }

  static OBB fitOBB(const std::vector<OBBbundle<T>>& OBBs, double radius = 0.0) {
    if (OBBs.empty()) {
      std::cerr << "@OBBtree::fitOBB, OBBs is empty!!\n";
      return OBB();
    }
    return exaDEM::fit_obb(for_each_point(OBBs), radius);
  }

  // Warning: never call the following recursive function with empty OBBs
  // Usage:
  // OBBtree obbtree;
  // obbtree.root = OBBtree::recursiveBuild(obbtree.root, OBBbundles, radius);
  static OBBnode<T>* recursiveBuild(OBBnode<T>* node, std::vector<OBBbundle<T>>& OBBs, double radius = 0.0) {
    if (OBBs.size() >= 1 && node == nullptr) {
      node = new OBBnode<T>();
      node->boundary = OBBtree<T>::fitOBB(OBBs, radius);
    } else {
      return nullptr;
    }

    if (OBBs.size() == 1) {
      node->data = OBBs[0].data;
      return node;
    }

    std::vector<OBBbundle<T>> first_subOBBs;
    std::vector<OBBbundle<T>> second_subOBBs;
    OBBtree<T>::subdivide(OBBs, first_subOBBs, second_subOBBs);

    if (!first_subOBBs.empty() && node->first == nullptr) {
      node->first = OBBtree<T>::recursiveBuild(node->first, first_subOBBs, radius);
    }
    if (!second_subOBBs.empty() && node->second == nullptr) {
      node->second = OBBtree<T>::recursiveBuild(node->second, second_subOBBs, radius);
    }
    return node;
  }

  // Usage:
  // std::vector<std::pair<myData, myData>> intersections;
  // OBBtree::TreeIntersectionIds(obbtree1.root, obbtree2.root, intersections,
  //                              scaleFactorA, scaleFactorB, enlargeValue,
  //                              posB_relativeTo_posA, QB_relativeTo_QA);
  static void TreeIntersectionIds(const OBBnode<T>* nodeA, const OBBnode<T>* nodeB,
                                  std::vector<std::pair<T, T>>& intersections, const double scaleFactorA,
                                  const double scaleFactorB, const double enlargeValue,
                                  const exanb::Vec3d& posB_relativeTo_posA, const exanb::Quaternion& QB_relativeTo_QA) {
    if (nodeA == nullptr || nodeB == nullptr) {
      return;
    }

    OBB BoundaryA = nodeA->boundary;
    BoundaryA.center *= scaleFactorA;
    BoundaryA.extent *= scaleFactorA;
    BoundaryA.enlarge(enlargeValue);

    OBB movedBoundaryB = nodeB->boundary;
    movedBoundaryB.center *= scaleFactorB;
    movedBoundaryB.extent *= scaleFactorB;
    movedBoundaryB.enlarge(enlargeValue);
    movedBoundaryB.rotate_in_place(QB_relativeTo_QA);
    movedBoundaryB.translate(posB_relativeTo_posA);

    if (BoundaryA.intersect(movedBoundaryB) == false) {
      return;
    }

    if (nodeA->isLeaf() && nodeB->isLeaf()) {
      intersections.push_back(std::pair<T, T>(nodeA->data, nodeB->data));
    } else if (!nodeA->isLeaf() && !nodeB->isLeaf()) {
      TreeIntersectionIds(nodeA->first, nodeB->first, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
      TreeIntersectionIds(nodeA->first, nodeB->second, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
      TreeIntersectionIds(nodeA->second, nodeB->first, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
      TreeIntersectionIds(nodeA->second, nodeB->second, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
    } else if (nodeA->isLeaf() && !nodeB->isLeaf()) {
      TreeIntersectionIds(nodeA, nodeB->first, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
      TreeIntersectionIds(nodeA, nodeB->second, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
    } else if (!nodeA->isLeaf() && nodeB->isLeaf()) {
      TreeIntersectionIds(nodeA->first, nodeB, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
      TreeIntersectionIds(nodeA->second, nodeB, intersections, scaleFactorA, scaleFactorB, enlargeValue,
                          posB_relativeTo_posA, QB_relativeTo_QA);
    }
  }

  static void OBBIntersectionIds(const OBB& obb, const OBBnode<T>* node, std::vector<T>& intersections) {
    if (node == nullptr) {
      return;
    }

    if (obb.intersect(node->boundary) == false) {
      return;
    }

    if (node->isLeaf()) {
      intersections.push_back(node->data);
    } else if (!node->isLeaf()) {
      OBBIntersectionIds(obb, node->first, intersections);
      OBBIntersectionIds(obb, node->second, intersections);
    }
  }
};

#endif /* end of include guard: OBB_TREE_HPP */
