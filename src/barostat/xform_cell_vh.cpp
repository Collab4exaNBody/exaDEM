#include <exanb/core/domain.h>
#include <onika/math/basic_types_operators.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

namespace exaDEM {
using namespace onika::scg;
using exanb::Domain;
using exanb::Mat3d;
using exanb::Vec3d;

class XFormCellVhNode : public OperatorNode {
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(double, dt, INPUT, REQUIRED);
  ADD_SLOT(Vec3d, cell_vh, INPUT_OUTPUT, Vec3d{0., 0., 0.});
  bool m_init = false;
  Vec3d m_prev = {1., 1., 1.};

 public:
  inline std::string documentation() const final {
    return R"EOF(
        [fork] cell_vh = (h(t) - h(t-dt)) / dt for an imposed diagonal xform, so that bond and contact laws use the
        affine velocity correction (DeformingCellXForm). Place right after xform_function.
      )EOF";
  }
  inline void execute() final {
    const Mat3d& xf = domain->xform();
    const Vec3d h = {xf.m11, xf.m22, xf.m33};
    Vec3d& vh = *cell_vh;
    if (m_init) {
      vh = Vec3d{(h.x - m_prev.x) / (*dt), (h.y - m_prev.y) / (*dt), (h.z - m_prev.z) / (*dt)};
    } else {
      vh = Vec3d{0., 0., 0.};
      m_init = true;
    }
    m_prev = h;
  }
};

ONIKA_AUTORUN_INIT(xform_cell_vh) {
  OperatorNodeFactory::instance()->register_factory("xform_cell_vh", make_simple_operator<XFormCellVhNode>);
}
}  // namespace exaDEM
