//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_IDENTITY_FIELD_REMAPPER_HPP
#define ALBANY_IDENTITY_FIELD_REMAPPER_HPP

#include "Albany_FieldRemapper.hpp"

#include <Thyra_DefaultIdentityLinearOp_decl.hpp>
#include <Teuchos_TestForException.hpp>

#include <stdexcept>

namespace Albany {

// The remapper for data already laid out on the target space: remap is a copy
class IdentityFieldRemapper : public FieldRemapper
{
public:
  explicit IdentityFieldRemapper (const Teuchos::RCP<const Thyra_VectorSpace>& vs)
   : m_vs (vs)
  {
    TEUCHOS_TEST_FOR_EXCEPTION (m_vs.is_null(), std::invalid_argument,
        "Error! IdentityFieldRemapper needs a valid vector space.\n");
  }

  Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const override { return m_vs; }
  Teuchos::RCP<const Thyra_VectorSpace> targetSpace () const override { return m_vs; }

  void remap (const Thyra_MultiVector& src, Thyra_MultiVector& dst) const override {
    dst.assign(src);
  }

  bool isIdentity () const override { return true; }

  Teuchos::RCP<const Thyra_LinearOp> linearOp () const override {
    return Thyra::identity(m_vs);
  }

private:
  Teuchos::RCP<const Thyra_VectorSpace> m_vs;
};

} // namespace Albany

#endif // ALBANY_IDENTITY_FIELD_REMAPPER_HPP
