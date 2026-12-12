//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_FIELD_REMAPPER_HPP
#define ALBANY_FIELD_REMAPPER_HPP

#include "Albany_ThyraTypes.hpp"

#include <Teuchos_RCP.hpp>

namespace Albany {

/*
 * Maps field values from a source layout (e.g., the nodes of the mesh where a time series
 * is stored) to a target layout (e.g., the owned nodes of the current simulation mesh).
 *
 * The map need not be linear (e.g., bound-preserving or masked remaps are not). Remappers
 * that are linear may also expose themselves as a linear operator, but nothing relies on it.
 *
 * Multi-vectors are mapped column by column: each column is a component (or a layer).
 */
class FieldRemapper
{
public:
  virtual ~FieldRemapper () = default;

  virtual Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const = 0;
  virtual Teuchos::RCP<const Thyra_VectorSpace> targetSpace () const = 0;

  // dst = remap(src). src lives on sourceSpace(), dst on targetSpace(), with the
  // same number of columns. Collective on the comm of the spaces.
  virtual void remap (const Thyra_MultiVector& src, Thyra_MultiVector& dst) const = 0;

  // Whether remap is a plain copy (source and target spaces are the same)
  virtual bool isIdentity () const { return false; }

  // The remap as a linear operator, for remappers that are linear; null otherwise
  virtual Teuchos::RCP<const Thyra_LinearOp> linearOp () const { return Teuchos::null; }
};

} // namespace Albany

#endif // ALBANY_FIELD_REMAPPER_HPP
