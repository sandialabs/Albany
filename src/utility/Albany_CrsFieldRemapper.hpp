//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_CRS_FIELD_REMAPPER_HPP
#define ALBANY_CRS_FIELD_REMAPPER_HPP

#include "Albany_FieldRemapper.hpp"

#include <vector>

namespace Albany {

/*
 * A linear remapper given by its weights: a sparse matrix whose rows are the target entries
 * and whose columns are entries of the source space. The weights usually come from
 * RemapBuilder (3 per row for triangles). The import inside the apply brings the source values
 * each rank needs from the other ranks.
 *
 * Row r has global id row_gids[r], and its entries are col_gids/vals[num_cols_per_row*r + c],
 * c = 0, ..., num_cols_per_row-1. The rows must be the owned entries of the target space, each
 * once, in any order. The columns are global ids of the source space, owned by any rank.
 */
class CrsFieldRemapper : public FieldRemapper
{
public:
  CrsFieldRemapper (const Teuchos::RCP<const Thyra_VectorSpace>& source_vs,
                    const Teuchos::RCP<const Thyra_VectorSpace>& target_vs,
                    const int num_cols_per_row,
                    const std::vector<long long>& row_gids,
                    const std::vector<long long>& col_gids,
                    const std::vector<double>& vals);

  Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const override { return m_source_vs; }
  Teuchos::RCP<const Thyra_VectorSpace> targetSpace () const override { return m_target_vs; }

  void remap (const Thyra_MultiVector& src, Thyra_MultiVector& dst) const override;

  Teuchos::RCP<const Thyra_LinearOp> linearOp () const override { return m_op; }

private:
  Teuchos::RCP<const Thyra_VectorSpace> m_source_vs;
  Teuchos::RCP<const Thyra_VectorSpace> m_target_vs;
  Teuchos::RCP<const Thyra_LinearOp>    m_op;
};

} // namespace Albany

#endif // ALBANY_CRS_FIELD_REMAPPER_HPP
