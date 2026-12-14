//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_CrsFieldRemapper.hpp"

#include "Albany_TpetraThyraUtils.hpp"

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_TestForException.hpp>

#include <stdexcept>

namespace Albany {

CrsFieldRemapper::
CrsFieldRemapper (const Teuchos::RCP<const Thyra_VectorSpace>& source_vs,
                  const Teuchos::RCP<const Thyra_VectorSpace>& target_vs,
                  const int nc,
                  const std::vector<long long>& row_gids,
                  const std::vector<long long>& col_gids,
                  const std::vector<double>& vals)
 : m_source_vs (source_vs)
 , m_target_vs (target_vs)
{
  TEUCHOS_TEST_FOR_EXCEPTION (source_vs.is_null() or target_vs.is_null(), std::invalid_argument,
      "Error! CrsFieldRemapper needs valid source and target spaces.\n");

  const auto row_map    = getTpetraMap(target_vs);
  const auto domain_map = getTpetraMap(source_vs);
  const std::size_t nrows = row_gids.size();

  // The rows must be the owned target entries, each once (checked on all ranks together)
  int ok = nc>0 and col_gids.size()==nc*nrows and vals.size()==nc*nrows and
           nrows==row_map->getLocalNumElements();
  if (ok) {
    std::vector<char> seen(nrows,0);
    for (const auto gid : row_gids) {
      const auto lid = row_map->getLocalElement(gid);
      if (lid==Teuchos::OrdinalTraits<Tpetra_LO>::invalid() or seen[lid]) {
        ok = 0;
        break;
      }
      seen[lid] = 1;
    }
  }
  int all_ok = 0;
  Teuchos::reduceAll(*row_map->getComm(),Teuchos::REDUCE_MIN,ok,Teuchos::outArg(all_ok));
  TEUCHOS_TEST_FOR_EXCEPTION (all_ok==0, std::invalid_argument,
      "Error! The rows of the CrsFieldRemapper weights are not the owned entries of the target space.\n");

  auto A = Teuchos::rcp(new Tpetra_CrsMatrix(row_map,nc));
  Teuchos::Array<Tpetra_GO> cols(nc);
  Teuchos::Array<ST> row_vals(nc);
  for (std::size_t r=0; r<nrows; ++r) {
    for (int c=0; c<nc; ++c) {
      cols[c] = col_gids[nc*r+c];
      row_vals[c] = vals[nc*r+c];
    }
    A->insertGlobalValues(row_gids[r],cols(),row_vals());
  }
  A->fillComplete(domain_map,row_map);

  m_op = createConstThyraLinearOp(A);
}

void CrsFieldRemapper::
remap (const Thyra_MultiVector& src, Thyra_MultiVector& dst) const
{
  m_op->apply(Thyra::NOTRANS,src,Teuchos::ptrFromRef(dst),1.0,0.0);
}

} // namespace Albany
