//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_TIME_SERIES_READER_HPP
#define ALBANY_TIME_SERIES_READER_HPP

#include "Albany_ThyraTypes.hpp"

#include <Teuchos_RCP.hpp>

#include <vector>

namespace Albany {

/*
 * Reads the snapshots of one field stored at several times (e.g., in a file).
 *
 * The snapshots are laid out on the reader's source space (e.g., the nodes of the
 * mesh in the file), with one column per component (1 for scalars, the vector
 * dimension for vectors, num layers * num components for layered fields).
 *
 * Implementations know the file format (and possibly the mesh), but nothing about
 * how the snapshots are interpolated in time or mapped on the simulation mesh.
 */
class TimeSeriesReader
{
public:
  virtual ~TimeSeriesReader () = default;

  // The stored times, as they appear in the file
  virtual std::vector<double> fileTimes () const = 0;

  // Number of columns of each snapshot
  virtual int numComponents () const = 0;

  // The layout of the snapshots
  virtual Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const = 0;

  // Read the snapshot at the given stored time index. values must live on sourceSpace(),
  // with numComponents() columns. Collective on the comm of the source space.
  virtual void read (const int step, Thyra_MultiVector& values) const = 0;
};

} // namespace Albany

#endif // ALBANY_TIME_SERIES_READER_HPP
