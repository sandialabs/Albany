//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_EXODUS_REMAP_GEOMETRY_HPP
#define ALBANY_EXODUS_REMAP_GEOMETRY_HPP

#include "Albany_RemapBuilder.hpp"

#include <mpi.h>

#include <string>

namespace Albany {

// The triangle mesh of an Exodus file as the source of a remap (see RemapBuilder), e.g. for a
// time series read with 'Source Mesh: File'. Collective.
//
// Rank 0 reads the coordinates (x and y: z, if any, is ignored) and the triangles of all the
// element blocks (see exodus::readTriangles), and sends each rank a contiguous block of the
// triangles, with the vertices they use. The global ids are positions in the file, 0-based:
// a vertex's gid is its node's position, an element's gid its position over all blocks.
//
// Throws on all ranks if the file can't be read, has fewer than 2 dimensions, or isn't made
// of triangles.
remap::SimplexMeshGeometry exodusRemapSource (const std::string& file_name, MPI_Comm comm);

} // namespace Albany

#endif // ALBANY_EXODUS_REMAP_GEOMETRY_HPP
