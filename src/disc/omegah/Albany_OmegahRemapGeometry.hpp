//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_OMEGAH_REMAP_GEOMETRY_HPP
#define ALBANY_OMEGAH_REMAP_GEOMETRY_HPP

#include "Albany_RemapBuilder.hpp"

namespace Omega_h {
class Mesh;
}

namespace Albany {

// The geometry of an Omega_h simplex mesh as the source of a remap (see RemapBuilder): the
// elements owned by this rank, so that each element is listed once over all ranks, and all the
// local vertices (owned or ghost), with their coordinates and global ids. The vertices of an
// owned element are always local.
remap::SimplexMeshGeometry omegahRemapSource (Omega_h::Mesh& mesh);

// The owned vertices of an Omega_h mesh as the query points of a remap, in the order of
// OmegahGhost::getOwnedEntityGids (the order of Albany's owned node space)
remap::QueryPoints omegahRemapTargets (Omega_h::Mesh& mesh);

} // namespace Albany

#endif // ALBANY_OMEGAH_REMAP_GEOMETRY_HPP
