//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_REMAP_BUILDER_HPP
#define ALBANY_REMAP_BUILDER_HPP

#include <mpi.h>

#include <vector>

namespace Albany {
namespace remap {

/*
 * Interpolation weights between two distributed simplex meshes (segments in 1d, triangles in
 * 2d), e.g., from a reference mesh to an adapted one, or from the mesh of a file to the
 * simulation mesh.
 *
 * Nothing here knows the mesh libraries: the meshes are given as plain arrays (see the Omega_h
 * adapter in src/disc/omegah). The candidate elements of each point are found with
 * stk::search::coarse_search, on bounding boxes and points only.
 */

// Global ids (64 bit, as Albany's GO)
using gid_type = long long;

// Host-side, read-only geometry of a distributed simplex mesh. Each rank lists the elements it
// owns, so that each element is listed once over all ranks, and the vertices of those
// elements, owned or not, with their coordinates. A vertex shared by several ranks must have
// the same coordinates on all of them.
struct SimplexMeshGeometry {
  int dim = 2;                       // 1 (segments) or 2 (triangles)
  std::vector<double>   coords;      // dim values per local vertex
  std::vector<int>      elem_verts;  // dim+1 local vertex ids per listed element
  std::vector<gid_type> vert_gids;   // global id of each local vertex
  std::vector<gid_type> elem_gids;   // global id of each listed element
};

// The points where the weights are needed, e.g., the owned vertices of an adapted mesh
struct QueryPoints {
  int dim = 2;
  std::vector<double>   coords;      // dim values per point
  std::vector<gid_type> gids;        // the row ids of the remap
};

enum class PointStatus : int {
  Inside  = 0,  // in a source element (within the search tolerance)
  Near    = 1,  // outside the source mesh by at most the near tolerance (e.g., roundoff)
  Outside = 2   // farther: weights of the closest source element ('Nearest' policy)
};

enum class OutsidePolicy { Nearest, Error };

struct RemapOptions {
  // A point within search_tolerance*h of an element (h: the element's diameter) is in it
  double search_tolerance = 1.0e-8;
  // A point in no element, but within near_tolerance*h of one, is near it
  double near_tolerance = 1.0e-4;
  // What to do with points farther from the source mesh
  OutsidePolicy outside_policy = OutsidePolicy::Nearest;
};

// One row per query point, in the order of the query points. The rows, columns and values
// are the entries of a CrsFieldRemapper.
struct RemapWeights {
  int num_cols_per_row = 0;            // dim+1
  std::vector<gid_type>    row_gids;
  std::vector<gid_type>    col_gids;   // num_cols_per_row per row: the chosen element's vertices
  std::vector<double>      vals;       // num_cols_per_row per row: weights in [0,1], sum 1
  std::vector<PointStatus> status;
  std::vector<gid_type>    source_elem;// global id of the chosen element
  std::vector<double>      h_source;   // its diameter (for resolution checks)
  std::vector<double>      distance;   // distance from the point to it (0 if inside)
};

// Number of points with each status, over all ranks (collective)
struct StatusCounts {
  long long inside = 0;
  long long near = 0;
  long long outside = 0;
};
StatusCounts countStatus (const RemapWeights& w, MPI_Comm comm);

/*
 * P1 interpolation weights of the query points in the source mesh. Collective on comm.
 *
 * For each point, the candidate elements (those whose bounding box, padded, contains it) are
 * found with stk::search::coarse_search, and shipped to the rank of the point, which picks:
 *  - among the elements containing the point, the one with the smallest global id (so that
 *    points on shared edges and vertices get the same element, whatever the partition);
 *  - otherwise, the closest element (ties broken by the smallest global id). Points farther
 *    than the near tolerance are Outside: with OutsidePolicy::Error that's an error, on all
 *    ranks; with OutsidePolicy::Nearest the search is repeated with larger boxes until the
 *    closest element of the whole mesh is found.
 * The weights are the barycentric coordinates of the closest point of the chosen element to
 * the query point (the point itself, if inside). Linear fields are reproduced exactly (up to
 * roundoff) at points inside the source mesh.
 *
 * The weights depend on the coordinates and global ids only, not on the number of ranks or the
 * partition of either mesh.
 */
RemapWeights buildP1Weights (const SimplexMeshGeometry& source,
                             const QueryPoints& targets,
                             const RemapOptions& opts,
                             MPI_Comm comm);

} // namespace remap
} // namespace Albany

#endif // ALBANY_REMAP_BUILDER_HPP
