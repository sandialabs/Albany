//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_ExodusRemapGeometry.hpp"

#include "Albany_ExodusNodalIO.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Albany {

namespace {

// The block [begin, end) of a rank, when n items are split in contiguous blocks
std::pair<long long,long long> block (const long long n, const int rank, const int size)
{
  const long long q = n/size;
  const long long r = n%size;
  const long long begin = rank*q + std::min<long long>(rank,r);
  return {begin, begin + q + (rank<r ? 1 : 0)};
}

// Throw on all ranks if rank 0 failed (msg not empty on rank 0), with rank 0's message
void throwIfRootFailed (const std::string& msg, MPI_Comm comm)
{
  int rank = 0;
  MPI_Comm_rank(comm,&rank);
  int len = rank==0 ? static_cast<int>(msg.size()) : 0;
  MPI_Bcast(&len,1,MPI_INT,0,comm);
  if (len>0) {
    std::string m = rank==0 ? msg : std::string(len,' ');
    MPI_Bcast(&m[0],len,MPI_CHAR,0,comm);
    throw std::runtime_error(m);
  }
}

// Send each rank its part of data (on rank 0, the parts of all ranks one after the other,
// with counts[r] entries for rank r)
template<typename T>
std::vector<T> scatterParts (const std::vector<T>& data, const std::vector<int>& counts,
                             const int my_count, MPI_Datatype type, MPI_Comm comm)
{
  std::vector<int> displs(counts.size(),0);
  for (std::size_t r=1; r<counts.size(); ++r) {
    displs[r] = displs[r-1] + counts[r-1];
  }
  std::vector<T> mine(my_count);
  MPI_Scatterv(data.data(),counts.data(),displs.data(),type,mine.data(),my_count,type,0,comm);
  return mine;
}

} // anonymous namespace

remap::SimplexMeshGeometry exodusRemapSource (const std::string& file_name, MPI_Comm comm)
{
  int rank = 0, size = 1;
  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&size);

  // Rank 0 reads the file and splits the triangles in contiguous blocks. For each rank, in rank
  // order: its triangles (3 local vertex ids each) and the vertices they use (gid, x, y).
  std::vector<int>       num_elems(size,0), num_verts(size,0);
  std::vector<int>       all_elem_verts;
  std::vector<long long> all_vert_gids;
  std::vector<double>    all_coords;
  long long num_tris = 0;
  std::string err;
  if (rank==0) {
    try {
      const auto info = exodus::readNodalFileInfo(file_name,true);
      if (info.num_dim<2) {
        throw std::runtime_error("Error! The mesh of the Exodus file has " + std::to_string(info.num_dim) +
                                 " dimension(s): a mesh of triangles needs at least 2.\n"
                                 "  - file: " + file_name + "\n");
      }
      const auto tris = exodus::readTriangles(file_name);
      num_tris = tris.size()/3;

      std::vector<int> local(info.numNodes(),-1);
      std::vector<int64_t> used;
      for (int r=0; r<size; ++r) {
        const auto [begin,end] = block(num_tris,r,size);
        used.clear();
        for (long long ie=begin; ie<end; ++ie) {
          for (int v=0; v<3; ++v) {
            const auto n = tris[3*ie+v];
            if (local[n]<0) {
              local[n] = used.size();
              used.push_back(n);
            }
            all_elem_verts.push_back(local[n]);
          }
        }
        for (const auto n : used) {
          all_vert_gids.push_back(n);
          all_coords.push_back(info.x[n]);
          all_coords.push_back(info.y[n]);
          local[n] = -1;
        }
        num_elems[r] = end-begin;
        num_verts[r] = used.size();
      }
    } catch (const std::exception& e) {
      err = e.what();
      if (err.empty()) {
        err = "Error! Could not read the mesh of the Exodus file '" + file_name + "'.\n";
      }
    }
  }
  throwIfRootFailed(err,comm);
  MPI_Bcast(&num_tris,1,MPI_LONG_LONG,0,comm);

  // Each rank's counts, then its data
  std::vector<int> counts(2*size);
  for (int r=0; r<size; ++r) {
    counts[2*r]   = num_elems[r];
    counts[2*r+1] = num_verts[r];
  }
  int my_counts[2] = {0,0};
  MPI_Scatter(counts.data(),2,MPI_INT,my_counts,2,MPI_INT,0,comm);
  const int my_elems = my_counts[0];
  const int my_verts = my_counts[1];

  std::vector<int> elem_vert_counts(size), vert_counts(size), coord_counts(size);
  for (int r=0; r<size; ++r) {
    elem_vert_counts[r] = 3*num_elems[r];
    vert_counts[r]      = num_verts[r];
    coord_counts[r]     = 2*num_verts[r];
  }

  remap::SimplexMeshGeometry geom;
  geom.dim        = 2;
  geom.elem_verts = scatterParts(all_elem_verts,elem_vert_counts,3*my_elems,MPI_INT,comm);
  geom.vert_gids  = scatterParts(all_vert_gids,vert_counts,my_verts,MPI_LONG_LONG,comm);
  geom.coords     = scatterParts(all_coords,coord_counts,2*my_verts,MPI_DOUBLE,comm);

  const auto [begin,end] = block(num_tris,rank,size);
  for (long long ie=begin; ie<end; ++ie) {
    geom.elem_gids.push_back(ie);
  }
  return geom;
}

} // namespace Albany
