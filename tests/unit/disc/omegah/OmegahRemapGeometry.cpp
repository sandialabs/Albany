//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Unit tests of the Omega_h geometry for RemapBuilder (omegahRemapSource, omegahRemapTargets),
// on box meshes of the unit square distributed over the ranks:
//  - the source lists each element once over all ranks, its vertices are local, and copies of
//    a vertex on different ranks have the same coordinates
//  - the targets are the owned vertices, in the order of Albany's owned node space
//  - the weights don't depend on the ghost layer of the source mesh
//  - remapping a linear field from a coarse mesh to a finer one, through CrsFieldRemapper,
//    is exact, and remapping a mesh onto itself is the identity

#include "Albany_CommUtils.hpp"
#include "Albany_CrsFieldRemapper.hpp"
#include "Albany_Omegah.hpp"
#include "Albany_OmegahRemapGeometry.hpp"
#include "Albany_ThyraUtils.hpp"
#include "OmegahGhost.hpp"

#include <Teuchos_LocalTestingHelpers.hpp>
#include <Teuchos_UnitTestHelpers.hpp>

#include <Omega_h_build.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace {

Omega_h::Mesh buildBox (const int n, const bool ghosted)
{
  auto& lib = Albany::get_omegah_lib();
  auto mesh = Omega_h::build_box(lib.world(),OMEGA_H_SIMPLEX,1.0,1.0,0.0,n,n,0);
  if (ghosted) {
    mesh.set_parting(OMEGA_H_GHOSTED,1,false);
  }
  return mesh;
}

// All the entries of all ranks
template<typename T>
std::vector<T> allGather (const std::vector<T>& local, const MPI_Datatype type, const MPI_Comm comm)
{
  int size;
  MPI_Comm_size(comm,&size);
  int n = local.size();
  std::vector<int> counts(size), offsets(size+1,0);
  MPI_Allgather(&n,1,MPI_INT,counts.data(),1,MPI_INT,comm);
  for (int p=0; p<size; ++p) {
    offsets[p+1] = offsets[p] + counts[p];
  }
  std::vector<T> all(offsets[size]);
  MPI_Allgatherv(local.data(),n,type,all.data(),counts.data(),offsets.data(),type,comm);
  return all;
}

double f (const double x, const double y) { return 1 + 2*x - 3*y; }

} // anonymous namespace

TEUCHOS_UNIT_TEST (OmegahRemapGeometry, SourceAndTargets)
{
  const MPI_Comm comm = Albany::getMpiCommFromTeuchosComm(Albany::getDefaultComm());
  const int n = 6;

  for (const bool ghosted : {false,true}) {
    out << " -> ghosted: " << (ghosted ? "yes" : "no") << "\n";
    auto mesh = buildBox(n,ghosted);
    const auto g = Albany::omegahRemapSource(mesh);

    TEST_EQUALITY (g.dim,2);
    TEST_EQUALITY (g.elem_verts.size(),3*g.elem_gids.size());
    TEST_EQUALITY (g.coords.size(),2*g.vert_gids.size());
    const int nv = g.vert_gids.size();
    for (const int v : g.elem_verts) {
      TEST_ASSERT (v>=0 and v<nv);
    }
    for (const double c : g.coords) {
      TEST_ASSERT (std::isfinite(c));
    }

    // Each element once over all ranks
    auto elems = allGather(g.elem_gids,MPI_LONG_LONG,comm);
    std::sort(elems.begin(),elems.end());
    TEST_EQUALITY (elems.size(),static_cast<std::size_t>(2*n*n));
    TEST_ASSERT (std::adjacent_find(elems.begin(),elems.end())==elems.end());

    // Copies of a vertex have the same coordinates
    const auto vgids = allGather(g.vert_gids,MPI_LONG_LONG,comm);
    const auto vxy = allGather(g.coords,MPI_DOUBLE,comm);
    std::map<long long,std::pair<double,double>> verts;
    for (std::size_t i=0; i<vgids.size(); ++i) {
      const auto xy = std::make_pair(vxy[2*i],vxy[2*i+1]);
      const auto it = verts.emplace(vgids[i],xy).first;
      TEST_ASSERT (it->second==xy);
    }
    TEST_EQUALITY (verts.size(),static_cast<std::size_t>((n+1)*(n+1)));

    // The targets are the owned vertices, in the order of the owned node space
    const auto q = Albany::omegahRemapTargets(mesh);
    const auto owned = OmegahGhost::getOwnedEntityGids(mesh,0);
    TEST_EQUALITY (q.dim,2);
    TEST_EQUALITY (static_cast<int>(q.gids.size()),owned.size());
    TEST_EQUALITY (q.coords.size(),2*q.gids.size());
    for (std::size_t i=0; i<q.gids.size(); ++i) {
      TEST_EQUALITY (q.gids[i],static_cast<long long>(owned[i]));
      TEST_ASSERT (verts.at(q.gids[i])==std::make_pair(q.coords[2*i],q.coords[2*i+1]));
    }
    auto all_targets = allGather(q.gids,MPI_LONG_LONG,comm);
    std::sort(all_targets.begin(),all_targets.end());
    TEST_EQUALITY (all_targets.size(),verts.size());
    TEST_ASSERT (std::adjacent_find(all_targets.begin(),all_targets.end())==all_targets.end());
  }
}

TEUCHOS_UNIT_TEST (OmegahRemapGeometry, Remap)
{
  using namespace Albany;

  auto tcomm = getDefaultComm();
  const MPI_Comm comm = getMpiCommFromTeuchosComm(tcomm);

  auto coarse = buildBox(4,false);
  auto coarse_ghosted = buildBox(4,true);
  auto fine = buildBox(7,true);

  // Coarse to fine, with and without the ghost layer: same weights, all points inside
  const auto targets = omegahRemapTargets(fine);
  const remap::RemapOptions opts;
  const auto w = remap::buildP1Weights(omegahRemapSource(coarse),targets,opts,comm);
  const auto wg = remap::buildP1Weights(omegahRemapSource(coarse_ghosted),targets,opts,comm);
  const auto counts = remap::countStatus(w,comm);
  TEST_EQUALITY (counts.inside,8*8);
  TEST_EQUALITY (counts.near+counts.outside,0);
  TEST_ASSERT (w.row_gids==wg.row_gids);
  TEST_ASSERT (w.col_gids==wg.col_gids);
  TEST_ASSERT (w.source_elem==wg.source_elem);
  TEST_EQUALITY (w.vals.size(),wg.vals.size());
  for (std::size_t i=0; i<std::min(w.vals.size(),wg.vals.size()); ++i) {
    TEST_ASSERT (std::fabs(w.vals[i]-wg.vals[i])<1e-14);
  }

  // The node spaces, and a linear field on the coarse mesh
  auto nodeSpace = [&](Omega_h::Mesh& m) {
    const auto gids = OmegahGhost::getOwnedEntityGids(m,0);
    Teuchos::Array<GO> a(gids.size());
    for (int i=0; i<gids.size(); ++i) {
      a[i] = gids[i];
    }
    return Teuchos::RCP<const Thyra_VectorSpace>(createVectorSpace(tcomm,a()));
  };
  auto linearField = [&](Omega_h::Mesh& m, const Teuchos::RCP<const Thyra_VectorSpace>& vs) {
    auto v = Thyra::createMember(vs);
    auto data = getNonconstLocalData(*v);
    Omega_h::HostRead<Omega_h::Real> xy (OmegahGhost::getOwnedVtxCoords(m));
    for (int i=0; i<data.size(); ++i) {
      data[i] = f(xy[2*i],xy[2*i+1]);
    }
    return v;
  };
  const auto coarse_vs = nodeSpace(coarse);
  const auto fine_vs = nodeSpace(fine);
  const auto src = linearField(coarse,coarse_vs);

  CrsFieldRemapper to_fine(coarse_vs,fine_vs,w.num_cols_per_row,w.row_gids,w.col_gids,w.vals);
  auto dst = Thyra::createMember(fine_vs);
  to_fine.remap(*src,*dst);
  const auto expected = linearField(fine,fine_vs);
  const auto d = getLocalData(*dst);
  const auto e = getLocalData(*expected);
  for (int i=0; i<d.size(); ++i) {
    TEST_ASSERT (std::fabs(d[i]-e[i])<1e-12);
  }

  // A mesh onto itself (from the ghosted copy of the same mesh): the identity
  const auto wself = remap::buildP1Weights(omegahRemapSource(coarse_ghosted),
                                           omegahRemapTargets(coarse),opts,comm);
  for (std::size_t r=0; r<wself.row_gids.size(); ++r) {
    for (int c=0; c<3; ++c) {
      const bool diag = wself.col_gids[3*r+c]==wself.row_gids[r];
      TEST_ASSERT (std::fabs(wself.vals[3*r+c]-(diag ? 1.0 : 0.0))<1e-14);
    }
  }
  CrsFieldRemapper self(coarse_vs,coarse_vs,wself.num_cols_per_row,wself.row_gids,
                        wself.col_gids,wself.vals);
  auto copy = Thyra::createMember(coarse_vs);
  self.remap(*src,*copy);
  const auto c = getLocalData(*copy);
  const auto s = getLocalData(*src);
  for (int i=0; i<c.size(); ++i) {
    TEST_ASSERT (std::fabs(c[i]-s[i])<1e-14);
  }
}
