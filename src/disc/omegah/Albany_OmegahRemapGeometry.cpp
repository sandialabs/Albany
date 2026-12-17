//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_OmegahRemapGeometry.hpp"
#include "OmegahGhost.hpp"

#include <Omega_h_array.hpp>
#include <Omega_h_mesh.hpp>

namespace Albany {

remap::SimplexMeshGeometry omegahRemapSource (Omega_h::Mesh& mesh)
{
  const int dim = mesh.dim();
  const int nverts = mesh.nverts();
  const int nelems = mesh.nelems();

  remap::SimplexMeshGeometry g;
  g.dim = dim;

  Omega_h::HostRead<Omega_h::Real> coords (mesh.coords());
  Omega_h::HostRead<Omega_h::GO>   vert_gids (mesh.globals(Omega_h::VERT));
  g.coords.resize(dim*nverts);
  g.vert_gids.resize(nverts);
  for (int v=0; v<nverts; ++v) {
    g.vert_gids[v] = vert_gids[v];
    for (int k=0; k<dim; ++k) {
      g.coords[dim*v+k] = coords[dim*v+k];
    }
  }

  Omega_h::HostRead<Omega_h::LO> elem_verts (mesh.ask_elem_verts());
  Omega_h::HostRead<Omega_h::GO> elem_gids (mesh.globals(dim));
  Omega_h::HostRead<Omega_h::I8> owned (mesh.owned(dim));
  const int nv = dim+1;
  for (int e=0; e<nelems; ++e) {
    if (owned[e]) {
      g.elem_gids.push_back(elem_gids[e]);
      for (int v=0; v<nv; ++v) {
        g.elem_verts.push_back(elem_verts[nv*e+v]);
      }
    }
  }
  return g;
}

remap::QueryPoints omegahRemapTargets (Omega_h::Mesh& mesh)
{
  const int dim = mesh.dim();

  remap::QueryPoints q;
  q.dim = dim;

  const auto gids = OmegahGhost::getOwnedEntityGids(mesh,0);
  Omega_h::HostRead<Omega_h::Real> coords (OmegahGhost::getOwnedVtxCoords(mesh));
  const int n = gids.size();
  q.gids.resize(n);
  q.coords.resize(dim*n);
  for (int i=0; i<n; ++i) {
    q.gids[i] = gids[i];
    for (int k=0; k<dim; ++k) {
      q.coords[dim*i+k] = coords[dim*i+k];
    }
  }
  return q;
}

} // namespace Albany
