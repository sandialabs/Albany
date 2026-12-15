//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Writes the thickness forcing read by input_fo_box_transient_omegah_forcing_series.yaml: a time
// series on the vertices of the Omega_h basal box mesh, with snapshots at t = 0, 0.25 and 0.5 of
// the forcing (m/yr) of input_fo_box_transient_omegah_forcing_expr.yaml:
//   f(x,y,t) = a(x,y) + b(x,y)*t,  a = 10 + 5*sin(x/7)*cos(y/5),  b = 20*x/40
// f is linear in t, so linear interpolation between the snapshots gives f at any time in
// [0, 0.5], and the two tests must give the same response.
//
// With 'linear', it writes the forcing of the refinement tests instead
// (input_fo_box_transient_omegah_refine_forcing_{expr,series}.yaml), linear in x and y too:
//   a = 10 + 0.25*x + 0.1*y
// so that interpolating the snapshots on the refined meshes gives f exactly as well.
//
// The mesh is built as Albany builds an Omega_h 'Box2D' mesh (Omega_h::build_box, simplices).
// build_box builds the mesh on one rank and numbers its vertices there, before distributing
// it, so the vertex globals and coordinates don't depend on the number of ranks of the run.
// The file's node ids are the vertex globals plus 1.
//
// Usage: make_box_forcing_series <nx> <ny> <Lx> <Ly> [linear]
//   (the 'Number of Elements' and 'Box Scaling' of the basal mesh). Writes box_forcing_series.exo,
//   or box_forcing_series_linear.exo with 'linear'.

#include "Albany_ExodusNodalIO.hpp"

#include <Omega_h_array.hpp>
#include <Omega_h_build.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>

#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main (int argc, char** argv)
{
  const bool linear = argc==6 and std::string(argv[5])=="linear";
  if (argc!=5 and not linear) {
    std::cerr << "Usage: " << argv[0] << " <nx> <ny> <Lx> <Ly> [linear]\n";
    return 1;
  }
  const std::string file = linear ? "box_forcing_series_linear.exo" : "box_forcing_series.exo";
  const int nx = std::stoi(argv[1]);
  const int ny = std::stoi(argv[2]);
  const double Lx = std::stod(argv[3]);
  const double Ly = std::stod(argv[4]);

  Omega_h::Library lib(&argc,&argv);

  try {
    // As OmegahGenericMesh::buildBox (the z scaling is not used in 2d)
    auto mesh = Omega_h::build_box(lib.self(),OMEGA_H_SIMPLEX,Lx,Ly,1.0,nx,ny,0);
    const int dim = mesh.dim();
    const int nverts = mesh.nverts();
    Omega_h::HostRead<Omega_h::Real> coords(mesh.coords());
    Omega_h::HostRead<Omega_h::GO> globals(mesh.globals(Omega_h::VERT));

    std::vector<int64_t> ids(nverts);
    std::vector<double> x(nverts), y(nverts);
    for (int i=0; i<nverts; ++i) {
      ids[i] = globals[i] + 1;
      x[i] = coords[dim*i];
      y[i] = coords[dim*i+1];
    }

    const std::vector<double> times = {0.0, 0.25, 0.5};
    std::vector<std::vector<std::vector<double>>> snapshots;
    for (const double t : times) {
      std::vector<double> f(nverts);
      for (int i=0; i<nverts; ++i) {
        const double a = linear ? 10.0 + 0.25*x[i] + 0.1*y[i]
                                : 10.0 + 5.0*std::sin(x[i]/7)*std::cos(y[i]/5);
        const double b = 20.0*x[i]/40;
        f[i] = a + b*t;
      }
      snapshots.push_back({f});
    }

    Albany::exodus::writeNodalTimeSeries(file,2,ids,x,y,{},
                                         times,{"thickness_forcing"},snapshots);
  } catch (const std::exception& e) {
    std::cerr << e.what();
    return 1;
  }

  std::cout << "Wrote " << file << "\n";
  return 0;
}
