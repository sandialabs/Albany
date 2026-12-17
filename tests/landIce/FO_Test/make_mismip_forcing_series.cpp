//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Writes the time series of the forcing read by the input_mismip_transient_2d_series*.yaml tests,
// on the nodes of the 2d MISMIP mesh. Each series gives the forcing 0.3 everywhere at the times
// the tests evaluate the model (t = 0, 0.5, 1), as the constant forcing of
// input_mismip_transient_2d.yaml, so the tests must reproduce its response. Away from those
// times the forcing varies in space and time, so a wrong time or a wrong blend changes the result.
//
//  - mismip_forcing_series.exo: variable 'smb' at times {0, 0.4, 0.6, 0.9, 1.1}, equal to
//    0.3 + h_k*g(x,y) with h = {0, -1, 1, -1, 1}: linear interpolation gives 0.3 at t = 0.5 and 1.
//  - mismip_forcing_periodic.exo: variable 'forcing' at file times {18.25, 73} (days, that is
//    0.05 and 0.2 years), equal to 0.3 - g and 0.3 + g: with a period of 0.25 years, t = 0, 0.5
//    and 1 fall midway between the two, across the period boundary.
//  - mismip_forcing_clamp.exo: variable 'forcing' at times {-2, -1}, equal to 0.6 + 2g and 0.6,
//    read with 'Scale Factor: 0.5': past the end of the record, clamping gives 0.3.
//  - mismip_forcing_file_mesh.exo: the series of mismip_forcing_series.exo on a mesh of its own,
//    a 40x5 grid of triangles over the bounding box of the mesh (coarser than the mesh), read
//    with 'Source Mesh: File'. The remap from the grid keeps constants, so the forcing is still
//    0.3 at t = 0, 0.5 and 1.
//  - mismip_forcing_renumbered.exo: the same series on a renumbered copy of the mesh (its nodes
//    in reverse order, with other ids, and its triangles), read with 'Source Mesh: File'.
//
// Usage: make_mismip_forcing_series <mismip_2d.exo>

#include "Albany_ExodusNodalIO.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main (int argc, char** argv)
{
  using namespace Albany::exodus;

  if (argc!=2) {
    std::cerr << "Usage: " << argv[0] << " <mismip_2d.exo>\n";
    return 1;
  }

  try {
    const auto mesh = readNodalFileInfo(argv[1],true);
    if (mesh.num_dim!=2) {
      std::cerr << "Error! Expected a 2d mesh in '" << argv[1] << "'.\n";
      return 1;
    }
    const auto num_nodes = mesh.numNodes();

    // A spatial perturbation with a nonzero mean
    auto perturbation = [](const double x, const double y) {
      return 0.15 + 0.05*std::sin(x/37.0)*std::cos(y/11.0);
    };
    std::vector<double> g(num_nodes);
    for (int64_t n=0; n<num_nodes; ++n) {
      g[n] = perturbation(mesh.x[n],mesh.y[n]);
    }

    // Values at each time: a + b*g
    auto values = [&](const std::vector<double>& a, const std::vector<double>& b) {
      std::vector<std::vector<std::vector<double>>> v(a.size(),std::vector<std::vector<double>>(1));
      for (std::size_t k=0; k<a.size(); ++k) {
        for (int64_t n=0; n<num_nodes; ++n) {
          v[k][0].push_back(a[k] + b[k]*g[n]);
        }
      }
      return v;
    };

    const std::vector<double> series_times = {0.0, 0.4, 0.6, 0.9, 1.1};
    const std::vector<double> series_a = {0.3, 0.3, 0.3, 0.3, 0.3};
    const std::vector<double> series_b = {0.0, -1.0, 1.0, -1.0, 1.0};
    writeNodalTimeSeries("mismip_forcing_series.exo",2,mesh.node_ids,mesh.x,mesh.y,{},
                         series_times, {"smb"}, values(series_a,series_b));

    writeNodalTimeSeries("mismip_forcing_periodic.exo",2,mesh.node_ids,mesh.x,mesh.y,{},
                         {18.25, 73.0}, {"forcing"},
                         values({0.3, 0.3}, {-1.0, 1.0}));

    writeNodalTimeSeries("mismip_forcing_clamp.exo",2,mesh.node_ids,mesh.x,mesh.y,{},
                         {-2.0, -1.0}, {"forcing"},
                         values({0.6, 0.6}, {2.0, 0.0}));

    // The same series on a grid over the mesh's bounding box, and on a renumbered copy of the mesh
    {
      const int nx = 40, ny = 5;
      const double x0 = *std::min_element(mesh.x.begin(),mesh.x.end());
      const double x1 = *std::max_element(mesh.x.begin(),mesh.x.end());
      const double y0 = *std::min_element(mesh.y.begin(),mesh.y.end());
      const double y1 = *std::max_element(mesh.y.begin(),mesh.y.end());
      std::vector<int64_t> ids, triangles;
      std::vector<double> x, y;
      for (int j=0; j<=ny; ++j) {
        for (int i=0; i<=nx; ++i) {
          ids.push_back(1 + j*(nx+1) + i);
          x.push_back(x0 + (x1-x0)*i/nx);
          y.push_back(y0 + (y1-y0)*j/ny);
        }
      }
      for (int j=0; j<ny; ++j) {
        for (int i=0; i<nx; ++i) {
          const int64_t a = j*(nx+1)+i, b = a+1, c = a+nx+2, d = a+nx+1;
          triangles.insert(triangles.end(),{a,b,c, a,c,d});
        }
      }
      std::vector<std::vector<std::vector<double>>> v(series_times.size(),std::vector<std::vector<double>>(1));
      for (std::size_t k=0; k<series_times.size(); ++k) {
        for (std::size_t n=0; n<ids.size(); ++n) {
          v[k][0].push_back(series_a[k] + series_b[k]*perturbation(x[n],y[n]));
        }
      }
      writeNodalTimeSeries("mismip_forcing_file_mesh.exo",2,ids,x,y,{},series_times,{"smb"},v,triangles);
    }
    {
      const auto mesh_triangles = readTriangles(argv[1]);
      std::vector<int64_t> ids, triangles;
      std::vector<double> x, y;
      for (int64_t p=0; p<num_nodes; ++p) {
        ids.push_back(1 + 2*p);
        x.push_back(mesh.x[num_nodes-1-p]);
        y.push_back(mesh.y[num_nodes-1-p]);
      }
      for (const auto n : mesh_triangles) {
        triangles.push_back(num_nodes-1-n);
      }
      std::vector<std::vector<std::vector<double>>> v(series_times.size(),std::vector<std::vector<double>>(1));
      for (std::size_t k=0; k<series_times.size(); ++k) {
        for (int64_t n=0; n<num_nodes; ++n) {
          v[k][0].push_back(series_a[k] + series_b[k]*perturbation(x[n],y[n]));
        }
      }
      writeNodalTimeSeries("mismip_forcing_renumbered.exo",2,ids,x,y,{},series_times,{"smb"},v,triangles);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what();
    return 1;
  }

  std::cout << "Wrote mismip_forcing_series.exo, mismip_forcing_periodic.exo, mismip_forcing_clamp.exo,\n"
            << "  mismip_forcing_file_mesh.exo and mismip_forcing_renumbered.exo\n";
  return 0;
}
