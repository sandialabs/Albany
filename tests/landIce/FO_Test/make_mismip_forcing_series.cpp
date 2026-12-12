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
//
// Usage: make_mismip_forcing_series <mismip_2d.exo>

#include "Albany_ExodusNodalIO.hpp"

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
    std::vector<double> g(num_nodes);
    for (int64_t n=0; n<num_nodes; ++n) {
      g[n] = 0.15 + 0.05*std::sin(mesh.x[n]/37.0)*std::cos(mesh.y[n]/11.0);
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

    writeNodalTimeSeries("mismip_forcing_series.exo",2,mesh.node_ids,mesh.x,mesh.y,{},
                         {0.0, 0.4, 0.6, 0.9, 1.1}, {"smb"},
                         values({0.3, 0.3, 0.3, 0.3, 0.3}, {0.0, -1.0, 1.0, -1.0, 1.0}));

    writeNodalTimeSeries("mismip_forcing_periodic.exo",2,mesh.node_ids,mesh.x,mesh.y,{},
                         {18.25, 73.0}, {"forcing"},
                         values({0.3, 0.3}, {-1.0, 1.0}));

    writeNodalTimeSeries("mismip_forcing_clamp.exo",2,mesh.node_ids,mesh.x,mesh.y,{},
                         {-2.0, -1.0}, {"forcing"},
                         values({0.6, 0.6}, {2.0, 0.0}));
  } catch (const std::exception& e) {
    std::cerr << e.what();
    return 1;
  }

  std::cout << "Wrote mismip_forcing_series.exo, mismip_forcing_periodic.exo and mismip_forcing_clamp.exo\n";
  return 0;
}
