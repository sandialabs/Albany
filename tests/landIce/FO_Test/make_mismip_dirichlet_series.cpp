//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Writes the Dirichlet data read by input_mismip_transient_dirichlet_series.yaml: the x velocity
// (m/yr) prescribed on extruded_boundary_node_set_1, the ice divide, whose nodes have x <= 1.93 km.
// It is a time series on the nodes of the extruded MISMIP mesh, stored at t = 0, 0.4, 0.8 and 1.2.
//
// On the nodes with x <= 2 km, which include the whole node set, the values are 0, 4, 10 and 12,
// as the 'Time Dependent SDBC' of input_mismip_transient_dirichlet_timedep.yaml: the two tests
// must give the same response. On the other nodes, 10*(x-2) is added: these values are not used,
// unless the file's nodes are matched to the wrong mesh nodes.
//
// The extruded mesh (Method: STKExtruded, Columnwise Ordering: false) repeats the basal x and y on
// each layer, with the basal node ids shifted by the layer index times the largest basal id. Only
// x and y are written: the check of the file's nodes compares the coordinates both have.
//
// Usage: make_mismip_dirichlet_series <mismip_2d.exo> <number of layers>

#include "Albany_ExodusNodalIO.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main (int argc, char** argv)
{
  using namespace Albany::exodus;

  if (argc!=3) {
    std::cerr << "Usage: " << argv[0] << " <mismip_2d.exo> <number of layers>\n";
    return 1;
  }

  try {
    const auto basal = readNodalFileInfo(argv[1],true);
    const int num_layers = std::stoi(argv[2]);
    if (num_layers<1) {
      std::cerr << "Error! The number of layers must be positive.\n";
      return 1;
    }

    const auto shift = *std::max_element(basal.node_ids.begin(),basal.node_ids.end());
    std::vector<int64_t> ids;
    std::vector<double> x, y;
    for (int il=0; il<=num_layers; ++il) {
      for (int64_t n=0; n<basal.numNodes(); ++n) {
        ids.push_back(basal.node_ids[n] + il*shift);
        x.push_back(basal.x[n]);
        y.push_back(basal.y[n]);
      }
    }

    const std::vector<double> times  = {0.0, 0.4, 0.8, 1.2};
    const std::vector<double> values = {0.0, 4.0, 10.0, 12.0};
    std::vector<std::vector<std::vector<double>>> snapshots;
    for (const double v : values) {
      std::vector<double> u(x.size());
      for (std::size_t i=0; i<x.size(); ++i) {
        u[i] = v + 10.0*std::max(0.0,x[i]-2.0);
      }
      snapshots.push_back({u});
    }

    writeNodalTimeSeries("mismip_dirichlet_velocity_series.exo",2,ids,x,y,{},
                         times,{"dirichlet_velocity_x"},snapshots);
  } catch (const std::exception& e) {
    std::cerr << e.what();
    return 1;
  }

  std::cout << "Wrote mismip_dirichlet_velocity_series.exo\n";
  return 0;
}
