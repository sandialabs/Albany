//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Writes the observed thickness read by input_mismip_transient_opt_mu_tempus_sum_over_times_series.yaml:
// a time series on the upper surface of the extruded coarse MISMIP mesh, stored at t = 0.5, 0.75
// and 1. At t = 0.5 and 1 (the response times) it is the initial thickness, as the static
// observations of input_mismip_transient_opt_mu_tempus_sum_over_times.yaml. At t = 0.75, which is
// not a response time, it is 1.5 times that: no evaluation should use it, and reading it by mistake
// (the wrong snapshot) would change the result. With 'Interpolation: Exact', the test must reproduce
// the optimized parameter of the static test.
//
// The test does not check the interpolation mode: with a fixed step of 0.5, the solver evaluates
// only at stored times (and possibly at t = 0, before the record, which is clamped), where linear
// interpolation also gives the stored snapshots.
//
// The upper surface mesh (SideSetSTK of the extruded mesh, with 1 layer and layer-wise ordering)
// has the basal x and y, and the basal node ids shifted by the largest basal id. The thickness
// file (Albany's ASCII format) lists the values by increasing node id.
//
// Usage: make_mismip_observation_series <mismip_2d.exo> <thickness.ascii>

#include "Albany_ExodusNodalIO.hpp"

#include <algorithm>
#include <exception>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

int main (int argc, char** argv)
{
  using namespace Albany::exodus;

  if (argc!=3) {
    std::cerr << "Usage: " << argv[0] << " <mismip_2d.exo> <thickness.ascii>\n";
    return 1;
  }

  try {
    const auto mesh = readNodalFileInfo(argv[1],true);
    const auto num_nodes = mesh.numNodes();

    std::ifstream ascii(argv[2]);
    int64_t num_values = 0;
    ascii >> num_values;
    std::vector<double> sorted_values(num_values);
    for (auto& v : sorted_values) {
      ascii >> v;
    }
    if (not ascii or num_values!=num_nodes) {
      std::cerr << "Error! Could not read " << num_nodes << " values from '" << argv[2] << "'.\n";
      return 1;
    }

    // Values by increasing id, to file order
    std::vector<int64_t> order(num_nodes);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int64_t a, int64_t b) { return mesh.node_ids[a]<mesh.node_ids[b]; });
    std::vector<double> thickness(num_nodes);
    for (int64_t j=0; j<num_nodes; ++j) {
      thickness[order[j]] = sorted_values[j];
    }

    // Upper surface ids
    const auto shift = *std::max_element(mesh.node_ids.begin(),mesh.node_ids.end());
    std::vector<int64_t> ids(mesh.node_ids);
    for (auto& id : ids) {
      id += shift;
    }

    std::vector<double> distractor(thickness);
    for (auto& v : distractor) {
      v *= 1.5;
    }
    writeNodalTimeSeries("mismip_coarse_observed_thickness.exo",2,ids,mesh.x,mesh.y,{},
                         {0.5, 0.75, 1.0}, {"observed_ice_thickness"},
                         {{thickness}, {distractor}, {thickness}});
  } catch (const std::exception& e) {
    std::cerr << e.what();
    return 1;
  }

  std::cout << "Wrote mismip_coarse_observed_thickness.exo\n";
  return 0;
}
