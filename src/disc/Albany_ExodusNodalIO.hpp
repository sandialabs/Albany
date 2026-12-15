//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_EXODUS_NODAL_IO_HPP
#define ALBANY_EXODUS_NODAL_IO_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace Albany {
namespace exodus {

/*
 * Serial reading and writing of nodal data in Exodus files, with the Exodus C API.
 *
 * Mostly nodes matter here: the only elements read or written are triangles (the mesh of a
 * file read with 'Source Mesh: File'), and node/side sets are ignored. Nothing here is
 * parallel: callers read on one rank and distribute the data themselves. All functions throw
 * std::runtime_error on failure, with the file name in the message.
 */

struct NodalFileInfo {
  int                      num_dim = 0;
  std::vector<int64_t>     node_ids;    // node id map (1-based ids); 1..N if the file has none
  std::vector<double>      x, y, z;     // node coordinates, in file order (empty beyond num_dim,
                                        // or if they were not requested)
  std::vector<double>      times;       // the stored times, in file order
  std::vector<std::string> nodal_vars;  // the names of the nodal variables

  int64_t numNodes () const { return static_cast<int64_t>(node_ids.size()); }
};

// Read the node ids, times and nodal variable names of a file, and the coordinates if requested
NodalFileInfo readNodalFileInfo (const std::string& file_name, const bool read_coords);

// The names, among file_vars, of the components of the nodal field with the given base name.
// A scalar field (num_components=1) is the variable named base. A vector field uses the first
// naming convention for which all its component names exist: base_x/_y/_z (at most 3 components),
// base_1, base_2, ..., or zero-padded base_01, base_02, ... Names are compared ignoring case;
// the names returned are spelled as in the file. Throws if no convention matches.
std::vector<std::string>
nodalComponentNames (const std::vector<std::string>& file_vars,
                     const std::string& base,
                     const int num_components);

// Read nodal variables at a stored step (0-based): values[i][n] is variable var_names[i]
// at node n, in file order
std::vector<std::vector<double>>
readNodalVariables (const std::string& file_name,
                    const int step,
                    const std::vector<std::string>& var_names);

// The triangles of a file: the connectivity of all its element blocks, in block order, as
// 0-based positions of the nodes in the file (3 per triangle). Throws if the file has no
// elements, or a block of elements that are not triangles (e.g., quadrilaterals, or a
// volume mesh).
std::vector<int64_t> readTriangles (const std::string& file_name);

// Create a file with nodes, optionally triangles, and the names of its nodal variables, but
// no time steps yet (see writeNodalTimeStep). y and z may be empty for num_dim<2 and
// num_dim<3. triangles: 0-based node positions, 3 per triangle, written as one element
// block of TRI3 elements (none if empty). An existing file is overwritten.
void createNodalTimeSeries (const std::string& file_name,
                            const int num_dim,
                            const std::vector<int64_t>& node_ids,
                            const std::vector<double>& x,
                            const std::vector<double>& y,
                            const std::vector<double>& z,
                            const std::vector<std::string>& var_names,
                            const std::vector<int64_t>& triangles = {});

// Write the time step step (0-based) of a file made by createNodalTimeSeries: its time, and
// values[i][n], variable i at node n. step can be a step already written (it is replaced),
// or the number of steps in the file (it is appended).
void writeNodalTimeStep (const std::string& file_name,
                         const int step,
                         const double time,
                         const std::vector<std::vector<double>>& values);

// Write a file with nodes and nodal variables (e.g., to make test data), and optionally
// triangles: createNodalTimeSeries, then writeNodalTimeStep for each time.
// values[k][i][n] is variable var_names[i] at step k and node n.
void writeNodalTimeSeries (const std::string& file_name,
                           const int num_dim,
                           const std::vector<int64_t>& node_ids,
                           const std::vector<double>& x,
                           const std::vector<double>& y,
                           const std::vector<double>& z,
                           const std::vector<double>& times,
                           const std::vector<std::string>& var_names,
                           const std::vector<std::vector<std::vector<double>>>& values,
                           const std::vector<int64_t>& triangles = {});

} // namespace exodus
} // namespace Albany

#endif // ALBANY_EXODUS_NODAL_IO_HPP
