//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_OMEGAH_REFERENCE_OUTPUT_HPP
#define ALBANY_OMEGAH_REFERENCE_OUTPUT_HPP

#include "Albany_CommTypes.hpp"
#include "Albany_FieldRemapper.hpp"
#include "Albany_ThyraTypes.hpp"

#include <Omega_h_file.hpp>
#include <Omega_h_mesh.hpp>

#include <Teuchos_ParameterList.hpp>
#include <Teuchos_RCP.hpp>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Albany {

class CombineAndScatterManager;

/*
 * Output of nodal fields of an Omega_h mesh on its reference mesh (the mesh as loaded, before
 * any adaptation), from the 'Reference Mesh Output' sublist of the discretization:
 *
 *   Reference Mesh Output:
 *     File Name: run_on_reference    # VTK: a directory (with steps.pvd); Exodus: a file
 *     Fields: [ice_thickness, thickness_forcing]
 *     Format: VTK                    # VTK (default) or Exodus
 *     Write Interval: 1              # every n-th output of the discretization
 *
 * At each output, the fields (vertex tags of the current mesh) are interpolated at the vertices
 * of the reference mesh, with Q: P1 interpolation from the current mesh (RemapBuilder and
 * CrsFieldRemapper), rebuilt after each adaptation. Before the first adaptation, the current mesh
 * is the reference mesh, and the values are copied. The result is one time series on a fixed
 * mesh, which can be compared across runs that adapted differently:
 *  - VTK: a series written by Omega_h::vtk::Writer;
 *  - Exodus: one file (written by rank 0) with the reference mesh (node ids = vertex globals + 1,
 *    as for the time series read on Omega_h meshes, and its triangles), and one nodal variable
 *    per field component (name, or name_x/_y/_z, or name_1, name_2, ...). It can be read back as
 *    a time series, on the reference mesh ('Source Mesh: Same') or on any mesh ('Source Mesh:
 *    File').
 * Times that are not after the last time written are skipped, so the times of the series
 * increase. Where the current mesh is finer than the reference mesh, the output loses detail.
 */
class OmegahReferenceOutput
{
public:
  // mesh: the current mesh (adapted in place); params: the 'Reference Mesh Output' sublist.
  // adaptive: whether the mesh can be adapted (the remap after an adaptation needs STK search).
  OmegahReferenceOutput (const Teuchos::ParameterList& params,
                         const Teuchos::RCP<Omega_h::Mesh>& mesh,
                         const Teuchos::RCP<const Teuchos_Comm>& comm,
                         const bool adaptive);

  // Keep the reference mesh. Call before the mesh changes for the first time; later calls do
  // nothing. Collective.
  void captureReference ();

  // The mesh changed (e.g., it was adapted): Q is rebuilt at the next write
  void meshChanged ();

  // An output of the discretization at time t: write the fields on the reference mesh, if it
  // is due ('Write Interval') or forced. Collective.
  void write (const double time, const bool force);

private:
  // The values of a vertex tag of the current mesh on the owned reference vertices
  Teuchos::RCP<Thyra_MultiVector> valuesOnReference (const std::string& name);

  // Build Q, from the owned vertices of the current mesh to the owned reference vertices
  void buildRemapper ();

  void writeExodus (const double time, const std::vector<Teuchos::RCP<Thyra_MultiVector>>& values);

  std::string               m_file_name;
  std::vector<std::string>  m_fields;
  std::string               m_format;
  int                       m_interval = 1;

  Teuchos::RCP<Omega_h::Mesh>       m_mesh;
  Teuchos::RCP<const Teuchos_Comm>  m_comm;

  // The reference mesh: a copy of the mesh as loaded (Omega_h arrays are shared and immutable,
  // so the copy keeps them when the mesh is adapted)
  std::unique_ptr<Omega_h::Mesh>        m_reference;
  Teuchos::RCP<const Thyra_VectorSpace> m_reference_vs;  // owned reference vertices
  bool                                  m_mesh_changed = false;

  // Q, and its source space (the owned vertices of the current mesh)
  Teuchos::RCP<const FieldRemapper>     m_remapper;
  Teuchos::RCP<const Thyra_VectorSpace> m_current_vs;

  int                   m_num_calls = 0;
  int                   m_num_written = 0;
  std::optional<double> m_last_time;

  // VTK
  Omega_h::vtk::Writer m_vtk_writer;

  // Exodus: the reference vertices on rank 0 (in the file's order), the transfer to them, and
  // the number of components of each field (fixed by the first write)
  Teuchos::RCP<const CombineAndScatterManager> m_to_root;
  std::vector<int>                             m_num_components;
};

} // namespace Albany

#endif // ALBANY_OMEGAH_REFERENCE_OUTPUT_HPP
