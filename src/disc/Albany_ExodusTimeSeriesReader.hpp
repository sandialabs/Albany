//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_EXODUS_TIME_SERIES_READER_HPP
#define ALBANY_EXODUS_TIME_SERIES_READER_HPP

#include "Albany_TimeSeriesReader.hpp"
#include "Albany_CombineAndScatterManager.hpp"
#include "Albany_CommTypes.hpp"
#include "Albany_KokkosTypes.hpp"
#include "Albany_ThyraTypes.hpp"

#include <Teuchos_RCP.hpp>

#include <string>
#include <vector>

namespace Albany {

/*
 * The nodes of an Exodus file, matched with the nodes of the simulation mesh, and the
 * transfer of nodal values from the file to the mesh.
 *
 * Rank 0 reads the file (one snapshot at a time later on), and the values are scattered
 * to the mesh nodes, matched by id: file node id = mesh node GID + 1 (the convention of
 * the STK meshes read from Exodus).
 *
 * At construction, the file's nodes are checked against the mesh: same number of nodes,
 * same ids, and same coordinates for the same id (within a tolerance relative to the size
 * of the mesh). Any mismatch is an error: the file is on another mesh, or on the same mesh
 * with another numbering, and its values can't be used without a remap.
 *
 * Collective: all ranks construct it, and get the same times and variable names.
 */
class ExodusFileNodes
{
public:
  using coords_view_t = Kokkos::View<double**,DeviceView1d<double>::memory_space>;

  // mesh_vs: the mesh nodes where values are needed (the map may overlap across ranks).
  // x, y, z: their coordinates (extents: local size of mesh_vs, 1), in the order of mesh_vs;
  //          y and z may be empty views, for lower dimensional meshes.
  // rel_tol: tolerance on the coordinates, relative to the diagonal of the mesh's bounding box.
  ExodusFileNodes (const std::string& file_name,
                   const Teuchos::RCP<const Thyra_VectorSpace>& mesh_vs,
                   const coords_view_t& x,
                   const coords_view_t& y,
                   const coords_view_t& z,
                   const double rel_tol,
                   const Teuchos::RCP<const Teuchos_Comm>& comm);

  const std::string& fileName () const { return m_file_name; }

  // The stored times and the names of the nodal variables, as in the file
  const std::vector<double>&      fileTimes () const { return m_times; }
  const std::vector<std::string>& nodalVariables () const { return m_nodal_vars; }

  Teuchos::RCP<const Thyra_VectorSpace> meshSpace () const { return m_cas->getOverlappedVectorSpace(); }

  // All the file's nodes on rank 0, in file order (empty on the other ranks)
  Teuchos::RCP<const Thyra_VectorSpace> fileSpace () const { return m_cas->getOwnedVectorSpace(); }

  // Move values (one column per variable) from the file nodes to the mesh nodes
  void scatter (const Thyra_MultiVector& file_values, Thyra_MultiVector& mesh_values) const;

  const Teuchos::RCP<const Teuchos_Comm>& comm () const { return m_comm; }

private:
  std::string                               m_file_name;
  std::vector<double>                       m_times;
  std::vector<std::string>                  m_nodal_vars;
  Teuchos::RCP<const CombineAndScatterManager> m_cas;
  Teuchos::RCP<const Teuchos_Comm>          m_comm;
};

/*
 * The time series of one nodal field in an Exodus file, on the nodes of the simulation mesh.
 *
 * A scalar field is the nodal variable with the field's name; a vector field has one variable
 * per component, named as STK writes them: name_x, name_y, name_z, or name_1, name_2, ...
 * (see exodus::nodalComponentNames). The snapshots are on the mesh nodes (sourceSpace() is
 * the mesh space of the file nodes), so the field needs no remap.
 */
class ExodusTimeSeriesReader : public TimeSeriesReader
{
public:
  // scale_factors: empty, or one per component (values are multiplied by them when read)
  ExodusTimeSeriesReader (const Teuchos::RCP<const ExodusFileNodes>& nodes,
                          const std::string& field_name,
                          const int num_components,
                          const std::vector<double>& scale_factors = {});

  std::vector<double> fileTimes () const override { return m_nodes->fileTimes(); }
  int numComponents () const override { return static_cast<int>(m_var_names.size()); }
  Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const override { return m_nodes->meshSpace(); }

  void read (const int step, Thyra_MultiVector& values) const override;

  // The names of the variables read, one per component
  const std::vector<std::string>& variableNames () const { return m_var_names; }

private:
  Teuchos::RCP<const ExodusFileNodes>   m_nodes;
  std::vector<std::string>              m_var_names;
  std::vector<double>                   m_scale_factors;
};

} // namespace Albany

#endif // ALBANY_EXODUS_TIME_SERIES_READER_HPP
