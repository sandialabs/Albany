//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_TIME_DEPENDENT_INPUT_MANAGER_HPP
#define ALBANY_TIME_DEPENDENT_INPUT_MANAGER_HPP

#include "Albany_CommTypes.hpp"
#include "Albany_KokkosTypes.hpp"
#include "Albany_ThyraTypes.hpp"
#include "Albany_TimeSeriesField.hpp"

#include <Teuchos_FancyOStream.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Teuchos_RCP.hpp>

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace Albany {

class ExodusFileNodes;

/*
 * The input fields of one mesh whose values change in time, and how to bring them to a time t.
 *
 * Built from the 'Required Fields Info' entries of the mesh. An input field ('Field Usage' Input
 * or Input-Output) is time-dependent if
 *  - it has 'Time Dependent: true', 'Field Origin: File' and a 'Field Expression', which can use
 *    the time 't' (e.g., ['a=2', 'x+a*sin(t)']);
 *  - or it has a 'Time Series' sublist: the field is read from the time steps of an Exodus
 *    file, and interpolated in time (see TimeSeriesField and TimeAxis). The file is on the
 *    simulation mesh ('Source Mesh: Same'), or on a mesh of triangles of its own ('Source Mesh:
 *    File'), from which the snapshots are remapped onto the mesh nodes (P1 interpolation,
 *    see RemapBuilder; the fields of a file share its remapper).
 * The static load of the mesh skips these fields: they get their values at the first update.
 *
 * The manager writes the new values in the mesh fields (nodal fields, through MeshAccess), and
 * returns the names of the states that changed. Copying them into the per-element state arrays,
 * and everything downstream, is the job of the caller (see AbstractDiscretization).
 *
 * The manager does not skip repeated times (Application does), so that an update after
 * the mesh changed (e.g., after adaptation) re-evaluates the fields on the new mesh. A time
 * series is stored again only if its snapshots or weights changed since the last store (e.g.,
 * not while the time stays past the end of its record).
 */
class TimeDependentInputManager
{
public:
  using coords_view_t = Kokkos::View<double**,DeviceView1d<double>::memory_space>;

  // How the manager reads and writes a mesh. Each mesh type provides its own.
  struct MeshAccess {
    // Return the space of the nodes where nodal input fields are stored, and fill x, y, z
    // (extents: local size of that space, 1) with the current coordinates of those nodes,
    // in the same order. y and z may be left empty if the mesh dimension is lower.
    // Called on all ranks, and it may be collective.
    std::function<Teuchos::RCP<const Thyra_VectorSpace>(coords_view_t& x, coords_view_t& y, coords_view_t& z)> get_nodes;

    // Store a nodal field in the mesh. The values live on a space returned by get_nodes.
    std::function<void(const std::string& name, const Teuchos::RCP<const Thyra_MultiVector>& values)> store_nodal_field;

    Teuchos::RCP<const Teuchos_Comm> comm;

    // The Exodus file the mesh was read from, for 'Field Origin: Mesh' time series: only for a
    // mesh read from one Exodus file (not from per-rank files). If there is none, why not (for
    // the error).
    std::string mesh_file_name;
    std::string no_mesh_file_reason = "the mesh was not read from an Exodus file";

    // Whether this mesh can hold time series read from files, and if not, why (for the error)
    bool supports_time_series = false;
    std::string no_time_series_reason = "time series are not supported on this mesh type yet";

    // The dimension of the mesh. 'Source Mesh: File' remaps from triangles in x and y, so
    // it needs a 2d mesh.
    int mesh_dim = 0;
  };

  explicit TimeDependentInputManager (const MeshAccess& mesh_access);

  // Whether a 'Required Fields Info' entry is a time-dependent input, i.e., it has
  // 'Time Dependent: true' or a 'Time Series' (throws if the entry can't be time-dependent)
  static bool isTimeDependent (const Teuchos::ParameterList& field_params);

  // Whether a 'Required Fields Info' list has any time-dependent input
  static bool hasTimeDependentFields (const Teuchos::ParameterList& req_fields_info);

  // Add the time-dependent inputs of a 'Required Fields Info' list. A field already
  // added (e.g., listed again for another side of the same mesh) is replaced.
  void addFields (const Teuchos::ParameterList& req_fields_info);

  bool empty () const { return m_fields.empty() and m_series.empty(); }
  bool hasField (const std::string& name) const;
  std::vector<std::string> names () const;

  // Bring all the fields to time t, and store them in the mesh (the time series whose values
  // changed). Returns the names of the states that changed. Collective.
  std::set<std::string> update (const double t);

  // The time of the last update (empty: no update yet)
  const std::optional<double>& lastTime () const { return m_last_time; }

  // Whether some time series are read on the simulation mesh ('Source Mesh: Same'): after the
  // mesh changes, their snapshots are remapped from the mesh as it was when they were read
  // (see meshChanged)
  bool hasSeriesOnSimulationMesh () const;

  // The mesh nodes changed (e.g., the mesh was adapted): map the stored snapshots of the time
  // series onto the new nodes. The series read on the simulation mesh use R_reference, which
  // maps from the nodes of the mesh as it was when they were read (the reference mesh) to the
  // current nodes (it can be null if there are no such series). The series on a file's own
  // mesh get new weights from that mesh. The fields in the mesh are not updated: call update.
  // Collective.
  void meshChanged (const Teuchos::RCP<const FieldRemapper>& R_reference);

  // Check that every time in times (model times) is a stored time of each time series field
  // with 'Interpolation: Exact' (e.g., the times of the responses of a transient calibration).
  // source says where the times come from, for the error message.
  void checkExactTimes (const std::vector<double>& times, const std::string& source) const;

private:
  struct ExprField {
    std::string           name;    // the state name
    Teuchos::ParameterList params; // the 'Required Fields Info' entry
    bool                  scalar;
  };

  struct SeriesField {
    std::string                      name;     // the state name
    Teuchos::RCP<TimeSeriesField>    series;
    Teuchos::RCP<Thyra_MultiVector>  values;   // work space for the current values
    bool                             warned = false;  // about a time out of the stored range
    // The snapshots and weights of the values last stored in the mesh (none: not stored yet)
    std::optional<TimeAxis::Bracket> stored;
    std::string                      file;
    bool                             on_file_mesh = false;   // 'Source Mesh: File'
    bool                             outside_error = false;  // 'Outside Policy: Error'
  };

  // A file read on its own mesh, and the remapper from its nodes to the mesh nodes
  struct FileMesh {
    Teuchos::RCP<const ExodusFileNodes> nodes;
    Teuchos::RCP<const FieldRemapper>   remapper;
    long long                           num_outside = 0;  // mesh nodes outside the file's mesh
  };

  // Build the time series of one 'Required Fields Info' entry
  SeriesField createSeriesField (const std::string& name, const Teuchos::ParameterList& field_params);

  // Compute the remapper of a file mesh onto the current mesh nodes. Collective.
  void buildFileMeshRemapper (const std::string& file, FileMesh& fm, const bool at_setup) const;

  // With 'Outside Policy: Error', mesh nodes outside the file's mesh are an error
  void checkOutside (const SeriesField& f) const;

  MeshAccess              m_mesh_access;
  std::vector<ExprField>  m_fields;
  std::vector<SeriesField> m_series;

  // The nodes of each file read on the simulation mesh, matched with the mesh nodes, and the
  // files read on their own mesh (shared by the fields of a file)
  std::map<std::string,Teuchos::RCP<const ExodusFileNodes>> m_files;
  std::map<std::string,FileMesh> m_file_meshes;

  std::optional<double> m_last_time;

  // computeField prints a line for each field: keep the updates quiet
  Teuchos::RCP<Teuchos::FancyOStream> m_quiet_out;
};

} // namespace Albany

#endif // ALBANY_TIME_DEPENDENT_INPUT_MANAGER_HPP
