//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_TIME_DEPENDENT_INPUT_MANAGER_HPP
#define ALBANY_TIME_DEPENDENT_INPUT_MANAGER_HPP

#include "Albany_KokkosTypes.hpp"
#include "Albany_ThyraTypes.hpp"

#include <Teuchos_FancyOStream.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Teuchos_RCP.hpp>

#include <functional>
#include <set>
#include <string>
#include <vector>

namespace Albany {

/*
 * The input fields of one mesh whose values change in time, and how to bring them to a time t.
 *
 * Built from the 'Required Fields Info' entries of the mesh. In this version, a field is
 * time-dependent if its sublist has 'Time Dependent: true'. It must be an input ('Field Usage'
 * Input or Input-Output) with 'Field Origin: File' and a 'Field Expression', which can use the
 * time 't' (e.g., ['a=2', 'x+a*sin(t)']). The static load of the mesh skips these fields: they
 * get their values at the first update.
 *
 * The manager writes the new values in the mesh fields (nodal fields, through MeshAccess), and
 * returns the names of the states that changed. Copying them into the per-element state arrays,
 * and everything downstream, is the job of the caller (see AbstractDiscretization).
 *
 * The manager does not skip repeated times (Application does), so that an update after
 * the mesh changed (e.g., after adaptation) re-evaluates the fields on the new mesh.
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
  };

  explicit TimeDependentInputManager (const MeshAccess& mesh_access);

  // Whether a 'Required Fields Info' entry is a time-dependent input, i.e., it has
  // 'Time Dependent: true' (throws if the entry can't be time-dependent)
  static bool isTimeDependent (const Teuchos::ParameterList& field_params);

  // Whether a 'Required Fields Info' list has any time-dependent input
  static bool hasTimeDependentFields (const Teuchos::ParameterList& req_fields_info);

  // Add the time-dependent inputs of a 'Required Fields Info' list. A field already
  // added (e.g., listed again for another side of the same mesh) is replaced.
  void addFields (const Teuchos::ParameterList& req_fields_info);

  bool empty () const { return m_fields.empty(); }
  bool hasField (const std::string& name) const;
  std::vector<std::string> names () const;

  // Bring all the fields to time t, and store them in the mesh.
  // Returns the names of the states that changed. Collective.
  std::set<std::string> update (const double t);

private:
  struct ExprField {
    std::string           name;    // the state name
    Teuchos::ParameterList params; // the 'Required Fields Info' entry
    bool                  scalar;
  };

  MeshAccess              m_mesh_access;
  std::vector<ExprField>  m_fields;

  // computeField prints a line for each field: keep the updates quiet
  Teuchos::RCP<Teuchos::FancyOStream> m_quiet_out;
};

} // namespace Albany

#endif // ALBANY_TIME_DEPENDENT_INPUT_MANAGER_HPP
