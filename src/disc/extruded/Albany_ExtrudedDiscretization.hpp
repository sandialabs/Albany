//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_EXTRUDED_DISCRETIZATION_HPP
#define ALBANY_EXTRUDED_DISCRETIZATION_HPP

#include "Albany_AbstractDiscretization.hpp"
#include "Albany_ExtrudedMesh.hpp"
#include "Albany_DataTypes.hpp"
#include "Albany_ThyraCrsMatrixFactory.hpp"
#include "Albany_ThyraUtils.hpp"
#include "Albany_NullSpaceUtils.hpp"

#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Albany {

// ====================== STK Discretization ===================== //

class ExtrudedDiscretization : public AbstractDiscretization
{
public:
  //! Constructor
  ExtrudedDiscretization (const Teuchos::RCP<Teuchos::ParameterList>& discParams,
                          const int neq,
                          const Teuchos::RCP<ExtrudedMesh>&        extruded_mesh,
                          const Teuchos::RCP<AbstractDiscretization>& basal_disc,
                          const Teuchos::RCP<const Teuchos_Comm>&     comm,
                          const Teuchos::RCP<RigidBodyModes>& rigidBodyModes = Teuchos::null,
                          const std::map<int, std::vector<std::string>>& sideSetEquations = {});

  //! Destructor
  virtual ~ExtrudedDiscretization() = default;

  //! Get Node set lists (typedef in Albany_DiscretizationUtils.hpp)
  const NodeSetList&      getNodeSets()      const override { return m_nodeSets;      }
  const NodeSetGIDsList&  getNodeSetGIDs()   const override { return m_nodeSetGIDs;   }
  const NodeSetCoordList& getNodeSetCoords() const override { return m_nodeSetCoords; }

  //! Retrieve coordinate vector (num_used_nodes * 3)
  const Teuchos::ArrayRCP<double>& getCoordinates() const override { return m_nodes_coordinates; }

  //! Print the coordinates for debugging
  void printCoords() const override;

  Teuchos::RCP<AbstractMeshStruct> getMeshStruct() const override { return m_extruded_mesh; }

  //! Flag if solution has a restart values -- used in Init Cond
  //! NOTE: the basal mesh often sets 'Restart Index'/'Restart Time' only to load fields, so the
  //!       solution is restarted (from the basal mesh) only if 'Restart Solution' is true.
  bool hasRestartSolution() const override { return m_restart_solution; }

  //! If restarting, convenience function to return restart data time
  double restartDataTime() const override {
    return m_restart_solution ? m_basal_disc->restartDataTime() : -1.0;
  }

  //! After mesh modification, need to update the element connectivity and nodal
  //! coordinates
  void updateMesh() override;

  //! Recompute the 3d states extruded or interpolated from the given basal states (i.e., those
  //! among them listed in 'Extrude Basal Fields' or 'Interpolate Basal Layered Fields'), e.g.
  //! after the basal values changed in time. The basal elem states must be up to date.
  void updateExtrudedStates (const std::set<std::string>& basal_names);

  //! The 3d mesh has no input fields of its own: update the basal ones, then extrude
  //! (or interpolate) those that changed into the 3d states.
  std::set<std::string> updateTimeDependentInputs (const double t) override;

  //! Function that transforms an STK mesh of a unit cube (for LandIce problems)
  void transformMesh();

  //! Get number of spatial dimensions
  int getNumDim() const override { return m_extruded_mesh->meshSpecs[0]->numDim; }

  void setNumEq (int neq) override;

  void setSolutionComponents (const std::vector<std::pair<std::string,int>>& comps) override {
    m_basal_disc->setSolutionComponents(comps);
  }

  // --- Get/set solution/residual/field vectors to/from mesh --- //

  Teuchos::RCP<Thyra_Vector> getSolutionField (const bool overlapped = false) const override;

  void getSolutionMV (Thyra_MultiVector& result, bool overlapped) const override;
  void getSolutionDxDp (Thyra_MultiVector& result, bool overlapped) const override;

  void getField (Thyra_Vector& field_vector, const std::string& field_name) const override;
  void setField (const Thyra_Vector& field_vector,
                 const std::string&  field_name,
                 const bool          overlapped = false) override;

  // --- Methods to write solution in the output file --- //

  //! Write the solution to the mesh database.
  void writeSolutionToMeshDatabase (const Thyra_Vector& solution,
                                    const Teuchos::RCP<const Thyra_MultiVector>& solution_dxdp,
                                    const bool overlapped) override;
  void writeSolutionToMeshDatabase (const Thyra_Vector& solution,
                                    const Teuchos::RCP<const Thyra_MultiVector>& solution_dxdp,
                                    const Thyra_Vector& solution_dot,
                                    const bool overlapped) override;
  void writeSolutionToMeshDatabase (const Thyra_Vector& solution,
                                    const Teuchos::RCP<const Thyra_MultiVector>& solution_dxdp,
                                    const Thyra_Vector& solution_dot,
                                    const Thyra_Vector& solution_dotdot,
                                    const bool overlapped) override;
  void writeSolutionMVToMeshDatabase (const Thyra_MultiVector& solution,
                                      const Teuchos::RCP<const Thyra_MultiVector>& solution_dxdp,
                                      const bool overlapped) override;

  //! Write the solution to file. Must call writeSolution first.
  void writeMeshDatabaseToFile (const double        time,
                                const bool          force_write_solution) override;

  Teuchos::RCP<AdaptationData>
  checkForAdaptationImpl (const Teuchos::RCP<const Thyra_Vector>& solution,
                          const Teuchos::RCP<const Thyra_Vector>& solution_dot,
                          const Teuchos::RCP<const Thyra_Vector>& solution_dotdot,
                          const Teuchos::RCP<const Thyra_MultiVector>& dxdp) override;

  void adapt (const Teuchos::RCP<AdaptationData>& adaptData) override;

  void setFieldData() override;

  Teuchos::RCP<ConnManager> create_conn_mgr (const std::string& part_name) override;

protected:

  Teuchos::ParameterList& getAdaptParams () override;

  void computeCoordinates();
  void createDOFManagers();

  //! Compute jacobian graph
  virtual void computeGraphs();

  //! Process coords for ML
  void setupMLCoords();

  //! Precompute some data divided by workset
  void computeWorksetInfo();

  //! Extrude/interpolate the given basal states into the 3d states (see updateExtrudedStates)
  void extrudeBasalStates (const Teuchos::Array<std::string>& extrude_names,
                           const Teuchos::Array<std::string>& interpolate_names,
                           const bool verbose);

  //! Compute nodesets information
  void computeNodeSets();

  //! Compute sidesets information
  void computeSideSets();

  void buildCellSideNodeNumerationMaps();

  // Create projectors to restrict solution to sidesets
  void buildSideSetProjectors();

  // Copy nodal data between a 3d vector (with dof_mgr_3d, having ncmp fields) and a basal vector
  // (with dof_mgr_2d). The 3d and basal DOF managers LIDs are NOT related by a simple formula,
  // so we must go through the elements connectivity.
  //  - layered=true: the basal dof mgr has ncmp*numLevels fields, and basal field c*numLevels+lev
  //    holds component c at node level lev (same layout as basal 'Node Layered' fields).
  //  - layered=false (only to_basal): the basal dof mgr has ncmp fields, and each basal node gets
  //    the values of the lowest level where the 3d field has dofs (e.g., the top level, for a field
  //    defined only on the top part). Meant for extruded fields.
  void copyNodalData (const Thyra_Vector& src, Thyra_Vector& tgt, const bool to_basal,
                      const DOFManager& dof_mgr_3d, const DOFManager& dof_mgr_2d,
                      const bool layered) const;

  // The 3d solution is stored in the basal mesh as a vector with neq*numLevels components per
  // basal node: basal component eq*numLevels+lev holds equation eq at node level lev.
  void copySolutionData (const Thyra_Vector& src, Thyra_Vector& tgt, const bool to_basal) const;
  Teuchos::RCP<Thyra_Vector>      solutionToBasal (const Thyra_Vector& v, const bool overlapped) const;
  Teuchos::RCP<Thyra_MultiVector> solutionToBasal (const Thyra_MultiVector& mv, const bool overlapped) const;

  Teuchos::RCP<DOFManager>
  create_dof_mgr (const std::string& part_name,
                  const std::string& field_name,
                  const FE_Type fe_type,
                  const int order,
                  const int dof_dim);

  // ==================== Members =================== //

  //! Teuchos communicator
  Teuchos::RCP<const Teuchos_Comm> m_comm;

  Teuchos::RCP<AbstractDiscretization> m_basal_disc;

  //! Whether the solution is read from the basal mesh restart data (set in setFieldData)
  bool m_restart_solution = false;

  //! Equations that are defined only on some side sets of the mesh
  std::map<int, std::vector<std::string>> m_sideSetEquations;

  //! node sets stored as std::map(string ID, int vector of GIDs)
  NodeSetList      m_nodeSets;
  NodeSetGIDsList  m_nodeSetGIDs;
  NodeSetCoordList m_nodeSetCoords;

  // Coordinates spliced together, as [x0,y0,z0,x1,y1,z1,...]
  Teuchos::ArrayRCP<double>   m_nodes_coordinates;

  // Needed to pass coordinates to ML.
  Teuchos::RCP<RigidBodyModes> m_rigid_body_modes;

  // The underlying extruded mesh
  Teuchos::RCP<ExtrudedMesh> m_extruded_mesh;

  // Vertical reference coords of the cell cubature points, for interpolating basal layered
  // fields into 3d QuadPoint states (empty if the problem doesn't provide a cubature)
  std::vector<double> m_qp_ref_z;

  // Sideset discretizations
  strmap_t<Teuchos::RCP<Thyra_LinearOp>>    projectors;
  strmap_t<Teuchos::RCP<Thyra_LinearOp>>    ov_projectors;
};

}  // namespace Albany

#endif  // ALBANY_EXTRUDED_DISCRETIZATION_HPP
