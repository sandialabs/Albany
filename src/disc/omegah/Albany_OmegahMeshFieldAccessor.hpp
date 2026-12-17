#ifndef ALBANY_OMEGAH_MESH_FIELD_ACCESSOR_HPP
#define ALBANY_OMEGAH_MESH_FIELD_ACCESSOR_HPP

#include "Albany_AbstractMeshFieldAccessor.hpp"
#include "Albany_DiscretizationUtils.hpp" // Temporary, for NotYetIMplemented exception

#include "Omega_h_mesh.hpp"

namespace Albany {

class OmegahMeshFieldAccessor : public AbstractMeshFieldAccessor
{
public:
  OmegahMeshFieldAccessor (const Teuchos::RCP<Omega_h::Mesh>& mesh);
  ~OmegahMeshFieldAccessor () = default;

  void addStateStruct(const Teuchos::RCP<StateStruct>& st) override;

  void createStateArrays (const WorksetArray<int>& worksets_sizes) override;
  using AbstractMeshFieldAccessor::transferNodeStatesToElemStates;
  void transferNodeStatesToElemStates (const std::set<std::string>& names) override;
  void transferElemStateToNodeState (const std::string& name) override;

  // TODO: move this in the base class?
  void addFieldOnMesh (const std::string& name,
                       const int entityDim,
                       const int numComps);

  void setFieldOnMesh (const std::string& name,
                       const int entityDim,
                       const Teuchos::RCP<const Thyra_MultiVector>& mv);

  // The values of a mesh tag on the owned entities, the reverse of setFieldOnMesh: vs is the space
  // of the owned entities, in the order of OmegahGhost::getOwnedEntityGids. One column per component.
  Teuchos::RCP<Thyra_MultiVector>
  getFieldOnMesh (const std::string& name,
                  const int entityDim,
                  const Teuchos::RCP<const Thyra_VectorSpace>& vs) const;

  // Read from mesh methods
  void fillSolnVector (Thyra_Vector&        /* soln */,
                       const dof_mgr_ptr_t& /* sol_dof_mgr */,
                       const bool           /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::fillSolnVector");
  }

  void fillVector (Thyra_Vector&        field_vector,
                   const std::string&   field_name,
                   const dof_mgr_ptr_t& field_dof_mgr,
                   const bool           overlapped) override;

  void fillSolnMultiVector (Thyra_MultiVector&   /* soln */,
                            const dof_mgr_ptr_t& /* sol_dof_mgr */,
                            const bool           /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::fillSolnMultiVector");
  }

  void fillSolnSensitivity(Thyra_MultiVector&                    /* dxdp */,
                           const Teuchos::RCP<const DOFManager>& /* solution_dof_mgr */,
                           const bool                            /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::fillSolnSensitivity");
  }

  // Write to mesh methods
  void saveVector (const Thyra_Vector&  field_vector,
                   const std::string&   field_name,
                   const dof_mgr_ptr_t& field_dof_mgr,
                   const bool           overlapped) override;

  void saveSolnVector (const Thyra_Vector&  /* soln */,
                       const mv_ptr_t&      /* soln_dxdp */,
                       const dof_mgr_ptr_t& /* sol_dof_mgr */,
                       const bool           /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::saveSolnVector");
  }

  void saveSolnVector (const Thyra_Vector&  /* soln */,
                       const mv_ptr_t&      /* soln_dxdp */,
                       const Thyra_Vector&  /* soln_dot */,
                       const dof_mgr_ptr_t& /* sol_dof_mgr */,
                       const bool           /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::saveSolnVector");
  }

  void saveSolnVector (const Thyra_Vector&  /* soln */,
                       const mv_ptr_t&      /* soln_dxdp */,
                       const Thyra_Vector&  /* soln_dot */,
                       const Thyra_Vector&  /* soln_dotdot */,
                       const dof_mgr_ptr_t& /* sol_dof_mgr */,
                       const bool           /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::saveSolnVector");
  }

  void saveResVector (const Thyra_Vector&  /* res */,
                      const dof_mgr_ptr_t& /* dof_mgr */,
                      const bool           /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::saveResVector");
  }

  void saveSolnMultiVector (const Thyra_MultiVector& /* soln */,
                            const mv_ptr_t&          /* soln_dxdp */,
                            const dof_mgr_ptr_t&     /* node_vs */,
                            const bool               /* overlapped */) override
  {
    TEUCHOS_TEST_FOR_EXCEPTION(true,NotYetImplemented,"OmegahMeshFieldAccessor::saveSolnMultiVector");
  }

  void setSolutionFieldsMetadata (const int neq) override;

  // To be called after adaptation, where the stored tags are no longer valid and need to be reset.
  // Tags that did not survive the adaptation are zero-filled, with a warning, except those in
  // refilled (e.g., input fields set again from the reference mesh right after this).
  void reset_mesh_tags (const std::set<std::string>& refilled = {});

  // Copy the owned values of a tag to its ghost copies (Omega_h's sync_tag), keeping the tag's
  // memory shared with the array this accessor writes to (and that the node states view).
  // Calling m_mesh->sync_tag directly would give the tag a new array, so later writes through
  // setFieldOnMesh would not reach the mesh.
  void syncTag (const std::string& name);

  // Names of the fields stored on mesh vertices. Omega_h drops any tag that is not
  // registered in AdaptOpts::xfer_opts, so these must be registered for interpolation
  // before adapting, or they would come back zero-filled on the new mesh.
  std::vector<std::string> get_nodal_field_names () const;

  // Copy ncomps components of an existing vertex tag into a new vertex tag. Component c
  // of the new tag is component first_cmp+c*stride of the source tag. Supports unpacking
  // the 'solution' tag into per level tags by component (e.g., velocity, thickness, etc.).
  void addVertexTagSlice (const std::string& src_name,
                          const std::string& dst_name,
                          const int          first_cmp,
                          const int          ncomps,
                          const int          stride = 1);

  // Remove a tag added by addVertexTagSlice. No-op if the tag is not present.
  void removeVertexTag (const std::string& name);

protected:
  Teuchos::RCP<Omega_h::Mesh>   m_mesh;

  struct TagHandle {
    Omega_h::Write<ST> array;
    int                ent_dim;
    int                ncomps;
  };
  std::map<std::string,TagHandle> m_tags;
};

} // namespace Albany

#endif // ALBANY_OMEGAH_MESH_FIELD_ACCESSOR_HPP
