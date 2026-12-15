#ifndef ALBANY_OMEGAH_GENERIC_MESH_HPP
#define ALBANY_OMEGAH_GENERIC_MESH_HPP

#include "Albany_AbstractMeshStruct.hpp"
#include "Albany_OmegahMeshFieldAccessor.hpp"
#include "Albany_RemapBuilder.hpp"

#include "Omega_h_mesh.hpp"

#include <set>

namespace Albany {

class OmegahGenericMesh : public AbstractMeshStruct {
public:
  template<typename T>
  using strmap_t = std::map<std::string,T>;

  OmegahGenericMesh(const Teuchos::RCP<Teuchos::ParameterList>& params);

  virtual ~OmegahGenericMesh () = default;

  // ------------- Override from base class ------------- //
  std::string meshLibName () const override { return "Omega_h"; }

  void setFieldData (const Teuchos::RCP<const Teuchos_Comm>& comm,
                     const Teuchos::RCP<StateInfoStruct>& sis,
                     std::map<std::string, Teuchos::RCP<StateInfoStruct> > side_set_sis) override;
  void setBulkData (const Teuchos::RCP<const Teuchos_Comm>& comm) override;

  LO get_num_local_nodes () const override;
  LO get_num_local_elements  () const override;
  GO get_max_node_gid () const override;
  GO get_max_elem_gid () const override;

  Teuchos::RCP<AbstractMeshFieldAccessor> get_field_accessor () const override { return m_field_accessor; }

  // ------------- Omegah specific methods -------------- //

        Teuchos::RCP<const Omega_h::Mesh>  getOmegahMesh () const { return m_mesh.getConst(); }
  const Teuchos::RCP<      Omega_h::Mesh>& getOmegahMesh ()       { return m_mesh; }

  bool hasRestartSolution () const { return m_has_restart_solution; }

  auto coords_dev  () const { return m_coords_d; }
  auto coords_host () const { return m_coords_h; }

  int part_dim (const std::string& part_name) const;

  // Declare a new part of the mesh, and/or set a tag in the mesh, which states
  // whether each entity belongs to the part or not.
  // If markDownward=true, then all entities of lower dimension bounding each marked entity
  // will be marked as belonging to the part.
  void declare_part (const std::string& name, const Topo_type t);
  void declare_part (const std::string& name, const Topo_type t,
                     Omega_h::Read<Omega_h::I8> is_entity_in_part,
                     const bool markDownward);
  void mark_part_entities (const std::string& name,
                           Omega_h::Read<Omega_h::I8> is_entity_in_part,
                           const bool markDownward);

  void setCoordinates();
  std::vector<std::string> createNodeSets();
  std::vector<std::string> createSideSets();

  // The max node/elem gids are lazily computed and cached. Adaptation changes them,
  // so the cache must be dropped after the mesh is modified.
  void invalidateCachedMaxGids ();

  // Recompute meshSpecs[0]->worksetSize from the current element count.
  // Must be called after the mesh is adapted.
  void updateWorksetSize ();

  // ---------- Input fields and mesh adaptation ---------- //
  //
  // After an adaptation, an input field from 'Required Fields Info' gets its values either
  //  - from the reference mesh (the mesh as loaded, before any adaptation): the data on the
  //    reference mesh is interpolated at the vertices of the adapted mesh (P1 interpolation,
  //    with RemapBuilder). This is the default for inputs ('Field Usage: Input'), and the only
  //    choice for time-dependent ones, whose stored snapshots are on the reference mesh (or
  //    on a file's own mesh, for the time series with 'Source Mesh: File': these are
  //    remapped from that mesh instead);
  //  - or from the previous mesh, by Omega_h's transfer, as the other nodal fields. This is
  //    the default for 'Field Usage: Input-Output', since the run changes these fields.
  // 'Transfer On Adaptation' (Remap From Reference, Interpolate From Previous) in the field
  // sublist overrides the default. Only nodal fields can be remapped from the reference.

  // The fields remapped from the reference mesh: Omega_h's transfer must leave them out
  const std::set<std::string>& getFieldsRemappedFromReference () const { return m_remapped_from_reference; }

  // Keep the reference mesh (its geometry and owned vertices) and the values of the static fields
  // remapped from it. Call before the mesh changes for the first time; later calls do nothing.
  void captureReference ();

  // After the mesh changed (adapted, re-ghosted, with its coordinates and tags reset): build the
  // interpolation from the reference mesh to the current owned vertices (if some fields take
  // their data from it), and set the fields remapped from the reference (the time-dependent
  // ones at the time of their last update). Warns if the current mesh is much finer than the
  // reference somewhere.
  void remapFieldsFromReference ();

protected:
  // Load a mesh from a .osh file
  void loadOmegahMesh ();

  // Builds a box mesh
  void buildBox (const int dim);

  struct GeoModelEntity {
    int dim;
    int id;
  };

  using PartToGeoModelEntities = strmap_t<std::vector<GeoModelEntity>>;

  // NOTE: these two are hard-coded for box meshes, and must only be used from buildBox
  PartToGeoModelEntities setNodeSetsGeoModelEntities () const;
  PartToGeoModelEntities setSideSetsGeoModelEntities () const;

  // Fills nodeSetsGeoModelEntities/sideSetsGeoModelEntities using the omegah class
  // sets named in the 'Mark Parts' input array. Used for meshes read from file.
  void readGeoModelEntitiesFromClassSets ();

  void loadRequiredInputFields (const Teuchos::RCP<const Teuchos_Comm>& comm,
                                Teuchos::ParameterList& req_fields_info) override;

  // Store the values of an input field on the owned entities, and sync the ghosts
  void setInputFieldOnMesh (const std::string& fname,
                            const int ent_dim,
                            const Teuchos::RCP<const Thyra_MultiVector>& field_mv);

  // Add the time-dependent inputs of req_fields_info (if any) to the manager of this mesh
  void addTimeDependentInputs (const Teuchos::RCP<const Teuchos_Comm>& comm,
                               const Teuchos::ParameterList& req_fields_info);

  // Whether 'Mesh Adaptivity' is on for this mesh
  bool isAdaptive () const;

  // Record how an input field gets its values after an adaptation ('Transfer On Adaptation')
  void setAdaptTransfer (const std::string& fname, const Teuchos::ParameterList& fparams);

  // The space of the owned vertices of the current mesh (as for the input fields)
  Teuchos::RCP<const Thyra_VectorSpace> ownedNodesSpace () const;

  Teuchos::RCP<Teuchos::ParameterList> m_params;

  Teuchos::RCP<Omega_h::Mesh>  m_mesh;

  // Given a part name, returns its topology (in the form of an Omega_h enum
  std::map<std::string,Topo_type>  m_part_topo;

  Teuchos::RCP<OmegahMeshFieldAccessor>     m_field_accessor;

  Kokkos::View<const double*,PHX::Device>                      m_coords_d;
  Kokkos::View<const double*,PHX::Device>::host_mirror_type    m_coords_h;

  mutable GO m_max_node_gid = -1; //set when get_max_node_gid() called
  mutable GO m_max_elem_gid = -1; //set when get_max_elem_gid() called

  bool m_has_restart_solution = false;

  // Whether createSideSets should also tag the entities bounding each side.
  // Needed when a side set doubles as a node set (see createSideSets).
  bool m_mark_side_sets_downward = false;

  // Input fields and mesh adaptation (see getFieldsRemappedFromReference)
  Teuchos::RCP<const Teuchos_Comm>  m_comm;
  std::set<std::string>             m_remapped_from_reference;
  struct Reference {
    remap::SimplexMeshGeometry                    geometry;   // owned elements, local vertices
    Teuchos::RCP<const Thyra_VectorSpace>         nodes_vs;   // owned vertices
    std::map<std::string,Teuchos::RCP<const Thyra_MultiVector>> static_fields;  // on nodes_vs
  };
  Teuchos::RCP<Reference>           m_reference;

private:

  // For each node/side set name, store the geometric model entities that belong to it
  PartToGeoModelEntities nodeSetsGeoModelEntities;
  PartToGeoModelEntities sideSetsGeoModelEntities;
};

} // namespace Albany

#endif // ALBANY_OMEGAH_GENERIC_MESH_HPP
