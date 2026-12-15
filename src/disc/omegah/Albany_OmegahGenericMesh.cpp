#include "Albany_OmegahGenericMesh.hpp"
#include "Albany_OmegahUtils.hpp"
#include "Albany_Omegah.hpp"
#include "OmegahGhost.hpp"

#include "Albany_CombineAndScatterManager.hpp"
#include "Albany_ThyraUtils.hpp"
#include "Albany_Gather.hpp"
#include "Albany_StringUtils.hpp"
#include "Albany_config.h"
#ifdef ALBANY_STK_SEARCH
#include "Albany_CommUtils.hpp"
#include "Albany_CrsFieldRemapper.hpp"
#include "Albany_OmegahRemapGeometry.hpp"
#endif

#include <Omega_h_for.hpp>        // for Omega_h::parallel_for
#include <Omega_h_build.hpp>      // for Omega_h::build_box
#include <Omega_h_file.hpp>       // for Omega_h::binary::read
#include <Omega_h_mark.hpp>       // for Omega_h::mark_by_class
#include <Omega_h_array_ops.hpp>  // for Omega_h::land_each
#include <Omega_h_map.hpp>        // for Omega_h::collect_marked
#include <Omega_h_shape.hpp>      // for Omega_h::measure_edges_real

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <regex>

// Uncomment this to print some debug output
// #define DEBUG_OUTPUT

namespace Albany
{

OmegahGenericMesh::
OmegahGenericMesh (const Teuchos::RCP<Teuchos::ParameterList>& params)
 : m_params(params)
{
  const auto& method = m_params->get<std::string>("Mesh Creation Method");
  if (method=="OshFile") {
    loadOmegahMesh();
  } else if (method=="Box1D" or method=="Box2D" or method=="Box3D") {
    // Digits have CONSECUTIVE char values. So '1' = '0'+1, etc.
    int dim = method[3] - '0';
    buildBox(dim);
  } else {
    throw std::runtime_error("Invalid choice for 'Mesh Creation Method'.\n"
                             " - provided choice: " + method + "\n"
                             " - valid choices: OshFile, Box1D, Box2D, Box3D\n");
  }

  m_field_accessor = Teuchos::rcp(new OmegahMeshFieldAccessor(m_mesh));
}

void OmegahGenericMesh::
setFieldData (const Teuchos::RCP<const Teuchos_Comm>& /* comm */,
              const Teuchos::RCP<StateInfoStruct>& sis,
              std::map<std::string, Teuchos::RCP<StateInfoStruct> > side_set_sis)
{
  get_field_accessor()->addStateStructs(sis);

  // We don't yet support side discretizations for omegah meshes
  (void) side_set_sis;

  m_field_data_set = true;
}

void OmegahGenericMesh::
setBulkData (const Teuchos::RCP<const Teuchos_Comm>& comm)
{
  loadRequiredInputFields(comm,m_params->sublist("Required Fields Info"));
  m_bulk_data_set = true;
}

LO OmegahGenericMesh::get_num_local_nodes () const
{
  TEUCHOS_TEST_FOR_EXCEPTION (not isBulkDataSet(), std::runtime_error,
      "Error! Cannot query number of local nodes until bulk data is set.\n");

  const auto nverts = OmegahGhost::getNumEntsInClosureOfOwnedElms(*m_mesh, Omega_h::VERT);
  return nverts;
}

LO OmegahGenericMesh::get_num_local_elements () const
{
  TEUCHOS_TEST_FOR_EXCEPTION (not isBulkDataSet(), std::runtime_error,
      "Error! Cannot query number of local elements until bulk data is set.\n");

  const auto nelems = OmegahGhost::getNumOwnedElms(*m_mesh);
  return nelems;
}

void OmegahGenericMesh::invalidateCachedMaxGids ()
{
  m_max_node_gid = -1;
  m_max_elem_gid = -1;
}

// Freeze the workset size across a mesh adaptation.
// The Phalanx data layouts (and hence every field allocation) are built once, at
// problem construction, from meshSpecs[0]->worksetSize. Recomputing the workset size
// from the new element count would let it grow past those frozen extents, and the
// evaluators - which loop over the state arrays - would write out of bounds.
// Keeping it fixed means the adapted mesh is simply split into MORE worksets, each no
// larger than what the fields were allocated for.
// NOTE: this mirrors what STKDiscretization::adapt does, where the current workset
//       size is pushed back into the params before the mesh is rebuilt.
void OmegahGenericMesh::updateWorksetSize ()
{
  // Nothing to do: the workset size must NOT change. This is kept as an explicit
  // no-op (rather than removing the call) to document the invariant.
}

GO OmegahGenericMesh::get_max_node_gid () const
{
  if (m_max_node_gid==-1) {
    auto global_h = hostRead(OmegahGhost::getEntGidsInClosureOfOwnedElms(*m_mesh, Omega_h::VERT));
    for (int i=0; i<global_h.size(); ++i) {
      m_max_node_gid = std::max(m_max_node_gid,GO(global_h[i]));
    }

    auto comm = m_mesh->comm();
    m_max_node_gid = comm->allreduce(static_cast<std::int64_t>(m_max_node_gid),OMEGA_H_MAX);
  }
  return m_max_node_gid;
}

GO OmegahGenericMesh::get_max_elem_gid () const
{
  if (m_max_elem_gid==-1) {
    auto global_h = hostRead(OmegahGhost::getEntGidsInClosureOfOwnedElms(*m_mesh, m_mesh->dim()));
    for (int i=0; i<global_h.size(); ++i) {
      m_max_elem_gid = std::max(m_max_elem_gid,GO(global_h[i]));
    }

    auto comm = m_mesh->comm();
    m_max_elem_gid = comm->allreduce(static_cast<std::int64_t>(m_max_elem_gid),OMEGA_H_MAX);
  }
  return m_max_elem_gid;
}

int OmegahGenericMesh::
part_dim (const std::string& part_name) const
{
  TEUCHOS_TEST_FOR_EXCEPTION (m_part_topo.find(part_name)==m_part_topo.end(), std::runtime_error,
      "[OmegahGenericMesh::part_dim] Error! Cannot find input part: " << part_name << "\n");
  return topo_dim(m_part_topo.at(part_name));
}

void OmegahGenericMesh::
declare_part (const std::string& name, const Topo_type topo)
{
  TEUCHOS_TEST_FOR_EXCEPTION (
      m_part_topo.find(name)!=m_part_topo.end() and m_part_topo[name]!=topo, std::logic_error,
      "[OmegahGenericMesh::declare_part] Error! Redefining part topology to a different value.\n"
      "  - part name: " << name << "\n"
      "  - curr topo: " << e2str(m_part_topo[name]) << "\n"
      "  - new  topo: " << e2str(topo) << "\n");

  // Check that this topo matches the topo of one of the element sub-entities topos
  TEUCHOS_TEST_FOR_EXCEPTION (not m_mesh->has_ents(topo_dim(topo)), std::logic_error,
      "[OmegahGenericMesh::declare_part] Mesh does not store any entity of the input topology.\n"
      "  - part name: " << name << "\n"
      "  - part dim : " << topo_dim(topo) << "\n"
      "  - part topo: " << e2str(topo) << "\n"
      "  - mesh dim : " << m_mesh->dim() << "\n"
      "  - mesh type: " << e2str(m_mesh->family()) << "\n");

  // All good, store it
  m_part_topo[name] = topo;
}

void OmegahGenericMesh::
declare_part (const std::string& name, const Topo_type topo,
              Omega_h::Read<Omega_h::I8> is_entity_in_part,
              const bool markDownward)
{
  declare_part (name,topo);
  mark_part_entities (name,is_entity_in_part,markDownward);
}

void OmegahGenericMesh::
mark_part_entities (const std::string& name,
                   Omega_h::Read<Omega_h::I8> is_entity_in_part,
                   const bool markDownward)
{
  TEUCHOS_TEST_FOR_EXCEPTION (m_part_topo.find(name)==m_part_topo.end(), std::runtime_error,
      "[OmegahGenericMesh::mark_part_entities] Error! Part not found.\n"
      "  - part name: " << name << "\n");

  auto dim = topo_dim(m_part_topo[name]);

  TEUCHOS_TEST_FOR_EXCEPTION (is_entity_in_part.size()!=m_mesh->nents(dim), std::logic_error,
      "[OmegahGenericMesh::mark_part_entities] Error! Input array has the wrong dimensions.\n"
      "  - part name: " << name << "\n"
      "  - part dim : " << dim << "\n"
      "  - num ents : " << m_mesh->nents(dim) << "\n"
      "  - array dim: " << is_entity_in_part.size() << "\n");
  m_mesh->add_tag(dim,name,1,is_entity_in_part);

  if (markDownward) {
    TEUCHOS_TEST_FOR_EXCEPTION (dim==0, std::logic_error,
      "[OmegahGenericMesh::mark_part_entities] Error! Cannot mark downward if the part dimension is 0.\n"
      "  - part name: " << name << "\n"
      "  - part dim : " << dim << "\n")

    // NOTE: In the following, we keep converting Topo_type to its integer dim. That's because
    //       Omega_h::Mesh seems to store a valid nent(dim) count, but uninited nent(topo) count.
    //       If topo is 2d (or less), we can safely use nent(dim), since there is only one possible
    //       down_topo (edge or vertex) for each topo. But if this method is called to mark a 3d
    //       region, then down ents may be of multiple topos (e.g., tria and quad for a wedge).
    //       Until then, turn topo into dim
    auto upMarked = is_entity_in_part;
    auto topo = m_part_topo[name];
    while (topo!=Topo_type::vertex) {
      const auto down_topo = get_side_topo(topo);

      Omega_h::Write<Omega_h::I8> downMarked (m_mesh->nents(topo_dim(down_topo)),0);

      const int deg = Omega_h::element_degree(topo,down_topo);

      auto adj = m_mesh->ask_down(topo_dim(topo),topo_dim(down_topo));
      auto f = OMEGA_H_LAMBDA (LO i) {
        if (upMarked[i]) {
          for (int j=0; j<deg; ++j) {
            // Note: this has a race condition, but it doesn't matter,
            //       since all threads would write 1
            downMarked[adj.ab2b[i*deg + j]] = 1; // I don't think this needs to consider
                                                 // ownership as it wasn't doing
                                                 // so with ghosting off
          }
        }
      };
      Kokkos::parallel_for ("OmegahGenericMesh::mark_part_entities::markDownward",m_mesh->nents(topo_dim(topo)),f);
      m_mesh->add_tag(topo_dim(down_topo),name,1,read(downMarked));
      upMarked = downMarked;

      topo = down_topo;
    }
  }
}

void OmegahGenericMesh::
loadOmegahMesh ()
{
  auto& lib = get_omegah_lib();
  m_mesh = Teuchos::RCP<Omega_h::Mesh>(new Omega_h::Mesh(&lib));

  const auto& filename = m_params->get<std::string>("Input Filename");
  Omega_h::binary::read(filename, lib.world(), m_mesh.get());

  if (m_params->get("Restart From Mesh Solution",false)) {
    const std::string sol_name = "solution";
    TEUCHOS_TEST_FOR_EXCEPTION (not m_mesh->has_tag(0,sol_name), std::runtime_error,
        "Error! 'Restart From Mesh Solution' was requested, but the mesh file does "
        "not contain a nodal '" + sol_name + "' tag.\n"
        " - mesh file: " + filename + "\n");
    m_has_restart_solution = true;
  }
  if (m_params->get("Rebalance",true)) {
    m_mesh->balance(); // re-partition to the number of ranks in world communicator
  }
  // omegah error estimation and adaptation requires ghosts
  m_mesh.get()->set_parting(Omega_h_Parting::OMEGA_H_GHOSTED);

  setCoordinates();

  // The omegah 'exo2osh' converter creates geometric model entities from node
  // and side sets that exist within the exodus file.
  // The mesh entities in the sets are then 'classified' (sets the association)
  // on those model entities.
  // 'Classification' of mesh entities to the geometric model is an alternative
  // to the generic creation of 'parts' (sets of mesh entities with a label) and
  // provides a subset of the functionality.
  // Note, 'classification' is the approach taken when having (at a minimum) a
  // topological definition of the domain is a common part of the mesh
  // generation/adaptation workflow.
  // A dimension and id uniquely defines a geometric model entity.
  readGeoModelEntitiesFromClassSets ();

  const CellTopologyData* ctd;

  TEUCHOS_TEST_FOR_EXCEPTION (
      m_mesh->family()!=Omega_h_Family::OMEGA_H_SIMPLEX and m_mesh->family()!=Omega_h_Family::OMEGA_H_HYPERCUBE,
      std::runtime_error,
      "Error! OmegahOshMesh only available for simplex/hypercube meshes.\n");

  Topo_type elem_topo;
  switch (m_mesh->dim()) {
    case 1:
      ctd = shards::getCellTopologyData<shards::Line<2>>();
      elem_topo = Topo_type::edge;
      break;
    case 2:
      if (m_mesh->family()==Omega_h_Family::OMEGA_H_SIMPLEX) {
        ctd = shards::getCellTopologyData<shards::Triangle<3>>();
        elem_topo = Topo_type::triangle;
      } else {
        ctd = shards::getCellTopologyData<shards::Quadrilateral<4>>();
        elem_topo = Topo_type::quadrilateral;
      }
      break;
    case 3:
      if (m_mesh->family()==Omega_h_Family::OMEGA_H_SIMPLEX) {
        ctd = shards::getCellTopologyData<shards::Tetrahedron<4>>();
        elem_topo = Topo_type::tetrahedron;
      } else {
        ctd = shards::getCellTopologyData<shards::Hexahedron<8>>();
        elem_topo = Topo_type::hexahedron;
      }
      break;
  }
  std::string ebName = "element_block_0";
  std::map<std::string,int> ebNameToIndex =
  {
    { ebName, 0}
  };
  this->declare_part(ebName,elem_topo);

  // Mark the side sets downward, so that their bounding entities (in particular the
  // vertices) carry the side set tag as well. This lets each side set double as a node
  // set, which is what the extruded mesh relies on to build the 'extruded_<name>' and
  // 'basal_<name>' node sets out of the basal mesh node sets.
  // The flag is stored, so that re-creating the sets after a mesh adaptation reproduces
  // the same tags.
  m_mark_side_sets_downward = true;

  auto nsNames = createNodeSets();
  std::vector<std::string> ssNames;
  if (m_mesh->dim()-1 > 0) {
    ssNames = createSideSets();
  }
  nsNames.insert(nsNames.end(),ssNames.begin(),ssNames.end());

  // Omega_h does not know what worksets are, so all elements are in one workset
  this->meshSpecs.resize(1);
  int ws_size_max = m_params->get<int>("Workset Size", -1);
  int numOwnedElems = OmegahGhost::getNumOwnedElms(*m_mesh);
  int ws_size = computeWorksetSize(ws_size_max,numOwnedElems);
  this->meshSpecs[0] = Teuchos::rcp(
      new MeshSpecsStruct(MeshType::Unstructured, *ctd, m_mesh->dim(),
                          nsNames, ssNames, ws_size, ebName,
                          ebNameToIndex));
}

void OmegahGenericMesh::
readGeoModelEntitiesFromClassSets ()
{
  const auto& parts_names = m_params->get<Teuchos::Array<std::string>>("Mark Parts",{});
  for (const auto& pn : parts_names) {
    TEUCHOS_TEST_FOR_EXCEPTION(m_mesh->class_sets.count(pn)==0, std::runtime_error,
        "Error! Part '" + pn + "' was not found in the mesh class_sets. "
        "Marked parts must exist in mesh->class_sets.\n");

    const auto& class_pairs = m_mesh->class_sets.at(pn);
    TEUCHOS_TEST_FOR_EXCEPTION(class_pairs.empty(), std::runtime_error,
        "Error! Class set '" + pn + "' is empty in the mesh file.\n");

    const bool is_node_set = pn.find("node_set")!=std::string::npos;
    const bool is_side_set = pn.find("side_set")!=std::string::npos;
    TEUCHOS_TEST_FOR_EXCEPTION(not is_node_set and not is_side_set, std::runtime_error,
        "Error! Cannot deduce whether the part '" + pn + "' is a node set or a side set.\n"
        "  Names of parts listed in 'Mark Parts' must contain either 'node_set' or 'side_set'.\n");
    TEUCHOS_TEST_FOR_EXCEPTION(is_node_set and is_side_set, std::runtime_error,
        "Error! The name of part '" + pn + "' contains both 'node_set' and 'side_set', "
        "so it is ambiguous whether it is a node set or a side set.\n");

    std::vector<GeoModelEntity> gm_ents;
    gm_ents.reserve(class_pairs.size());
    for (const auto& cp : class_pairs) {
      TEUCHOS_TEST_FOR_EXCEPTION(cp.dim<0 or cp.dim>m_mesh->dim(), std::runtime_error,
          "Error! Class set '" + pn + "' contains a geometric model entity whose dimension "
          "is not compatible with the mesh.\n"
          "  - model entity dim: " << cp.dim << "\n"
          "  - model entity id : " << cp.id << "\n"
          "  - mesh dim        : " << m_mesh->dim() << "\n");
      gm_ents.push_back({static_cast<int>(cp.dim),static_cast<int>(cp.id)});
    }

    if (is_node_set) {
      nodeSetsGeoModelEntities[pn] = gm_ents;
    } else {
      sideSetsGeoModelEntities[pn] = gm_ents;
    }
  }
}

OmegahGenericMesh::PartToGeoModelEntities
OmegahGenericMesh::setNodeSetsGeoModelEntities() const
{
  // NOTE: this routine is explicitly tailored for BOX meshes only.

  int dim = m_mesh->dim();
  PartToGeoModelEntities ns_gm_entitites;
  const int nodeDim = 0;
  const int edgeDim = 1;
  if (dim==1) {
    auto& ns0 = ns_gm_entitites["NodeSet0"];
    auto& ns1 = ns_gm_entitites["NodeSet1"];

    // Class ids are
    //  x=0 -> 0
    //  x=1 -> 2
    //vertices that are not at the endpoints of the line have class id=1
    ns0.push_back({nodeDim,0});
    ns1.push_back({nodeDim,2});
  } else if (dim==2) {
    auto& ns0 = ns_gm_entitites["NodeSet0"];
    auto& ns1 = ns_gm_entitites["NodeSet1"];
    auto& ns2 = ns_gm_entitites["NodeSet2"];
    auto& ns3 = ns_gm_entitites["NodeSet3"];
    // Class ids are
    //  x=0 -> 0, 3, and 6 (0,6 are corners, 3 is the geo model edge)
    //  x=1 -> 2, 5, and 8 (2,8 are corners, 5 is the geo model edge)
    //  y=0 -> 0, 1, and 2 (0,2 are corners, 1 is the geo model edge)
    //  y=1 -> 6, 7, and 8 (6,8 are corners, 7 is the geo model edge)
    ns0.push_back({nodeDim,0});
    ns0.push_back({edgeDim,3});
    ns0.push_back({nodeDim,6});

    ns1.push_back({nodeDim,2});
    ns1.push_back({edgeDim,5});
    ns1.push_back({nodeDim,8});

    ns2.push_back({nodeDim,0});
    ns2.push_back({edgeDim,1});
    ns2.push_back({nodeDim,2});

    ns3.push_back({nodeDim,6});
    ns3.push_back({edgeDim,7});
    ns3.push_back({nodeDim,8});
  } else {
    // TODO: implement dim=3
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::runtime_error,
      "Construction of the map from geometric model ids to node/side sets is only supported for 1d domains.\n");
  }
  return ns_gm_entitites;
}

OmegahGenericMesh::PartToGeoModelEntities
OmegahGenericMesh::setSideSetsGeoModelEntities() const
{
  // NOTE: this routine is explicitly tailored for BOX meshes only.

  int dim = m_mesh->dim();
  PartToGeoModelEntities ss_gm_entitites;
  // Class ids follow the same numbering as explained in the ns equivalent fcn,
  // with the difference that we now only care about geom model sides (vertices in 1d,
  // edges in 2d, faces in 3d)
  const int nodeDim = 0;
  const int edgeDim = 1;
  if (dim==1) {
    auto& ss0 = ss_gm_entitites["SideSet0"];
    auto& ss1 = ss_gm_entitites["SideSet1"];

    ss0.push_back({nodeDim,0});
    ss1.push_back({nodeDim,2});
  } else if (dim==2) {
    auto& ss0 = ss_gm_entitites["SideSet0"];
    auto& ss1 = ss_gm_entitites["SideSet1"];
    auto& ss2 = ss_gm_entitites["SideSet2"];
    auto& ss3 = ss_gm_entitites["SideSet3"];

    ss0.push_back({edgeDim,3});
    ss1.push_back({edgeDim,5});
    ss2.push_back({edgeDim,1});
    ss3.push_back({edgeDim,7});
  } else {
    // TODO: implement dim=3
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::runtime_error,
      "Construction of the map from geometric model ids to node/side sets is only supported for 1d domains.\n");
  }
  return ss_gm_entitites;
}

std::vector<std::string>
OmegahGenericMesh::createNodeSets()
{
  std::vector<std::string> nsNames;
  for( auto& [name, gm_ents] : nodeSetsGeoModelEntities ) {
    nsNames.push_back(name);

    Omega_h::Write<Omega_h::I8> tag (m_mesh->nents(0),0);

    for (auto ent : gm_ents) {
      auto id_tag = Omega_h::mark_by_class(m_mesh.get(),0,ent.dim,ent.id);
      auto owned = m_mesh->owned(0);

      auto f = OMEGA_H_LAMBDA(LO i) { tag[i] = (tag[i] or (id_tag[i] and owned[i])); };
      Omega_h::parallel_for(tag.size(),f);
    }
#ifdef DEBUG_OUTPUT
    std::cout << "ns " << name << " tag:";
    for (int i=0; i<tag.size(); ++i) { std::cout << " " << static_cast<int>(tag[i]); } std::cout << "\n";
#endif
    this->declare_part(name,Topo_type::vertex,tag,false);
  }
  return nsNames;
}

std::vector<std::string>
OmegahGenericMesh::createSideSets()
{
  std::vector<std::string> ssNames;
  int sideDim = m_mesh->dim()-1;
  Topo_type elem_topo = m_part_topo.at("element_block_0");
  Topo_type side_topo;
  switch (sideDim) {
    case 0: side_topo = Topo_type::vertex; break;
    case 1: side_topo = Topo_type::edge; break;
    case 2:
      switch (elem_topo) {
        case Topo_type::hexahedron: side_topo = Topo_type::quadrilateral;
        case Topo_type::tetrahedron: side_topo = Topo_type::triangle;
        default:
          // TODO: should we handle wedges? Maybe not, since so fare this method is only called for box mesh?
          throw std::runtime_error("Error! Side topology not yet implemented for box mesh.\n");
      } break;
    default:
      throw std::runtime_error("Error! Unsupported side dimension (" + std::to_string(sideDim) + ").\n");
  }

  for( auto& [name, gm_ents] : sideSetsGeoModelEntities ) {
    ssNames.push_back(name);

    Omega_h::Write<Omega_h::I8> tag (m_mesh->nents(sideDim),0);

    for (auto ent : gm_ents) {
      auto id_tag = Omega_h::mark_by_class(m_mesh.get(),sideDim,ent.dim,ent.id);
      auto owned = m_mesh->owned(sideDim);

      auto f = OMEGA_H_LAMBDA(LO i) { tag[i] = (tag[i] or (id_tag[i] and owned[i])); };
      Omega_h::parallel_for(tag.size(),f);
    }
#ifdef DEBUG_OUTPUT
    std::cout << "ss " << name << " tag:";
    for (int i=0; i<tag.size(); ++i) { std::cout << " " << static_cast<int>(tag[i]); } std::cout << "\n";
#endif
    // Mark downward (e.g., edge sides also tag their vertices), so that node-based dof managers
    // (e.g., the one used for the basal mesh of an extruded discretization) can compute masks for side sets
    this->declare_part(name,side_topo,tag,m_mark_side_sets_downward);
  }
  return ssNames;
}

void OmegahGenericMesh::setCoordinates()
{
  auto ownedCoords_d = OmegahGhost::getVtxCoordsInClosureOfOwnedElms(*m_mesh);
  m_coords_d = ownedCoords_d.view();
  m_coords_h = Kokkos::create_mirror_view(m_coords_d);
  Kokkos::deep_copy(m_coords_h,m_coords_d);
}

void OmegahGenericMesh::
buildBox (const int dim)
{
  using I8 = Omega_h::I8;

  auto nelems = m_params->get<Teuchos::Array<int>>("Number of Elements");
  auto scale  = m_params->get<Teuchos::Array<double>>("Box Scaling",Teuchos::Array<double>(dim,1.0));
  TEUCHOS_TEST_FOR_EXCEPTION (nelems.size()!=dim, std::logic_error,
      "Input array for 'Number of Elements' has the wrong dimension.\n"
      "  - Expected length: " << dim << "\n"
      "  - Input length   : " << nelems.size() << "\n");
  TEUCHOS_TEST_FOR_EXCEPTION (scale.size()!=dim, std::logic_error,
      "Input array for 'Box Scaling' has the wrong dimension.\n"
      "  - Expected length: " << dim << "\n"
      "  - Input length   : " << scale.size() << "\n");

  std::string topo_str = "Simplex";
  if (m_params->isParameter("Topology Type")) {
    topo_str = m_params->get<std::string>("Topology Type");
  }

  TEUCHOS_TEST_FOR_EXCEPTION (topo_str!="Simplex" and topo_str!="Hypercube", std::runtime_error,
      "Error! Invalid topology type '" << topo_str << "'\n"
      "   Valid choices: Simplex, Hypercube\n");

  TEUCHOS_TEST_FOR_EXCEPTION (topo_str=="Hypercube", std::runtime_error,
      "Error! Hypercube box meshes not yet supported.\n");

  int nelemx = 0;
  int nelemy = 0;
  int nelemz = 0;

  double scalex = 1.0;
  double scaley = 1.0;
  double scalez = 1.0;

  nelemx = nelems[0];
  scalex = scale[0];
  if (dim>1) {
    nelemy = nelems[1];
    scaley = scale[1];
    if (dim>2) {
      nelemz = nelems[2];
      scalez = scale[2];
    }
  }

  // Create the omegah mesh obj
  Topo_type elem_topo;
  if (topo_str=="Simplex") {
    m_mesh = Teuchos::rcp(new Omega_h::Mesh(Omega_h::build_box(get_omegah_lib().world(),OMEGA_H_SIMPLEX,
                                            scalex,scaley,scalez,nelemx,nelemy,nelemz)));
    elem_topo = dim==3 ? Topo_type::tetrahedron
                       : dim==2 ? Topo_type::triangle : Topo_type::edge;
  } else {
    m_mesh = Teuchos::rcp(new Omega_h::Mesh(Omega_h::build_box(get_omegah_lib().world(),OMEGA_H_HYPERCUBE,
                                            scalex,scaley,scalez,nelemx,nelemy,nelemz)));

    elem_topo = dim==3 ? Topo_type::hexahedron
                       : dim==2 ? Topo_type::quadrilateral : Topo_type::edge;
  }
  // omegah error estimation and adaptation requires ghosts
  m_mesh.get()->set_parting(Omega_h_Parting::OMEGA_H_GHOSTED);
#ifdef DEBUG_OUTPUT
  // This chunk prints ALL mesh entities, along with their geometric classification and centroids
  std::stringstream ss;
  const int mdim = m_mesh->dim();
  if(m_mesh()->comm()->rank() == 0) {
    ss << "## global mesh debug info ##\n";
  }
  for (int idim=0; idim<=mdim; ++idim) {
    auto n = m_mesh()->nglobal_ents(idim);
    if(m_mesh()->comm()->rank() == 0) {
      ss << "nglobal_ents(" << idim << ") " << n << "\n";
    }
  }
  ss << "## rank " << m_mesh()->comm()->rank() << " mesh debug info ##\n";
  auto coords = m_mesh->coords();
  Omega_h::Reals centroids;
  Omega_h::TagSet tags;
  Omega_h::get_all_dim_tags(m_mesh.get(),0,&tags);
  for (int idim=0; idim<=mdim; ++idim) {
    ss << "DIM=" << idim << "\n";
    for (auto n : tags[idim]) {
      auto tag = m_mesh->get_tagbase(idim,n);
      auto ids = tag->class_ids();
      ss << "tag=" << n << ", ids:";
      for (int i=0;i<ids.size(); ++i) {
        ss << " " << ids[i];
      } ss << "\n";
    }
    auto owned_h = hostRead(m_mesh->owned(idim));
    auto class_id = m_mesh->get_tag<Omega_h::ClassId>(idim,"class_id");
    auto class_dim = m_mesh->get_tag<Omega_h::Byte>(idim,"class_dim");
    auto gids = m_mesh->globals(idim);
    ss << "  gids size: " << gids.size() << "\n";
    ss << "  class_id size: " << class_id->array().size() << "\n";
    ss << "  class_dim size: " << class_dim->array().size() << "\n";
    ss << "  owned size: " << owned_h.size() << "\n";
    for (int i=0; i<gids.size(); ++i) {
      ss << "i=" << i
                << ", gid=" << gids[i]
                << ", class_id=" << class_id->array()[i]
                << ", class_dim=" << static_cast<int>(class_dim->array()[i])
                << ", owned= " << static_cast<int>(owned_h[i]);
      if (idim==0) {
        centroids = coords;
      } else {
        centroids = Omega_h::average_field(m_mesh.get(), idim, Omega_h::LOs(m_mesh->nents(idim), 0, 1),mdim,coords);
      }
      ss << ", centroids=[" << centroids[mdim*i];
      for (int k=1; k<mdim; ++k) {
        ss << " " << centroids[mdim*i+k];
      }
      ss << "]\n";
    }
  }
  for(int rank=0; rank<m_mesh->comm()->size(); rank++) {
    if(rank==m_mesh()->comm()->rank())
      std::cerr << ss.str();
    m_mesh->comm()->barrier();
  }
#endif
  setCoordinates();

  // Create the mesh specs
  std::string ebName = "element_block_0";
  std::map<std::string,int> ebNameToIndex =
  {
    { ebName, 0}
  };
  this->declare_part(ebName,elem_topo);

  nodeSetsGeoModelEntities = setNodeSetsGeoModelEntities();
  sideSetsGeoModelEntities = setSideSetsGeoModelEntities();
  m_mark_side_sets_downward = true; // want to mark vertices in side sets
  auto nsNames = createNodeSets();
  std::vector<std::string> ssNames;
  if (dim-1 > 0) {
    ssNames = createSideSets();
  }

  // Omega_h does not know what worksets are, so all elements are in one workset
  const CellTopologyData* ctd;

  switch (dim) {
    case 1: ctd = shards::getCellTopologyData<shards::Line<2>>();         break;
    case 2: ctd = shards::getCellTopologyData<shards::Triangle<3>>();     break;
    case 3: ctd = shards::getCellTopologyData<shards::Tetrahedron<4>>();  break;
  }

  this->meshSpecs.resize(1);
  int ws_size_max = m_params->get<int>("Workset Size", -1);
  int numOwnedElems = OmegahGhost::getNumOwnedElms(*m_mesh);
  int ws_size = computeWorksetSize(ws_size_max,numOwnedElems);
  this->meshSpecs[0] = Teuchos::rcp(
      new MeshSpecsStruct(MeshType::Structured, *ctd, dim,
                          nsNames, ssNames, ws_size, ebName,
                          ebNameToIndex));
}


template<typename CoordView1d, typename CoordView2d>
void copyCoordsToViews(CoordView1d coords_d, const int mdim, const int num_ents,
    CoordView2d x, CoordView2d y, CoordView2d z) {
  using exec_space = PHX::ExecutionSpace;
  auto copy_coords = KOKKOS_LAMBDA(int i) {
    x(i,0) = coords_d(mdim*i);
    if (mdim>1) {
      y(i,0) = coords_d(mdim*i+1);
      if (mdim>2) {
        z(i,0) = coords_d(mdim*i+2);
      }
    }
  };
  Kokkos::parallel_for(Kokkos::RangePolicy<exec_space>(0,num_ents),copy_coords);
}

void OmegahGenericMesh::
loadRequiredInputFields (const Teuchos::RCP<const Teuchos_Comm>& comm,
                         Teuchos::ParameterList& req_fields_info)
{
  auto out = Teuchos::fancyOStream(Teuchos::rcpFromRef(std::cout));
  out->setProcRankAndSize(comm->getRank(), comm->getSize());
  out->setOutputToRootOnly(0);

  *out << "[OmegahGenericMesh] Processing field requirements...\n";

  m_comm = comm;

  int num_fields = req_fields_info.get<int>("Number Of Fields",0);

  // Check for early return
  if (num_fields==0) {
    *out << "[OmegahGenericMesh] Processing field requirements...done! (no requirements)\n";
    return;
  }

  // Get owned-only nodes/elems global ids.
  // Using ALL nodes (including ghost copies on multiple ranks) would create a Tpetra Map
  // with duplicate GIDs across ranks, which has undefined behavior. We must use owned-only.
  auto node_gids_h = OmegahGhost::getOwnedEntityGids(*m_mesh, 0);
  auto elem_gids_h = OmegahGhost::getOwnedEntityGids(*m_mesh, m_mesh->dim());

  // NOTE: the reinterpret_cast is safe, since both Albany and Omegah use 64bit int for Global ids
  Teuchos::ArrayView<const GO> node_gids_av(reinterpret_cast<const GO*>(node_gids_h.data()),node_gids_h.size());
  Teuchos::ArrayView<const GO> elem_gids_av(reinterpret_cast<const GO*>(elem_gids_h.data()),elem_gids_h.size());

  auto nodes_vs = createVectorSpace(comm,node_gids_av);
  auto elems_vs = createVectorSpace(comm,elem_gids_av);

  // Check whether we need the serial map or not. The only scenario where we DO need it is if we are
  // loading a field from an ASCII file. So let's check the fields info to see if that's the case.
  bool node_field_ascii_loads = false;
  bool elem_field_ascii_loads = false;
  std::string fname, fusage, ftype, forigin;
  for (int ifield=0; ifield<num_fields; ++ifield) {
    std::stringstream ss;
    ss << "Field " << ifield;
    auto& fparams = req_fields_info.sublist(ss.str());

    fusage = fparams.get<std::string>("Field Usage", "Input");
    ftype  = fparams.get<std::string>("Field Type","INVALID");
    if (fusage == "Input" || fusage == "Input-Output") {
      forigin = fparams.get<std::string>("Field Origin","INVALID");
      if (forigin=="File" && fparams.isParameter("File Name")) {
        if (ftype.find("Node")!=std::string::npos) {
          node_field_ascii_loads = true;
        } else if (ftype.find("Elem")!=std::string::npos) {
          elem_field_ascii_loads = true;
        }
      }
    }
  }

  // NOTE: the serial vs cannot be created linearly, with GIDs from 0 to numGlobalNodes/Elems, since
  //       this may be a boundary mesh, and the GIDs may not start from 0, nor be contiguous.
  //       Therefore, we must create a root vs. Moreover, we need the GIDs sorted (so that, regardless
  //       of the GID, we read the serial input files in the correct order), and we can't sort them
  //       once the vs is created.

  auto serial_nodes_vs = nodes_vs;
  auto serial_elems_vs = elems_vs;
  if (node_field_ascii_loads) {
    Teuchos::Array<GO> all_node_gids;
    gatherV(comm,node_gids_av,all_node_gids,0);
    std::sort(all_node_gids.begin(),all_node_gids.end());
    auto it = std::unique(all_node_gids.begin(),all_node_gids.end());
    all_node_gids.erase(it,all_node_gids.end());
    serial_nodes_vs = createVectorSpace(comm,all_node_gids);
  }
  if (elem_field_ascii_loads) {
    Teuchos::Array<GO> all_elem_gids;
    gatherV(comm,elem_gids_av,all_elem_gids,0);
    std::sort(all_elem_gids.begin(),all_elem_gids.end());
    serial_elems_vs = createVectorSpace(comm,all_elem_gids);
  }

  // Creating the combine and scatter manager object (to transfer from serial to parallel vectors)
  auto cas_manager_node = createCombineAndScatterManager(serial_nodes_vs,nodes_vs);
  auto cas_manager_elem = createCombineAndScatterManager(serial_elems_vs,elems_vs);

  std::string valid_ftype_r = "(Node|Elem) (Layered) (Scalar|Vector)|(Node|Elem) (Scalar|Vector)";
  std::string valid_fusage_r = R"(Input(-Output)?|Output|Unused)";

  std::regex nodal_r("Node");
  std::regex scalar_r("Scalar");
  std::regex layered_r("Layered");
  std::regex input_r("Input");
  for (int ifield=0; ifield<num_fields; ++ifield) {
    std::stringstream ss;
    ss << "Field " << ifield;
    Teuchos::ParameterList& fparams = req_fields_info.sublist(ss.str());

    // First, get the name and usage of the field, and check if it's used
    if (fparams.isParameter("State Name")) {
      fname = fparams.get<std::string>("State Name");
    } else {
      fname = fparams.get<std::string>("Field Name");
    }

    fusage = fparams.get<std::string>("Field Usage", "Input");
    TEUCHOS_TEST_FOR_EXCEPTION (not std::regex_search(fusage,std::regex(valid_fusage_r)),
        Teuchos::Exceptions::InvalidParameterValue,
        "Error! Invalid field usage format.\n"
        " - field name: " << fname << "\n"
        " - field usage: " << fusage << "\n"
        " - valid usage regex: " << valid_fusage_r << "\n");

    if (fusage == "Unused") {
      *out << "  - Skipping field '" << fname << "' since it's listed as unused.\n";
      continue;
    }

    // The field is used somehow. Check that it is present in the mesh
    ftype = fparams.get<std::string>("Field Type","INVALID");

    TEUCHOS_TEST_FOR_EXCEPTION (not std::regex_search(ftype,std::regex(valid_ftype_r)),
        Teuchos::Exceptions::InvalidParameterValue,
        "Error! Invalid field type format.\n"
        " - field name: " << fname << "\n"
        " - field type: " << ftype << "\n"
        " - valid type regex: " << valid_ftype_r << "\n");

    // Check if it's an output file (nothing to be done then). If not, check that the usage is a valid string
    if (fusage == "Output") {
      *out << "  - Skipping field '" << fname << "' since it's listed as output. Make sure there's an evaluator set to save it!\n";
      continue;
    } else {
      TEUCHOS_TEST_FOR_EXCEPTION (fusage!="Input" && fusage!="Input-Output",
          Teuchos::Exceptions::InvalidParameter,
          "Error! 'Field Usage' for field '" << fname << "' must be one of 'Input', 'Output', 'Input-Output' or 'Unused'.\n");
    }

    // Ok, it's an input (or input-output) field. How it gets its values after a mesh adaptation
    // (see getFieldsRemappedFromReference), and where it comes from
    setAdaptTransfer (fname, fparams);
    forigin = fparams.get<std::string>("Field Origin","INVALID");

    // Time-dependent fields get their values at the first evaluation (TimeDependentInputManager, built below)
    if (TimeDependentInputManager::isTimeDependent(fparams)) {
      *out << "  - Skipping field '" << fname << "' since it depends on time (its values are set at the first evaluation).\n";
      continue;
    }

    if (forigin=="Mesh") {
      const int ent_dim = std::regex_search(ftype,nodal_r) ? 0 : m_mesh->dim();
      TEUCHOS_TEST_FOR_EXCEPTION (not m_mesh->has_tag(ent_dim,fname), std::runtime_error,
          "Error! Field '" << fname << "' has 'Field Origin: Mesh', but no such tag "
          "exists in the mesh.\n"
          " - field name: " << fname << "\n"
          " - field type: " << ftype << "\n"
          " - entity dim: " << ent_dim << "\n");
      *out << "  - Skipping field '" << fname << "' since it's listed as present in the mesh.\n";
      continue;
    } else {
      TEUCHOS_TEST_FOR_EXCEPTION (forigin!="File",
          Teuchos::Exceptions::InvalidParameter,
          "Error! 'Field Origin' for field '" << fname << "' must be one of 'File' or 'Mesh'.\n");
    }

    // The field is not already present (with updated values) in the mesh, and must be loaded/computed filled here.

    // Detect load type
    bool load_ascii = fparams.isParameter("File Name");
    bool load_math_expr = fparams.isParameter("Field Expression");
    bool load_value = fparams.isParameter("Field Value") || fparams.isParameter("Random Value");
    TEUCHOS_TEST_FOR_EXCEPTION ( load_ascii && load_value, std::logic_error,
        "Error! You cannot specify both 'File Name' and 'Field Value' (or 'Random Value') for loading a field.\n");
    TEUCHOS_TEST_FOR_EXCEPTION ( load_ascii && load_math_expr, std::logic_error,
        "Error! You cannot specify both 'File Name' and 'Field Expression' for loading a field.\n");
    TEUCHOS_TEST_FOR_EXCEPTION ( load_math_expr && load_value, std::logic_error,
        "Error! You cannot specify both 'Field Expression' and 'Field Value' (or 'Random Value') for loading a field.\n");

    // Depending on the input field type, we need to use different pointers/importers/vectors
    bool nodal = std::regex_search(ftype,nodal_r);
    bool scalar = std::regex_search(ftype,scalar_r);
    bool layered = std::regex_search(ftype,layered_r);

    auto cas_manager = nodal ? cas_manager_node : cas_manager_elem;
    auto serial_vs = cas_manager->getOwnedVectorSpace();
    auto vs = cas_manager->getOverlappedVectorSpace();  // It is not overlapped, it is just distributed.

    std::vector<double> dummy;
    auto& norm_layers_coords = layered ? m_field_accessor->getMeshVectorStates()[fname + "_NLC"] : dummy;
    Teuchos::RCP<Thyra_MultiVector> field_mv;
    if (load_ascii) {
      field_mv = loadField (fname, fparams, *cas_manager, comm, nodal, scalar, layered, out, norm_layers_coords);
    } else if (load_value) {
      field_mv = fillField (fname, fparams, vs, nodal, scalar, layered, out, norm_layers_coords);
    } else if (load_math_expr) {
      TEUCHOS_TEST_FOR_EXCEPTION(!nodal, std::logic_error, "Error! Only nodal fields can be computed from a mathematical expression.\n");
      TEUCHOS_TEST_FOR_EXCEPTION(layered, std::logic_error, "Error! Layered fields cannot be computed from a mathematical expression.\n");

      using exec_space = PHX::ExecutionSpace;
      using view_type = Kokkos::View<double**,DeviceView1d<double>::memory_space>;

      int num_ents = getLocalSubdim(vs);
      view_type x("x",num_ents,1);
      view_type y,z;
      int mdim = m_mesh->dim();
      if (mdim>1) {
        y = view_type ("y",num_ents,1);
        if (mdim>2) {
          z = view_type ("z",num_ents,1);
        }
      }

      // vs is built from the owned vertices (getOwnedEntityGids), while m_coords_d holds the
      // vertices in the closure of the owned elements, in a different order on multiple ranks:
      // use the coordinates of the owned vertices, in the same order as vs.
      auto owned_coords = OmegahGhost::getOwnedVtxCoords(*m_mesh);
      TEUCHOS_TEST_FOR_EXCEPTION (owned_coords.size()!=mdim*num_ents, std::logic_error,
          "Error! Unexpected number of owned vertex coordinates.\n");
      copyCoordsToViews(owned_coords.view(), mdim, num_ents, x, y, z);

      field_mv = computeField (fname, fparams, x, y, z, vs, nodal, scalar, layered, out);
    } else {
      TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
          "Error! No means were specified for loading field '" + fname + "'.\n");
    }

    setInputFieldOnMesh (fname, nodal ? 0 : m_mesh->dim(), field_mv.getConst());
  }

  // Some of these fields may change in time
  addTimeDependentInputs(comm,req_fields_info);

#ifndef ALBANY_STK_SEARCH
  TEUCHOS_TEST_FOR_EXCEPTION (isAdaptive() and not m_remapped_from_reference.empty(), std::logic_error,
      "Error! With mesh adaptation, these input fields are remapped from the reference mesh (the mesh\n"
      "  before any adaptation): " << util::join(m_remapped_from_reference,", ") << ".\n"
      "  This needs Albany built with STK search (Trilinos_ENABLE_STKSearch=ON). Static inputs can be\n"
      "  interpolated from the previous mesh instead, with 'Transfer On Adaptation: Interpolate From\n"
      "  Previous' in their sublist; time-dependent inputs can't.\n");
#endif

  *out << "[OmegahGenericMesh] Processing field requirements...done!\n";
}

bool OmegahGenericMesh::
isAdaptive () const
{
  // NOTE: for an extruded mesh, m_params is the basal mesh's sublist, which holds its
  //       'Mesh Adaptivity' (see getAdaptParams in Albany_DiscretizationUtils).
  if (not m_params->isSublist("Mesh Adaptivity")) {
    return false;
  }
  const auto& adapt_params = m_params->sublist("Mesh Adaptivity");
  return adapt_params.isType<std::string>("Type") and adapt_params.get<std::string>("Type")!="None";
}

void OmegahGenericMesh::
setAdaptTransfer (const std::string& fname, const Teuchos::ParameterList& fparams)
{
  const bool td = TimeDependentInputManager::isTimeDependent(fparams);
  const std::string usage = fparams.isParameter("Field Usage") ? fparams.get<std::string>("Field Usage") : "Input";
  const std::string ftype = fparams.isParameter("Field Type") ? fparams.get<std::string>("Field Type") : "INVALID";
  const bool nodal = ftype.find("Node")==0;
  const bool given = fparams.isParameter("Transfer On Adaptation");

  // Inputs keep the data on the reference mesh; the run changes Input-Output fields
  std::string transfer = (td or usage=="Input") ? "Remap From Reference" : "Interpolate From Previous";
  if (given) {
    transfer = fparams.get<std::string>("Transfer On Adaptation");
  }
  TEUCHOS_TEST_FOR_EXCEPTION (transfer!="Remap From Reference" and transfer!="Interpolate From Previous",
      Teuchos::Exceptions::InvalidParameterValue,
      "Error! Invalid 'Transfer On Adaptation' for field '" << fname << "': " << transfer << ".\n"
      "  Valid values: Remap From Reference, Interpolate From Previous.\n");
  TEUCHOS_TEST_FOR_EXCEPTION (td and transfer!="Remap From Reference", Teuchos::Exceptions::InvalidParameterValue,
      "Error! Field '" << fname << "' depends on time, so after a mesh adaptation it must be remapped\n"
      "  from the reference mesh, where its data are ('Transfer On Adaptation: Remap From Reference').\n");
  TEUCHOS_TEST_FOR_EXCEPTION (given and transfer=="Remap From Reference" and not nodal,
      Teuchos::Exceptions::InvalidParameterValue,
      "Error! Field '" << fname << "' has type '" << ftype << "', but only nodal fields can be remapped\n"
      "  from the reference mesh ('Transfer On Adaptation: Remap From Reference').\n");

  // A field listed again (e.g., for another side of the same mesh) takes the last choice
  if (transfer=="Remap From Reference" and nodal) {
    m_remapped_from_reference.insert(fname);
  } else {
    m_remapped_from_reference.erase(fname);
  }
}

Teuchos::RCP<const Thyra_VectorSpace> OmegahGenericMesh::
ownedNodesSpace () const
{
  auto node_gids_h = OmegahGhost::getOwnedEntityGids(*m_mesh, 0);
  // NOTE: the reinterpret_cast is safe, since both Albany and Omegah use 64bit int for Global ids
  Teuchos::ArrayView<const GO> node_gids_av(reinterpret_cast<const GO*>(node_gids_h.data()),node_gids_h.size());
  return createVectorSpace(m_comm,node_gids_av);
}

void OmegahGenericMesh::
captureReference ()
{
  if (Teuchos::nonnull(m_reference) or m_remapped_from_reference.empty()) {
    return;
  }

  // Only fields stored in the mesh's tags are transferred or refilled
  const auto stored = m_field_accessor->get_nodal_field_names();
  for (auto it=m_remapped_from_reference.begin(); it!=m_remapped_from_reference.end(); ) {
    if (std::find(stored.begin(),stored.end(),*it)==stored.end()) {
      it = m_remapped_from_reference.erase(it);
    } else {
      ++it;
    }
  }
  if (m_remapped_from_reference.empty()) {
    return;
  }

#ifdef ALBANY_STK_SEARCH
  m_reference = Teuchos::rcp(new Reference());
  m_reference->geometry = omegahRemapSource(*m_mesh);
  m_reference->nodes_vs = ownedNodesSpace();

  // The time-dependent fields keep their own data on the reference mesh
  for (const auto& name : m_remapped_from_reference) {
    if (Teuchos::nonnull(m_td_inputs) and m_td_inputs->hasField(name)) {
      continue;
    }
    m_reference->static_fields[name] = m_field_accessor->getFieldOnMesh(name,0,m_reference->nodes_vs);
  }
#else
  // loadRequiredInputFields checked this already
  TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
      "Error! Remapping input fields from the reference mesh needs Albany built with STK search.\n");
#endif
}

void OmegahGenericMesh::
remapFieldsFromReference ()
{
  if (m_reference.is_null()) {
    return;
  }

#ifdef ALBANY_STK_SEARCH
  auto out = Teuchos::fancyOStream(Teuchos::rcpFromRef(std::cout));
  out->setProcRankAndSize(m_comm->getRank(), m_comm->getSize());
  out->setOutputToRootOnly(0);

  // The fields that take their data from the reference mesh: the static inputs, and the time
  // series read on the simulation mesh. (Expressions are evaluated on the new nodes, and the time
  // series read on a file's own mesh are remapped from that mesh.)
  const bool uses_reference = not m_reference->static_fields.empty() or
                              (Teuchos::nonnull(m_td_inputs) and m_td_inputs->hasSeriesOnSimulationMesh());

  // The interpolation weights of the current owned vertices in the reference mesh. A vertex
  // outside the reference mesh gets the values of the closest point of the mesh.
  const auto mpi_comm = getMpiCommFromTeuchosComm(m_comm);
  remap::RemapWeights w;
  Teuchos::RCP<const FieldRemapper> R;
  if (uses_reference) {
    const auto targets = omegahRemapTargets(*m_mesh);
    w = remap::buildP1Weights(m_reference->geometry,targets,remap::RemapOptions(),mpi_comm);
    const auto nodes_vs = ownedNodesSpace();
    R = Teuchos::rcp(new CrsFieldRemapper(m_reference->nodes_vs,nodes_vs,w.num_cols_per_row,
                                          w.row_gids,w.col_gids,w.vals));

    const auto counts = remap::countStatus(w,mpi_comm);
    if (counts.outside>0) {
      *out << "[OmegahGenericMesh] WARNING! " << counts.outside << " vertices of the adapted mesh are outside the\n"
           << "  reference mesh: their input fields take the values of the closest point of the reference mesh.\n";
    }

    // Static fields: their values on the reference mesh, interpolated
    for (const auto& [name, ref_values] : m_reference->static_fields) {
      auto values = Thyra::createMembers(nodes_vs,ref_values->domain()->dim());
      R->remap(*ref_values,*values);
      setInputFieldOnMesh(name,0,values);
    }
  }

  // Time-dependent fields: from now on the time series interpolate their snapshots onto the new
  // nodes (with R, or with new weights from a file's mesh), and all the fields are evaluated
  // again on the new nodes, at the time of their last update
  if (Teuchos::nonnull(m_td_inputs)) {
    m_td_inputs->meshChanged(R);
    if (m_td_inputs->lastTime().has_value()) {
      m_td_inputs->update(*m_td_inputs->lastTime());
    }
  }

  // Resolution check: the data have the reference mesh's resolution, even where the current mesh
  // is finer. Compare the size of the reference element containing each vertex with the mean
  // length of the edges at the vertex.
  const auto& adapt_params = m_params->sublist("Mesh Adaptivity");
  const bool warn = uses_reference and
                    (adapt_params.isType<bool>("Warn If Finer Than Reference")
                     ? adapt_params.get<bool>("Warn If Finer Than Reference") : true);
  const double max_ratio_allowed = adapt_params.isType<double>("Finer Than Reference Ratio")
                                 ? adapt_params.get<double>("Finer Than Reference Ratio") : 2.0;
  if (warn) {
    auto v2e = m_mesh->ask_up(Omega_h::VERT,Omega_h::EDGE);
    Omega_h::HostRead<Omega_h::LO> a2ab (v2e.a2ab);
    Omega_h::HostRead<Omega_h::LO> ab2b (v2e.ab2b);
    Omega_h::HostRead<Omega_h::Real> lengths (Omega_h::measure_edges_real(m_mesh.get()));
    Omega_h::HostRead<Omega_h::LO> owned (Omega_h::collect_marked(m_mesh->owned(Omega_h::VERT)));
    long long num_finer = 0;
    double max_ratio = 0;
    for (int i=0; i<owned.size(); ++i) {
      const int v = owned[i];
      double sum = 0;
      for (int j=a2ab[v]; j<a2ab[v+1]; ++j) {
        sum += lengths[ab2b[j]];
      }
      const int num_edges = a2ab[v+1]-a2ab[v];
      if (num_edges==0 or sum<=0) {
        continue;
      }
      const double ratio = w.h_source[i] / (sum/num_edges);
      max_ratio = std::max(max_ratio,ratio);
      if (ratio>max_ratio_allowed) {
        ++num_finer;
      }
    }
    long long num_owned = owned.size(), num_finer_global = 0, num_global = 0;
    double max_ratio_global = 0;
    Teuchos::reduceAll(*m_comm,Teuchos::REDUCE_SUM,num_finer,Teuchos::outArg(num_finer_global));
    Teuchos::reduceAll(*m_comm,Teuchos::REDUCE_SUM,num_owned,Teuchos::outArg(num_global));
    Teuchos::reduceAll(*m_comm,Teuchos::REDUCE_MAX,max_ratio,Teuchos::outArg(max_ratio_global));
    if (num_finer_global>0) {
      *out << "[OmegahGenericMesh] WARNING! At " << num_finer_global << " of the " << num_global
           << " vertices (" << 100.0*num_finer_global/num_global << "%), the adapted mesh is more than\n"
           << "  " << max_ratio_allowed << " times finer than the reference mesh (largest ratio: " << max_ratio_global << "):\n"
           << "  there, the input fields remapped from the reference mesh have its coarser resolution.\n"
           << "  ('Finer Than Reference Ratio' sets the ratio, 'Warn If Finer Than Reference: false' turns this off.)\n";
    }
  }
#endif
}

void OmegahGenericMesh::
setInputFieldOnMesh (const std::string& fname,
                     const int ent_dim,
                     const Teuchos::RCP<const Thyra_MultiVector>& field_mv)
{
  m_field_accessor->setFieldOnMesh (fname, ent_dim, field_mv);

  // Sync owned entity data to ghost copies so that subsequent operations
  // (e.g., transferNodeStatesToElemStates) can safely read ghost node values.
  // This is necessary because setFieldOnMesh only writes owned entity data.
  // NOTE: go through the accessor, so that the tag keeps sharing the accessor's array,
  //       and a later setFieldOnMesh (e.g., for time-dependent inputs) reaches the mesh.
  m_field_accessor->syncTag(fname);
}

void OmegahGenericMesh::
addTimeDependentInputs (const Teuchos::RCP<const Teuchos_Comm>& comm,
                        const Teuchos::ParameterList& req_fields_info)
{
  if (not TimeDependentInputManager::hasTimeDependentFields(req_fields_info)) {
    return;
  }

  if (m_td_inputs.is_null()) {
    using coords_view_t = TimeDependentInputManager::coords_view_t;

    // Same nodes and coordinates used by loadRequiredInputFields for expressions: the owned
    // vertices. They are queried at each update, since the mesh may have been adapted.
    TimeDependentInputManager::MeshAccess access;
    access.get_nodes = [this,comm](coords_view_t& x, coords_view_t& y, coords_view_t& z) {
      auto node_gids_h = OmegahGhost::getOwnedEntityGids(*m_mesh, 0);
      // NOTE: the reinterpret_cast is safe, since both Albany and Omegah use 64bit int for Global ids
      Teuchos::ArrayView<const GO> node_gids_av(reinterpret_cast<const GO*>(node_gids_h.data()),node_gids_h.size());
      auto vs = createVectorSpace(comm,node_gids_av);

      const int num_ents = getLocalSubdim(vs);
      const int mdim = m_mesh->dim();
      x = coords_view_t("x",num_ents,1);
      y = mdim>1 ? coords_view_t("y",num_ents,1) : coords_view_t();
      z = mdim>2 ? coords_view_t("z",num_ents,1) : coords_view_t();
      auto owned_coords = OmegahGhost::getOwnedVtxCoords(*m_mesh);
      TEUCHOS_TEST_FOR_EXCEPTION (owned_coords.size()!=mdim*num_ents, std::logic_error,
          "Error! Unexpected number of owned vertex coordinates.\n");
      copyCoordsToViews(owned_coords.view(), mdim, num_ents, x, y, z);
      return Teuchos::RCP<const Thyra_VectorSpace>(vs);
    };
    access.store_nodal_field = [this](const std::string& name, const Teuchos::RCP<const Thyra_MultiVector>& values) {
      setInputFieldOnMesh (name, 0, values);
    };
    access.comm = comm;
    access.mesh_dim = m_mesh->dim();

    // The snapshots of a time series are scattered once onto the owned vertices of the mesh
    // (or remapped from the file's own mesh, with 'Source Mesh: File'). After an adaptation,
    // they are interpolated from this (reference) mesh (or from the file's mesh), which needs
    // STK search.
#ifdef ALBANY_STK_SEARCH
    access.supports_time_series = true;
#else
    access.supports_time_series = not isAdaptive();
    access.no_time_series_reason =
        "mesh adaptation is on ('Mesh Adaptivity' with a 'Type' other than 'None'), and\n"
        "  remapping the stored snapshots onto the adapted mesh needs Albany built with STK search\n"
        "  (Trilinos_ENABLE_STKSearch=ON).";
#endif
    m_td_inputs = Teuchos::rcp(new TimeDependentInputManager(access));
  }

  m_td_inputs->addFields(req_fields_info);

  auto out = Teuchos::fancyOStream(Teuchos::rcpFromRef(std::cout));
  out->setProcRankAndSize(comm->getRank(), comm->getSize());
  out->setOutputToRootOnly(0);
  *out << "[OmegahGenericMesh] Time-dependent input fields: " << util::join(m_td_inputs->names(),", ") << "\n";
}

} // namespace Albany
