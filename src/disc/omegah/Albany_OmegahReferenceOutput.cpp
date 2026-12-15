//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_OmegahReferenceOutput.hpp"

#include "Albany_config.h"
#include "Albany_CombineAndScatterManager.hpp"
#include "Albany_CommUtils.hpp"
#include "Albany_CrsFieldRemapper.hpp"
#include "Albany_Gather.hpp"
#include "Albany_OmegahRemapGeometry.hpp"
#include "Albany_ThyraUtils.hpp"
#include "OmegahGhost.hpp"
#ifdef ALBANY_EXODUS
#include "Albany_ExodusNodalIO.hpp"
#endif

#include <Omega_h_map.hpp>
#include <Omega_h_tag.hpp>

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_ParameterListExceptions.hpp>
#include <Teuchos_TestForException.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <iostream>
#include <set>
#include <stdexcept>

namespace Albany {

namespace {

// The space of the owned vertices of a mesh, in the order of their positions in the mesh
// (as OmegahGhost::getOwnedEntityGids, and Albany's owned node space)
Teuchos::RCP<const Thyra_VectorSpace>
ownedVerticesSpace (const Omega_h::Mesh& mesh, const Teuchos::RCP<const Teuchos_Comm>& comm)
{
  auto gids = OmegahGhost::getOwnedEntityGids(mesh,0);
  // NOTE: the reinterpret_cast is safe, since both Albany and Omegah use 64bit int for Global ids
  Teuchos::ArrayView<const GO> gids_av(reinterpret_cast<const GO*>(gids.data()),gids.size());
  return createVectorSpace(comm,gids_av);
}

// Run f on rank 0. If it throws there, throw on every rank, with the same message.
void onRoot (const Teuchos_Comm& comm, const std::function<void()>& f)
{
  int failed = 0;
  std::string msg;
  if (comm.getRank()==0) {
    try {
      f();
    } catch (const std::exception& e) {
      failed = 1;
      msg = e.what();
    }
  }
  Teuchos::broadcast(comm,0,&failed);
  if (failed) {
    int size = msg.size();
    Teuchos::broadcast(comm,0,&size);
    msg.resize(size);
    if (size>0) {
      Teuchos::broadcast(comm,0,size,&msg[0]);
    }
    throw std::runtime_error(msg);
  }
}

// The names of the components of a field in an Exodus file: name for a scalar, name_x, name_y,
// name_z for up to 3 components (as STK writes vectors), name_1, name_2, ... otherwise
std::vector<std::string> componentNames (const std::string& name, const int ncomps)
{
  if (ncomps==1) {
    return {name};
  }
  std::vector<std::string> names;
  for (int c=0; c<ncomps; ++c) {
    names.push_back(name + (ncomps<=3 ? std::string("_") + "xyz"[c] : "_" + std::to_string(c+1)));
  }
  return names;
}

} // anonymous namespace

OmegahReferenceOutput::
OmegahReferenceOutput (const Teuchos::ParameterList& params,
                       const Teuchos::RCP<Omega_h::Mesh>& mesh,
                       const Teuchos::RCP<const Teuchos_Comm>& comm,
                       const bool adaptive)
 : m_mesh (mesh)
 , m_comm (comm)
{
  TEUCHOS_TEST_FOR_EXCEPTION (mesh.is_null() or comm.is_null(), std::invalid_argument,
      "Error! OmegahReferenceOutput needs a valid mesh and comm.\n");

  // Check the parameter names: misspelled options would be silently ignored otherwise
  const std::vector<std::string> valid = {"File Name", "Fields", "Format", "Write Interval"};
  for (auto it=params.begin(); it!=params.end(); ++it) {
    const auto& key = params.name(it);
    TEUCHOS_TEST_FOR_EXCEPTION (std::find(valid.begin(),valid.end(),key)==valid.end(),
        Teuchos::Exceptions::InvalidParameterName,
        "Error! Invalid parameter '" << key << "' in 'Reference Mesh Output'.\n"
        "  Valid parameters: File Name, Fields, Format, Write Interval.\n");
  }

  TEUCHOS_TEST_FOR_EXCEPTION (not params.isType<std::string>("File Name") or params.get<std::string>("File Name").empty(),
      Teuchos::Exceptions::InvalidParameter,
      "Error! 'Reference Mesh Output' needs a 'File Name'.\n");
  m_file_name = params.get<std::string>("File Name");

  using TAS = Teuchos::Array<std::string>;
  TEUCHOS_TEST_FOR_EXCEPTION (not params.isType<TAS>("Fields") or params.get<TAS>("Fields").empty(),
      Teuchos::Exceptions::InvalidParameter,
      "Error! 'Reference Mesh Output' needs the list of its 'Fields'.\n");
  const auto& fields = params.get<TAS>("Fields");
  m_fields.assign(fields.begin(),fields.end());
  TEUCHOS_TEST_FOR_EXCEPTION (std::set<std::string>(m_fields.begin(),m_fields.end()).size()!=m_fields.size(),
      Teuchos::Exceptions::InvalidParameterValue,
      "Error! A field is listed twice in the 'Fields' of 'Reference Mesh Output'.\n");

  m_format = params.isParameter("Format") ? params.get<std::string>("Format") : "VTK";
  TEUCHOS_TEST_FOR_EXCEPTION (m_format!="VTK" and m_format!="Exodus", Teuchos::Exceptions::InvalidParameterValue,
      "Error! Invalid 'Format' (" << m_format << ") in 'Reference Mesh Output'.\n"
      "  Valid values: VTK, Exodus.\n");
#ifndef ALBANY_EXODUS
  TEUCHOS_TEST_FOR_EXCEPTION (m_format=="Exodus", std::logic_error,
      "Error! 'Reference Mesh Output' with 'Format: Exodus' needs Albany built with the Exodus library\n"
      "  (SEACASExodus in Trilinos).\n");
#endif
  TEUCHOS_TEST_FOR_EXCEPTION (m_format=="Exodus" and mesh->dim()!=2, std::logic_error,
      "Error! 'Reference Mesh Output' with 'Format: Exodus' needs a 2d mesh (of triangles).\n");

  m_interval = params.isParameter("Write Interval") ? params.get<int>("Write Interval") : 1;
  TEUCHOS_TEST_FOR_EXCEPTION (m_interval<1, Teuchos::Exceptions::InvalidParameterValue,
      "Error! The 'Write Interval' of 'Reference Mesh Output' must be at least 1.\n");

#ifdef ALBANY_STK_SEARCH
  (void) adaptive;
#else
  TEUCHOS_TEST_FOR_EXCEPTION (adaptive, std::logic_error,
      "Error! 'Reference Mesh Output' with mesh adaptation needs Albany built with STK search\n"
      "  (Trilinos_ENABLE_STKSearch=ON), to interpolate the fields of the adapted mesh at the\n"
      "  vertices of the reference mesh.\n");
#endif
}

void OmegahReferenceOutput::
captureReference ()
{
  if (m_reference) {
    return;
  }
  m_reference = std::make_unique<Omega_h::Mesh>(*m_mesh);
  m_reference_vs = ownedVerticesSpace(*m_reference,m_comm);
  if (m_format=="VTK") {
    m_vtk_writer = Omega_h::vtk::Writer(m_file_name,m_reference.get(),m_reference->dim());
  }
}

void OmegahReferenceOutput::
meshChanged ()
{
  TEUCHOS_TEST_FOR_EXCEPTION (not m_reference, std::logic_error,
      "Error! The mesh changed before the reference mesh of 'Reference Mesh Output' was kept.\n");
  m_mesh_changed = true;
  m_remapper  = Teuchos::null;
  m_current_vs = Teuchos::null;
}

void OmegahReferenceOutput::
buildRemapper ()
{
#ifdef ALBANY_STK_SEARCH
  // The weights of the owned reference vertices in the current mesh
  const auto mpi_comm = getMpiCommFromTeuchosComm(m_comm);
  const auto source  = omegahRemapSource(*m_mesh);
  const auto targets = omegahRemapTargets(*m_reference);
  const auto w = remap::buildP1Weights(source,targets,remap::RemapOptions(),mpi_comm);
  m_current_vs = ownedVerticesSpace(*m_mesh,m_comm);
  m_remapper = Teuchos::rcp(new CrsFieldRemapper(m_current_vs,m_reference_vs,w.num_cols_per_row,
                                                 w.row_gids,w.col_gids,w.vals));

  const auto counts = remap::countStatus(w,mpi_comm);
  if (counts.outside>0 and m_comm->getRank()==0) {
    std::cout << "WARNING! " << counts.outside << " vertices of the reference mesh are outside the current mesh:\n"
              << "         'Reference Mesh Output' gives them the values of the closest point of the current mesh.\n";
  }
#else
  TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
      "Error! 'Reference Mesh Output' after a mesh adaptation needs Albany built with STK search.\n");
#endif
}

Teuchos::RCP<Thyra_MultiVector> OmegahReferenceOutput::
valuesOnReference (const std::string& name)
{
  auto& mesh = *m_mesh;
  const bool found = mesh.has_tag(Omega_h::VERT,name) and
                     Omega_h::is<Omega_h::Real>(mesh.get_tagbase(Omega_h::VERT,name));
  if (not found) {
    std::string available;
    for (int i=0; i<mesh.ntags(Omega_h::VERT); ++i) {
      const auto tag = mesh.get_tag(Omega_h::VERT,i);
      if (Omega_h::is<Omega_h::Real>(tag)) {
        available += " " + tag->name();
      }
    }
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::runtime_error,
        "Error! 'Reference Mesh Output' lists the field '" << name << "', but the mesh has no real-valued\n"
        "  vertex field with that name.\n"
        "  - vertex fields of the mesh:" << available << "\n");
  }

  // Before the first adaptation, the owned vertices are those of the reference mesh, in the same
  // order: no remap
  if (m_mesh_changed and m_remapper.is_null()) {
    buildRemapper();
  }
  const auto current_vs = m_mesh_changed ? m_current_vs : m_reference_vs;

  // The values on the owned vertices of the current mesh
  const auto tag = mesh.get_tag<Omega_h::Real>(Omega_h::VERT,name);
  const int ncomps = tag->ncomps();
  Omega_h::HostRead<Omega_h::LO> owned (Omega_h::collect_marked(mesh.owned(Omega_h::VERT)));
  Omega_h::HostRead<Omega_h::Real> tag_h (tag->array());
  const int nowned = owned.size();
  TEUCHOS_TEST_FOR_EXCEPTION (nowned!=getLocalSubdim(current_vs), std::logic_error,
      "Error! The owned vertices of the mesh changed, but 'Reference Mesh Output' was not told.\n");
  auto current = Thyra::createMembers(current_vs,ncomps);
  auto data = getNonconstLocalData(*current);
  for (int i=0; i<nowned; ++i) {
    for (int c=0; c<ncomps; ++c) {
      data[c][i] = tag_h[owned[i]*ncomps + c];
    }
  }
  if (not m_mesh_changed) {
    return current;
  }

  auto on_reference = Thyra::createMembers(m_reference_vs,ncomps);
  m_remapper->remap(*current,*on_reference);
  return on_reference;
}

void OmegahReferenceOutput::
write (const double time, const bool force)
{
  const bool due = force or m_num_calls%m_interval==0;
  ++m_num_calls;
  // The times of the series must increase (e.g., a time written again is skipped)
  if (not due or (m_last_time.has_value() and not (time>*m_last_time))) {
    return;
  }
  captureReference();

  std::vector<Teuchos::RCP<Thyra_MultiVector>> values;
  for (const auto& name : m_fields) {
    values.push_back(valuesOnReference(name));
  }

  if (m_format=="VTK") {
    // The values become tags of the reference mesh (on all its vertices: the ghosts are synced)
    auto& ref = *m_reference;
    Omega_h::HostRead<Omega_h::LO> owned (Omega_h::collect_marked(ref.owned(Omega_h::VERT)));
    Omega_h::TagSet tags;
    for (std::size_t i=0; i<m_fields.size(); ++i) {
      const int ncomps = values[i]->domain()->dim();
      const auto data = getLocalData(*values[i]);
      Omega_h::HostWrite<Omega_h::Real> local (ref.nverts()*ncomps,0.0,0.0);
      for (int j=0; j<owned.size(); ++j) {
        for (int c=0; c<ncomps; ++c) {
          local[owned[j]*ncomps + c] = data[c][j];
        }
      }
      const auto synced = ref.sync_array(Omega_h::VERT,Omega_h::Reals(local.write()),ncomps);
      if (ref.has_tag(Omega_h::VERT,m_fields[i])) {
        ref.remove_tag(Omega_h::VERT,m_fields[i]);
      }
      ref.add_tag(Omega_h::VERT,m_fields[i],ncomps,synced);
      tags[Omega_h::VERT].insert(m_fields[i]);
    }
    tags[Omega_h::VERT].insert("global");
    if (m_comm->getSize()>1 and ref.parting()==OMEGA_H_GHOSTED) {
      tags[ref.dim()].insert("vtkGhostType");
    }
    m_vtk_writer.write(time,tags);
  } else {
    writeExodus(time,values);
  }

  if (m_comm->getRank()==0) {
    std::cout << "[OmegahReferenceOutput] Wrote time " << time << " on the reference mesh"
              << (m_mesh_changed ? "" : " (not adapted yet)") << " to '" << m_file_name << "'.\n";
  }
  m_last_time = time;
  ++m_num_written;
}

void OmegahReferenceOutput::
writeExodus (const double time, const std::vector<Teuchos::RCP<Thyra_MultiVector>>& values)
{
#ifdef ALBANY_EXODUS
  auto& ref = *m_reference;
  if (m_to_root.is_null()) {
    // The first write: the reference vertices on rank 0, sorted by global id
    Teuchos::Array<GO> root_gids;
    gatherV(m_comm,getGlobalElements(m_reference_vs)(),root_gids,0);
    std::sort(root_gids.begin(),root_gids.end());
    Teuchos::RCP<const Thyra_VectorSpace> root_vs = createVectorSpace(m_comm,root_gids);
    m_to_root = createCombineAndScatterManager(root_vs,m_reference_vs);
    const std::vector<GO> all_gids = root_gids.toVector();

    // Their coordinates
    Omega_h::HostRead<Omega_h::Real> owned_coords (OmegahGhost::getOwnedVtxCoords(ref));
    auto coords = Thyra::createMembers(m_reference_vs,2);
    auto coords_data = getNonconstLocalData(*coords);
    for (int i=0; i<getLocalSubdim(m_reference_vs); ++i) {
      coords_data[0][i] = owned_coords[2*i];
      coords_data[1][i] = owned_coords[2*i+1];
    }
    auto root_coords = Thyra::createMembers(root_vs,2);
    m_to_root->combine(*coords,*root_coords,CombineMode::INSERT);

    // The triangles: the owned ones, as [element global, vertex globals]
    Omega_h::HostRead<Omega_h::LO> elem_verts (ref.ask_elem_verts());
    Omega_h::HostRead<Omega_h::GO> vert_gids (ref.globals(Omega_h::VERT));
    Omega_h::HostRead<Omega_h::GO> elem_gids (ref.globals(2));
    Omega_h::HostRead<Omega_h::I8> elem_owned (ref.owned(2));
    Teuchos::Array<GO> elems, all_elems;
    for (int e=0; e<ref.nelems(); ++e) {
      if (elem_owned[e]) {
        elems.push_back(elem_gids[e]);
        for (int v=0; v<3; ++v) {
          elems.push_back(vert_gids[elem_verts[3*e+v]]);
        }
      }
    }
    gatherV(m_comm,elems(),all_elems,0);

    // The file, with one variable per field component
    std::vector<std::string> var_names;
    for (std::size_t i=0; i<m_fields.size(); ++i) {
      m_num_components.push_back(values[i]->domain()->dim());
      for (const auto& n : componentNames(m_fields[i],m_num_components.back())) {
        var_names.push_back(n);
      }
    }
    onRoot(*m_comm,[&]() {
      const auto c = getLocalData(*root_coords);
      std::vector<int64_t> ids;
      std::vector<double> x, y;
      for (std::size_t i=0; i<all_gids.size(); ++i) {
        ids.push_back(all_gids[i]+1);
        x.push_back(c[0][i]);
        y.push_back(c[1][i]);
      }
      std::vector<std::array<GO,4>> tris;
      for (int i=0; i<all_elems.size(); i+=4) {
        tris.push_back({all_elems[i],all_elems[i+1],all_elems[i+2],all_elems[i+3]});
      }
      std::sort(tris.begin(),tris.end());
      std::vector<int64_t> triangles;
      for (const auto& t : tris) {
        for (int v=1; v<=3; ++v) {
          triangles.push_back(std::lower_bound(all_gids.begin(),all_gids.end(),t[v]) - all_gids.begin());
        }
      }
      exodus::createNodalTimeSeries(m_file_name,2,ids,x,y,{},var_names,triangles);
    });
  }

  // The values on rank 0, one variable per component
  const auto root_vs = m_to_root->getOwnedVectorSpace();
  std::vector<std::vector<double>> file_values;
  for (std::size_t i=0; i<m_fields.size(); ++i) {
    const int ncomps = values[i]->domain()->dim();
    TEUCHOS_TEST_FOR_EXCEPTION (ncomps!=m_num_components[i], std::runtime_error,
        "Error! Field '" << m_fields[i] << "' has " << ncomps << " components, but it had " << m_num_components[i]
        << " when 'Reference Mesh Output' created '" << m_file_name << "'.\n");
    auto on_root = Thyra::createMembers(root_vs,ncomps);
    m_to_root->combine(*values[i],*on_root,CombineMode::INSERT);
    if (m_comm->getRank()==0) {
      const auto data = getLocalData(*on_root);
      for (int c=0; c<ncomps; ++c) {
        std::vector<double> column(data[c].size());
        for (std::size_t n=0; n<column.size(); ++n) {
          column[n] = data[c][n];
        }
        file_values.push_back(column);
      }
    }
  }
  onRoot(*m_comm,[&]() {
    exodus::writeNodalTimeStep(m_file_name,m_num_written,time,file_values);
  });
#else
  (void) time;
  (void) values;
  TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
      "Error! 'Reference Mesh Output' with 'Format: Exodus' needs Albany built with the Exodus library.\n");
#endif
}

} // namespace Albany
