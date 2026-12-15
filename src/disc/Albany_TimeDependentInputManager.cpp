//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_TimeDependentInputManager.hpp"

#include "Albany_config.h"
#include "Albany_CombineAndScatterManager.hpp"
#include "Albany_CommUtils.hpp"
#include "Albany_CrsFieldRemapper.hpp"
#include "Albany_DiscretizationUtils.hpp"
#include "Albany_GlobalLocalIndexer.hpp"
#include "Albany_IdentityFieldRemapper.hpp"
#include "Albany_RemapBuilder.hpp"
#include "Albany_ThyraUtils.hpp"
#ifdef ALBANY_EXODUS
#include "Albany_ExodusTimeSeriesReader.hpp"
#endif

#include <Teuchos_oblackholestream.hpp>
#include <Teuchos_ParameterListExceptions.hpp>
#include <Teuchos_TestForException.hpp>

#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace Albany {

namespace {

std::string fieldKey (const int ifield) {
  return "Field " + std::to_string(ifield);
}

// The state name of a 'Required Fields Info' entry (same rule as loadRequiredInputFields)
std::string stateName (const Teuchos::ParameterList& fparams) {
  return fparams.isParameter("State Name") ? fparams.get<std::string>("State Name")
                                           : fparams.get<std::string>("Field Name");
}

std::string getOr (const Teuchos::ParameterList& pl, const std::string& name, const std::string& def) {
  return pl.isParameter(name) ? pl.get<std::string>(name) : def;
}

int numFields (const Teuchos::ParameterList& req_fields_info) {
  return req_fields_info.isParameter("Number Of Fields") ? req_fields_info.get<int>("Number Of Fields") : 0;
}

// The sublist of a field: each of the 'Number Of Fields' fields must have one
const Teuchos::ParameterList& fieldParams (const Teuchos::ParameterList& req_fields_info, const int ifield) {
  TEUCHOS_TEST_FOR_EXCEPTION (not req_fields_info.isSublist(fieldKey(ifield)), Teuchos::Exceptions::InvalidParameter,
      "Error! '" << req_fields_info.name() << "' has 'Number Of Fields: " << numFields(req_fields_info) << "',\n"
      "  but no sublist '" << fieldKey(ifield) << "'.\n");
  return req_fields_info.sublist(fieldKey(ifield));
}

// A real parameter, which may also be written as an integer (e.g., 'Period: 1')
double getReal (const Teuchos::ParameterList& pl, const std::string& name, const double def) {
  if (not pl.isParameter(name)) {
    return def;
  }
  if (pl.isType<int>(name)) {
    return pl.get<int>(name);
  }
  TEUCHOS_TEST_FOR_EXCEPTION (not pl.isType<double>(name), Teuchos::Exceptions::InvalidParameterType,
      "Error! Parameter '" << name << "' in '" << pl.name() << "' must be a number.\n");
  return pl.get<double>(name);
}

#if defined(ALBANY_EXODUS) && defined(ALBANY_STK_SEARCH)
// A remapper onto a space that overlaps across ranks (e.g., the owned and shared nodes of an
// STK mesh): the remap onto the one-to-one version of that space, then a copy to the other
// entries
class OverlapFieldRemapper : public FieldRemapper
{
public:
  OverlapFieldRemapper (const Teuchos::RCP<const FieldRemapper>& owned_remapper,
                        const Teuchos::RCP<const Thyra_VectorSpace>& overlapped_vs)
   : m_owned_remapper (owned_remapper)
   , m_overlapped_vs (overlapped_vs)
   , m_cas (createCombineAndScatterManager(owned_remapper->targetSpace(),overlapped_vs))
  {}

  Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const override { return m_owned_remapper->sourceSpace(); }
  Teuchos::RCP<const Thyra_VectorSpace> targetSpace () const override { return m_overlapped_vs; }

  void remap (const Thyra_MultiVector& src, Thyra_MultiVector& dst) const override {
    auto owned = Thyra::createMembers(m_owned_remapper->targetSpace(),src.domain()->dim());
    m_owned_remapper->remap(src,*owned);
    m_cas->scatter(*owned,dst,CombineMode::INSERT);
  }

private:
  Teuchos::RCP<const FieldRemapper>            m_owned_remapper;
  Teuchos::RCP<const Thyra_VectorSpace>        m_overlapped_vs;
  Teuchos::RCP<const CombineAndScatterManager> m_cas;
};
#endif

} // anonymous namespace

TimeDependentInputManager::
TimeDependentInputManager (const MeshAccess& mesh_access)
 : m_mesh_access (mesh_access)
{
  TEUCHOS_TEST_FOR_EXCEPTION (not m_mesh_access.get_nodes or not m_mesh_access.store_nodal_field,
      std::invalid_argument,
      "Error! TimeDependentInputManager needs a complete MeshAccess.\n");

  m_quiet_out = Teuchos::fancyOStream(Teuchos::rcp(new Teuchos::oblackholestream()));
}

bool TimeDependentInputManager::
isTimeDependent (const Teuchos::ParameterList& fparams)
{
  // A field with a 'Time Series' is time dependent. Otherwise, only an explicit request
  // makes a field time dependent: a 't' in the expression is not enough (it may be a
  // parameter, e.g. ['t=10', 't*x'])
  const bool has_series = fparams.isSublist("Time Series");
  const bool td_flag = fparams.isParameter("Time Dependent") and fparams.get<bool>("Time Dependent");
  if (not has_series and not td_flag) {
    return false;
  }

  const std::string name   = stateName(fparams);
  const std::string usage  = getOr(fparams,"Field Usage","Input");
  const std::string origin = getOr(fparams,"Field Origin","INVALID");
  const bool is_input = usage=="Input" or usage=="Input-Output";
  const bool has_expr = fparams.isParameter("Field Expression");

  if (has_series) {
    TEUCHOS_TEST_FOR_EXCEPTION (not is_input, Teuchos::Exceptions::InvalidParameter,
        "Error! Field '" << name << "' has a 'Time Series', but it is not an input\n"
        "  ('Field Usage' must be Input or Input-Output).\n");
    TEUCHOS_TEST_FOR_EXCEPTION (origin!="File" and origin!="Mesh", Teuchos::Exceptions::InvalidParameter,
        "Error! 'Field Origin' for field '" << name << "' must be one of 'File' or 'Mesh'.\n");
    TEUCHOS_TEST_FOR_EXCEPTION (has_expr or fparams.isParameter("File Name") or
                                fparams.isParameter("Field Value") or fparams.isParameter("Random Value"),
        Teuchos::Exceptions::InvalidParameter,
        "Error! Field '" << name << "' has a 'Time Series': it cannot also have a 'Field Expression',\n"
        "  'File Name', 'Field Value' or 'Random Value'.\n");
    TEUCHOS_TEST_FOR_EXCEPTION (fparams.isParameter("Time Dependent") and not fparams.get<bool>("Time Dependent"),
        Teuchos::Exceptions::InvalidParameter,
        "Error! Field '" << name << "' has a 'Time Series' and 'Time Dependent: false'.\n");
    return true;
  }

  TEUCHOS_TEST_FOR_EXCEPTION (not (is_input and origin=="File" and has_expr),
      Teuchos::Exceptions::InvalidParameter,
      "Error! Field '" << name << "' has 'Time Dependent: true', but only input fields\n"
      "  ('Field Usage' Input or Input-Output) with a 'Time Series', or with 'Field Origin: File'\n"
      "  and a 'Field Expression', can be time dependent.\n");
  TEUCHOS_TEST_FOR_EXCEPTION (fparams.isParameter("File Name") or fparams.isParameter("Field Value") or
                              fparams.isParameter("Random Value"),
      Teuchos::Exceptions::InvalidParameter,
      "Error! Field '" << name << "' is time dependent: it cannot also have a 'File Name',\n"
      "  'Field Value' or 'Random Value'.\n");
  return true;
}

bool TimeDependentInputManager::
hasTimeDependentFields (const Teuchos::ParameterList& req_fields_info)
{
  // Check every field (don't stop at the first time-dependent one): each must have its
  // sublist, and a field that asks to be time dependent but can't is an error
  const int num_fields = numFields(req_fields_info);
  bool any = false;
  for (int ifield=0; ifield<num_fields; ++ifield) {
    any = isTimeDependent(fieldParams(req_fields_info,ifield)) or any;
  }
  return any;
}

void TimeDependentInputManager::
addFields (const Teuchos::ParameterList& req_fields_info)
{
  const int num_fields = numFields(req_fields_info);
  for (int ifield=0; ifield<num_fields; ++ifield) {
    const auto& fparams = fieldParams(req_fields_info,ifield);
    if (not isTimeDependent(fparams)) {
      continue;
    }

    // A field listed again (e.g., for another side of the same mesh) replaces the previous one
    const std::string name = stateName(fparams);
    auto same_name = [&](const auto& f) { return f.name==name; };
    m_fields.erase(std::remove_if(m_fields.begin(),m_fields.end(),same_name),m_fields.end());
    m_series.erase(std::remove_if(m_series.begin(),m_series.end(),same_name),m_series.end());

    if (fparams.isSublist("Time Series")) {
      m_series.push_back(createSeriesField(name,fparams));
      continue;
    }

    ExprField f;
    f.name   = stateName(fparams);
    f.params = fparams;

    // The static load (loadRequiredInputFields) skips these fields, and the expressions are
    // checked at the first update. Only nodal, non-layered fields can be computed from an
    // expression.
    const std::string ftype = getOr(fparams,"Field Type","INVALID");
    TEUCHOS_TEST_FOR_EXCEPTION (ftype!="Node Scalar" and ftype!="Node Vector",
        Teuchos::Exceptions::InvalidParameterValue,
        "Error! Time-dependent field '" << f.name << "' has type '" << ftype << "'.\n"
        "  Only 'Node Scalar' and 'Node Vector' fields can be computed from a time-dependent expression.\n");
    f.scalar = ftype=="Node Scalar";
    m_fields.push_back(f);
  }
}

TimeDependentInputManager::SeriesField
TimeDependentInputManager::
createSeriesField (const std::string& name, const Teuchos::ParameterList& fparams)
{
  TEUCHOS_TEST_FOR_EXCEPTION (not m_mesh_access.supports_time_series, std::logic_error,
      "Error! Field '" << name << "' has a 'Time Series', but this mesh can't use time series\n"
      "  of input fields: " << m_mesh_access.no_time_series_reason << "\n");
#ifndef ALBANY_EXODUS
  (void) fparams;
  TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
      "Error! Field '" << name << "' has a 'Time Series', which needs Albany built with\n"
      "  the Exodus library (SEACASExodus in Trilinos).\n");
  return SeriesField();
#else
  TEUCHOS_TEST_FOR_EXCEPTION (m_mesh_access.comm.is_null(), std::logic_error,
      "Error! TimeDependentInputManager needs a comm to read time series.\n");
  const auto& ts = fparams.sublist("Time Series");

  // Check the parameter names: misspelled options would be silently ignored otherwise
  const std::vector<std::string> valid = {
    "File Name", "File Format", "Database Field Name", "Source Mesh", "Interpolation", "Out Of Range",
    "Time Tolerance", "Time Scale", "Time Offset", "Period", "Period Start", "Mesh Check Tolerance",
    "Outside Policy"
  };
  for (auto it=ts.begin(); it!=ts.end(); ++it) {
    const auto& key = ts.name(it);
    if (std::find(valid.begin(),valid.end(),key)==valid.end()) {
      std::string valid_list;
      for (const auto& v : valid) {
        valid_list += "    " + v + "\n";
      }
      TEUCHOS_TEST_FOR_EXCEPTION (true, Teuchos::Exceptions::InvalidParameterName,
          "Error! Invalid parameter '" << key << "' in the 'Time Series' of field '" << name << "'.\n"
          "  Valid parameters:\n" << valid_list);
    }
  }

  const std::string format = getOr(ts,"File Format","Exodus");
  TEUCHOS_TEST_FOR_EXCEPTION (format!="Exodus", Teuchos::Exceptions::InvalidParameterValue,
      "Error! Invalid 'File Format' (" << format << ") for the time series of field '" << name << "'.\n"
      "  Only 'Exodus' is supported for now.\n");
  // Where the snapshots are: on the simulation mesh, or on the file's own mesh
  const std::string source_mesh = getOr(ts,"Source Mesh","Same");
  TEUCHOS_TEST_FOR_EXCEPTION (source_mesh!="Same" and source_mesh!="File", Teuchos::Exceptions::InvalidParameterValue,
      "Error! Invalid 'Source Mesh' (" << source_mesh << ") for the time series of field '" << name << "'.\n"
      "  Valid values: Same (the file is on the simulation mesh), File (remap from the file's own mesh).\n");
  const bool on_file_mesh = source_mesh=="File";
  TEUCHOS_TEST_FOR_EXCEPTION (on_file_mesh and ts.isParameter("Mesh Check Tolerance"), Teuchos::Exceptions::InvalidParameter,
      "Error! The time series of field '" << name << "' has 'Source Mesh: File' and a 'Mesh Check Tolerance',\n"
      "  which is for files on the simulation mesh ('Source Mesh: Same').\n");
  TEUCHOS_TEST_FOR_EXCEPTION (not on_file_mesh and ts.isParameter("Outside Policy"), Teuchos::Exceptions::InvalidParameter,
      "Error! The time series of field '" << name << "' has an 'Outside Policy', which is for files\n"
      "  on their own mesh ('Source Mesh: File').\n");
  const std::string outside_policy = getOr(ts,"Outside Policy","Nearest");
  TEUCHOS_TEST_FOR_EXCEPTION (outside_policy!="Nearest" and outside_policy!="Error", Teuchos::Exceptions::InvalidParameterValue,
      "Error! Invalid 'Outside Policy' (" << outside_policy << ") for the time series of field '" << name << "'.\n"
      "  Valid values: Nearest (the values of the closest point of the file's mesh), Error.\n");
  if (on_file_mesh) {
#ifndef ALBANY_STK_SEARCH
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
        "Error! The time series of field '" << name << "' has 'Source Mesh: File': remapping from the\n"
        "  file's mesh needs Albany built with STK search (Trilinos_ENABLE_STKSearch=ON).\n");
#endif
    TEUCHOS_TEST_FOR_EXCEPTION (m_mesh_access.mesh_dim!=2, std::logic_error,
        "Error! The time series of field '" << name << "' has 'Source Mesh: File', but the mesh has\n"
        "  dimension " << m_mesh_access.mesh_dim << ". The file's triangles are remapped in x and y, onto a 2d mesh\n"
        "  (e.g., the basal mesh of an extruded discretization).\n");
  }

  // The file: 'File Name', or the mesh file for 'Field Origin: Mesh'
  std::string file = getOr(ts,"File Name","");
  if (file.empty() and getOr(fparams,"Field Origin","")=="Mesh") {
    TEUCHOS_TEST_FOR_EXCEPTION (m_mesh_access.mesh_file_name.empty(), Teuchos::Exceptions::InvalidParameter,
        "Error! The time series of field '" << name << "' has 'Field Origin: Mesh' and no 'File Name',\n"
        "  so it would be read from the file of the mesh, but " << m_mesh_access.no_mesh_file_reason << ".\n"
        "  Give the file (a single Exodus file, not decomposed in per-rank files) in 'File Name'.\n");
    file = m_mesh_access.mesh_file_name;
  }
  TEUCHOS_TEST_FOR_EXCEPTION (file.empty(), Teuchos::Exceptions::InvalidParameter,
      "Error! The time series of field '" << name << "' needs a 'File Name' (or 'Field Origin: Mesh',\n"
      "  with a mesh read from one Exodus file).\n");

  // Components and scale factors
  const std::string ftype = getOr(fparams,"Field Type","INVALID");
  int num_components = 1;
  if (ftype=="Node Vector") {
    TEUCHOS_TEST_FOR_EXCEPTION (not fparams.isType<int>("Vector Dim"), Teuchos::Exceptions::InvalidParameter,
        "Error! The time series of vector field '" << name << "' needs 'Vector Dim'.\n");
    num_components = fparams.get<int>("Vector Dim");
  } else {
    TEUCHOS_TEST_FOR_EXCEPTION (ftype!="Node Scalar", Teuchos::Exceptions::InvalidParameterValue,
        "Error! Field '" << name << "' has type '" << ftype << "', but time series are supported\n"
        "  only for 'Node Scalar' and 'Node Vector' fields for now.\n");
  }
  std::vector<double> scale_factors(num_components,1.0);
  if (fparams.isType<Teuchos::Array<double>>("Scale Factor")) {
    const auto& sf = fparams.get<Teuchos::Array<double>>("Scale Factor");
    scale_factors.assign(sf.begin(),sf.end());
  } else if (fparams.isParameter("Scale Factor")) {
    std::fill(scale_factors.begin(),scale_factors.end(),getReal(fparams,"Scale Factor",1.0));
  }

  // From file times to model times, and interpolation in time
  TimeAxis::Options opts;
  try {
    opts.interpolation = TimeAxis::interpolationFromString(getOr(ts,"Interpolation","Linear"));
    opts.out_of_range  = TimeAxis::outOfRangeFromString(getOr(ts,"Out Of Range","Clamp"));
  } catch (const std::invalid_argument& e) {
    TEUCHOS_TEST_FOR_EXCEPTION (true, Teuchos::Exceptions::InvalidParameterValue,
        e.what() << "  - field: " << name << "\n");
  }
  opts.rel_tolerance = getReal(ts,"Time Tolerance",opts.rel_tolerance);
  opts.scale         = getReal(ts,"Time Scale",opts.scale);
  opts.offset        = getReal(ts,"Time Offset",opts.offset);
  opts.period        = getReal(ts,"Period",opts.period);
  opts.period_start  = getReal(ts,"Period Start",opts.period_start);

  // The file's nodes, once per file (all ranks build them): checked against the mesh, or on
  // the file's own mesh, with the remapper onto the mesh nodes
  Teuchos::RCP<const ExodusFileNodes> nodes;
  Teuchos::RCP<const FieldRemapper> remapper;
  if (on_file_mesh) {
    auto it = m_file_meshes.find(file);
    if (it==m_file_meshes.end()) {
      FileMesh fm;
      fm.nodes = Teuchos::rcp(new ExodusFileNodes(file,m_mesh_access.comm));
      buildFileMeshRemapper(file,fm,true);
      it = m_file_meshes.emplace(file,fm).first;
    }
    nodes    = it->second.nodes;
    remapper = it->second.remapper;
  } else {
    auto& file_nodes = m_files[file];
    if (file_nodes.is_null()) {
      coords_view_t x, y, z;
      const auto vs = m_mesh_access.get_nodes(x,y,z);
      file_nodes = Teuchos::rcp(new ExodusFileNodes(file,vs,x,y,z,getReal(ts,"Mesh Check Tolerance",1e-6),m_mesh_access.comm));
    }
    nodes = file_nodes;
  }

  const std::string db_name = getOr(ts,"Database Field Name",fparams.get<std::string>("Field Name"));
  auto reader = Teuchos::rcp(new ExodusTimeSeriesReader(nodes,db_name,num_components,scale_factors));
  if (remapper.is_null()) {
    remapper = Teuchos::rcp(new IdentityFieldRemapper(reader->sourceSpace()));
  }

  SeriesField f;
  f.name          = name;
  f.file          = file;
  f.on_file_mesh  = on_file_mesh;
  f.outside_error = outside_policy=="Error";
  checkOutside(f);
  try {
    f.series = Teuchos::rcp(new TimeSeriesField(name,reader,opts,remapper));
  } catch (const std::invalid_argument& e) {
    // E.g., times that don't increase, or don't fit in one period
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::runtime_error,
        e.what() << "  - field: " << name << "\n  - file: " << file << "\n");
  }
  f.values = Thyra::createMembers(remapper->targetSpace(),num_components);

  if (m_mesh_access.comm->getRank()==0) {
    const auto& times = f.series->timeAxis().times();
    std::cout << "  - Time series field '" << name << "': " << times.size() << " snapshot(s) of '"
              << db_name << "' in '" << file << "'" << (on_file_mesh ? ", remapped from the file's mesh" : "")
              << ", model times [" << times.front() << ", " << times.back() << "].\n";
  }
  return f;
#endif
}

void TimeDependentInputManager::
checkExactTimes (const std::vector<double>& times, const std::string& source) const
{
  auto join = [](const std::vector<double>& v) {
    std::ostringstream ss;
    ss.precision(10);
    for (std::size_t i=0; i<v.size(); ++i) {
      ss << (i>0 ? ", " : "") << v[i];
    }
    return ss.str();
  };

  for (const auto& f : m_series) {
    const auto& axis = f.series->timeAxis();
    if (axis.options().interpolation!=TimeAxis::Interpolation::Exact) {
      continue;
    }
    std::vector<double> missing;
    for (const double t : times) {
      if (axis.exactIndex(t)<0) {
        missing.push_back(t);
      }
    }
    TEUCHOS_TEST_FOR_EXCEPTION (not missing.empty(), std::runtime_error,
        "Error! Time series field '" << f.name << "' has 'Interpolation: Exact', but some times\n"
        "  where it is needed are not stored times of its file.\n"
        "  - times needed (" << source << "): " << join(missing) << "\n"
        "  - stored times (model time): " << join(axis.times()) << "\n");
  }
}

bool TimeDependentInputManager::
hasField (const std::string& name) const
{
  for (const auto& f : m_fields) {
    if (f.name==name) {
      return true;
    }
  }
  for (const auto& f : m_series) {
    if (f.name==name) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> TimeDependentInputManager::
names () const
{
  std::vector<std::string> n;
  for (const auto& f : m_fields) {
    n.push_back(f.name);
  }
  for (const auto& f : m_series) {
    n.push_back(f.name);
  }
  return n;
}

std::set<std::string> TimeDependentInputManager::
update (const double t)
{
  std::set<std::string> changed;

  // Expressions: get the nodes once for all fields (the coordinates may have changed since
  // the last update)
  if (not m_fields.empty()) {
    coords_view_t x, y, z;
    const auto nodes_vs = m_mesh_access.get_nodes(x,y,z);

    for (const auto& f : m_fields) {
      const auto values = computeField(f.name, f.params, x, y, z, nodes_vs,
                                       /* nodal = */ true, f.scalar, /* layered = */ false,
                                       m_quiet_out, t);
      m_mesh_access.store_nodal_field(f.name,values.getConst());
      changed.insert(f.name);
    }
  }

  // Time series: blend the snapshots around t
  for (auto& f : m_series) {
    const auto b = f.series->evaluate(t,*f.values);
    if (b.out_of_range and not f.warned) {
      f.warned = true;
      if (m_mesh_access.comm->getRank()==0) {
        const auto& times = f.series->timeAxis().times();
        std::cout << "WARNING! Time " << t << " is outside the stored times [" << times.front() << ", "
                  << times.back() << "] of time series field '" << f.name << "'.\n"
                  << "         Using the " << (t<times.front() ? "first" : "last") << " stored snapshot "
                  << "('Out Of Range: Clamp'). This warning is printed once per field.\n";
      }
    }
    // The same snapshots and weights as the values in the mesh (e.g., t is still past the end of
    // the record, or in the same interval with 'Piecewise Constant'): nothing changed
    if (f.stored.has_value() and *f.stored==b) {
      continue;
    }
    m_mesh_access.store_nodal_field(f.name,f.values.getConst());
    changed.insert(f.name);
    f.stored = b;
  }
  m_last_time = t;
  return changed;
}

void TimeDependentInputManager::
buildFileMeshRemapper (const std::string& file, FileMesh& fm, const bool at_setup) const
{
#if defined(ALBANY_EXODUS) && defined(ALBANY_STK_SEARCH)
  const auto& comm = m_mesh_access.comm;

  // The weights are computed at the owned mesh nodes. If the nodes where the fields are stored
  // overlap across ranks (e.g., the owned and shared nodes of an STK mesh), each node is owned
  // by one of the ranks that have it, and the values are then copied to the other ranks.
  coords_view_t x, y, z;
  const auto nodes_vs = m_mesh_access.get_nodes(x,y,z);
  const bool one_to_one = isOneToOne(nodes_vs);
  const auto owned_vs = one_to_one ? nodes_vs : createOneToOneVectorSpace(nodes_vs);
  const int num_local = getLocalSubdim(nodes_vs);
  TEUCHOS_TEST_FOR_EXCEPTION (x.extent_int(0)!=num_local or y.extent_int(0)!=num_local, std::logic_error,
      "Error! The mesh must give the x and y coordinates of its nodes to remap from the mesh of '" << file << "'.\n");

  auto x_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),x);
  auto y_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),y);
  const auto indexer = createGlobalLocalIndexer(nodes_vs);
  remap::QueryPoints targets;
  targets.dim = 2;
  for (const GO gid : getGlobalElements(owned_vs)) {
    const LO lid = indexer->getLocalElement(gid);
    targets.coords.push_back(x_h(lid,0));
    targets.coords.push_back(y_h(lid,0));
    targets.gids.push_back(gid);
  }

  // Mesh nodes outside the file's mesh take the values of its closest point (the check for
  // 'Outside Policy: Error' is done for each field, see checkOutside)
  const auto mpi_comm = getMpiCommFromTeuchosComm(comm);
  const auto w = remap::buildP1Weights(fm.nodes->fileMeshGeometry(),targets,remap::RemapOptions(),mpi_comm);
  Teuchos::RCP<const FieldRemapper> R = Teuchos::rcp(new CrsFieldRemapper(fm.nodes->valuesSpace(),owned_vs,
                                                     w.num_cols_per_row,w.row_gids,w.col_gids,w.vals));
  if (not one_to_one) {
    R = Teuchos::rcp(new OverlapFieldRemapper(R,nodes_vs));
  }
  fm.remapper = R;

  const auto counts = remap::countStatus(w,mpi_comm);
  fm.num_outside = counts.outside;
  if (comm->getRank()==0) {
    if (at_setup) {
      std::cout << "  - Remap from the mesh of '" << file << "' onto " << counts.inside+counts.near+counts.outside
                << " mesh nodes (P1 interpolation).\n";
    }
    if (counts.outside>0) {
      std::cout << "WARNING! " << counts.outside << " mesh nodes are outside the mesh of '" << file << "':\n"
                << "         there, the time series read from it take the values of the closest point of that mesh.\n";
    }
  }
#else
  (void) file;
  (void) fm;
  (void) at_setup;
  TEUCHOS_TEST_FOR_EXCEPTION (true, std::logic_error,
      "Error! Remapping from the mesh of a file needs Albany built with Exodus and STK search.\n");
#endif
}

void TimeDependentInputManager::
checkOutside (const SeriesField& f) const
{
  if (not f.on_file_mesh or not f.outside_error) {
    return;
  }
  // The count is global, so all ranks throw together
  const auto num_outside = m_file_meshes.at(f.file).num_outside;
  TEUCHOS_TEST_FOR_EXCEPTION (num_outside>0, std::runtime_error,
      "Error! " << num_outside << " mesh nodes are outside the mesh of '" << f.file << "', and the time series\n"
      "  of field '" << f.name << "' read from it has 'Outside Policy: Error'.\n"
      "  ('Outside Policy: Nearest' gives them the values of the closest point of the file's mesh.)\n");
}

bool TimeDependentInputManager::
hasSeriesOnSimulationMesh () const
{
  return std::any_of(m_series.begin(),m_series.end(),[](const SeriesField& f) { return not f.on_file_mesh; });
}

void TimeDependentInputManager::
meshChanged (const Teuchos::RCP<const FieldRemapper>& R_reference)
{
  // New weights from the mesh of each file in use onto the new nodes
  std::set<std::string> files;
  for (const auto& f : m_series) {
    if (f.on_file_mesh) {
      files.insert(f.file);
    }
  }
  for (const auto& file : files) {
    buildFileMeshRemapper(file,m_file_meshes.at(file),false);
  }

  for (auto& f : m_series) {
    const auto R = f.on_file_mesh ? m_file_meshes.at(f.file).remapper : R_reference;
    TEUCHOS_TEST_FOR_EXCEPTION (R.is_null(), std::logic_error,
        "Error! The mesh changed, but there is no remapper from the reference mesh for time series field '"
        << f.name << "'.\n");
    checkOutside(f);
    f.series->setRemapper(R);
    f.values = Thyra::createMembers(R->targetSpace(),f.series->numComponents());
    // The values in the mesh are no longer those last stored: the next update stores them
    f.stored.reset();
  }
}

} // namespace Albany
