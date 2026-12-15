//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_TimeDependentInputManager.hpp"

#include "Albany_config.h"
#include "Albany_DiscretizationUtils.hpp"
#include "Albany_IdentityFieldRemapper.hpp"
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
    "Time Tolerance", "Time Scale", "Time Offset", "Period", "Period Start", "Mesh Check Tolerance"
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
  const std::string source_mesh = getOr(ts,"Source Mesh","Same");
  TEUCHOS_TEST_FOR_EXCEPTION (source_mesh!="Same", Teuchos::Exceptions::InvalidParameterValue,
      "Error! Invalid 'Source Mesh' (" << source_mesh << ") for the time series of field '" << name << "'.\n"
      "  Only 'Same' (the file is on the simulation mesh) is supported for now.\n");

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

  // The file's nodes, checked against the mesh once per file (all ranks build them)
  auto& nodes = m_files[file];
  if (nodes.is_null()) {
    coords_view_t x, y, z;
    const auto vs = m_mesh_access.get_nodes(x,y,z);
    nodes = Teuchos::rcp(new ExodusFileNodes(file,vs,x,y,z,getReal(ts,"Mesh Check Tolerance",1e-6),m_mesh_access.comm));
  }

  const std::string db_name = getOr(ts,"Database Field Name",fparams.get<std::string>("Field Name"));
  auto reader   = Teuchos::rcp(new ExodusTimeSeriesReader(nodes,db_name,num_components,scale_factors));
  auto remapper = Teuchos::rcp(new IdentityFieldRemapper(reader->sourceSpace()));

  SeriesField f;
  f.name = name;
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
              << db_name << "' in '" << file << "', model times [" << times.front() << ", "
              << times.back() << "].\n";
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
setSeriesRemapper (const Teuchos::RCP<const FieldRemapper>& R)
{
  for (auto& f : m_series) {
    f.series->setRemapper(R);
    f.values = Thyra::createMembers(R->targetSpace(),f.series->numComponents());
    // The values in the mesh are no longer those last stored: the next update stores them
    f.stored.reset();
  }
}

} // namespace Albany
