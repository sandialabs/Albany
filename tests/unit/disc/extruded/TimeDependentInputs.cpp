//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Unit tests for the time-dependent input fields of the Extruded discretization, with an
// STK2D basal mesh (and an Omega_h Box2D basal mesh, if Omega_h is enabled):
//  - the inputs with 'Time Dependent: true' are found; a 't' defined as a parameter of the
//    expression is not the time
//  - updateTimeDependentInputs(t) updates the basal nodal fields, the basal elem states and
//    the 3d states extruded from them, for those fields only
//  - an expression that doesn't depend on space (e.g. '2*t') gives one value everywhere
//  - thickness and surface height (which define the 3d mesh) cannot depend on time
//  - an expression can use 't' only if the field is time dependent, and then 't' can't be
//    one of its parameters
//  - each of the 'Number Of Fields' fields must have its sublist
//  - (with Exodus) a 'Time Series' field, read from a file written on the basal mesh's nodes,
//    is interpolated in time and clamped past the record (and not stored again while clamped);
//    'Field Origin: Mesh' without a 'File Name' needs a mesh read from one Exodus file; with
//    'Interpolation: Exact', times that are not stored times are rejected by checkExactTimes
//  - (with Exodus and STK search) a 'Time Series' with 'Source Mesh: File' is remapped from the
//    file's own mesh: grids coarser and finer than the basal mesh give a field linear in x and y
//    exactly, a renumbered copy of the basal mesh gives the same values as the basal mesh's own
//    file, and basal nodes outside the file's mesh get the values of its closest point (or an
//    error, with 'Outside Policy: Error')
//  - (Omega_h basal mesh, with STK search) 'Reference Mesh Output' writes fields of the adapted
//    basal mesh on the reference mesh: in Exodus, exact for fields linear in x and y, and read back
//    as a time series; in VTK, every 'Write Interval'-th output
//  - (Omega_h basal mesh, with STK search) after an adaptation, the inputs are remapped from the
//    reference mesh: 'Null Adapt' gives the same values, and after 'Refine Only' the fields linear
//    in x and y (static, from expressions in t, and from a time series on the basal mesh or on a
//    grid of its own) are exact on the new nodes

#include "Albany_config.h"
#include "Albany_UnitTestSession.hpp"
#include "Albany_Utils.hpp"
#include "Albany_CommUtils.hpp"
#include "Albany_DiscretizationFactory.hpp"
#include "Albany_StateInfoStruct.hpp"
#include "Albany_TimeDependentInputManager.hpp"
#include "Albany_ThyraUtils.hpp"
#include "Albany_CombineAndScatterManager.hpp"
#include "Albany_Gather.hpp"
#ifdef ALBANY_EXODUS
#include "Albany_ExodusNodalIO.hpp"
#endif
#ifdef ALBANY_OMEGAH
#include "Albany_OmegahGenericMesh.hpp"
#endif

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_UnitTestHelpers.hpp>
#include <Teuchos_LocalTestingHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int num_layers = 2;
constexpr int neq = 1;
constexpr int vec_dim = 2;
constexpr double tol = 1e-12;

// Expected values of the inputs at (x,y,t)
double beta_ex (const double x, const double y, const double t) { return x + 2*y + t; }
double gamma_ex (const double t) { return 2*t; }
double vec_ex (const double x, const double y, const double t, const int j) { return j==0 ? x*t : y-t; }
double stat_ex (const double x, const double y) { return x + y; }
double param_t_ex (const double x) { return x + 3; }  // expression ['t=3', 'x+t']: t is a parameter

std::vector<std::string> basal_methods () {
  std::vector<std::string> methods = {"STK2D"};
#ifdef ALBANY_OMEGAH
  methods.push_back("Omegah");
#endif
  return methods;
}

using params_modifier_t = std::function<void(Teuchos::ParameterList& params)>;

// modify changes the basal 'Required Fields Info', modify_basal the basal discretization params
Teuchos::RCP<Albany::AbstractDiscretization>
create_disc (const Teuchos::RCP<const Teuchos_Comm>& comm,
             const std::string& basal_method,
             const params_modifier_t& modify = {},
             const params_modifier_t& modify_basal = {})
{
  using namespace Albany;
  using TAS = Teuchos::Array<std::string>;

  auto top_level_params = Teuchos::rcp(new Teuchos::ParameterList(""));
  auto disc_params = Teuchos::sublist(top_level_params,"Discretization");
  disc_params->set<std::string>("Method", "Extruded");
  disc_params->set<int>("NumLayers", num_layers);
  disc_params->set<int>("Number Of Time Derivatives", 0);
  disc_params->set<bool>("Columnwise Ordering", true);
  disc_params->set<TAS>("Extrude Basal Fields",{"beta","stat"});
  disc_params->sublist("Side Set Discretizations").set("Side Sets",TAS{"basalside"});

  auto& basal_params = disc_params->sublist("Side Set Discretizations").sublist("basalside");
  basal_params.set<std::string>("Method", basal_method);
  basal_params.set<int>("Number Of Time Derivatives", 0);
  if (basal_method=="STK2D") {
    basal_params.set<int>("1D Elements", 2);
    basal_params.set<int>("2D Elements", 2);
    basal_params.set<std::string>("Cell Topology", "Triangle");
  } else {
    basal_params.set<std::string>("Mesh Creation Method", "Box2D");
    basal_params.set("Number of Elements", Teuchos::Array<int>(2,2));
  }

  auto& basal_req = basal_params.sublist("Required Fields Info");
  basal_req.set<int>("Number Of Fields",7);
  auto add_field = [&](const int i, const std::string& name, const std::string& type) -> Teuchos::ParameterList& {
    auto& f = basal_req.sublist("Field " + std::to_string(i));
    f.set<std::string>("Field Name",name);
    f.set<std::string>("Field Type",type);
    f.set<std::string>("Field Origin","File");
    return f;
  };
  add_field(0,"thickness","Node Scalar").set<double>("Field Value",1.0);
  add_field(1,"surface_height","Node Scalar").set<double>("Field Value",1.0);
  auto& b = add_field(2,"beta","Node Scalar");
  b.set<TAS>("Field Expression",{"a=2","x+a*y+t"});
  b.set<bool>("Time Dependent",true);
  auto& g = add_field(3,"gamma","Node Scalar");
  g.set<TAS>("Field Expression",{"2*t"});
  g.set<bool>("Time Dependent",true);
  add_field(4,"stat","Node Scalar").set<TAS>("Field Expression",{"x+y"});
  add_field(5,"param_t","Node Scalar").set<TAS>("Field Expression",{"t=3","x+t"});
  auto& v = add_field(6,"vec","Node Vector");
  v.set<int>("Vector Dim",vec_dim);
  v.set<TAS>("Field Expression",{"x*t","y-t"});
  v.set<bool>("Time Dependent",true);

  if (modify) {
    modify(basal_req);
  }
  if (modify_basal) {
    modify_basal(basal_params);
  }

  // Basal states (dim[0] is a placeholder for the workset size)
  const auto NDTEN = StateStruct::NodalDataToElemNode;
  std::map<std::string, Teuchos::RCP<StateInfoStruct> > ss_sis;
  auto& bsis = ss_sis["basalside"] = Teuchos::rcp(new StateInfoStruct());
  for (const std::string name : {"thickness","surface_height","beta","gamma","stat","param_t"}) {
    bsis->push_back(Teuchos::rcp(new StateStruct(name,NDTEN,{1,3})));
  }
  bsis->push_back(Teuchos::rcp(new StateStruct("vec",NDTEN,{1,3,vec_dim})));
  // Only used by the TimeSeries test
  bsis->push_back(Teuchos::rcp(new StateStruct("smb",NDTEN,{1,3})));

  // Volume states, extruded from the basal ones
  auto sis = Teuchos::rcp(new StateInfoStruct());
  sis->push_back(Teuchos::rcp(new StateStruct("beta",NDTEN,{1,6})));
  sis->push_back(Teuchos::rcp(new StateStruct("stat",NDTEN,{1,6})));

  DiscretizationFactory factory(top_level_params,comm,false);
  factory.createMeshSpecs();
  return factory.createDiscretization(neq,{},sis,ss_sis);
}


#ifdef ALBANY_EXODUS
// The series of the 'smb' field: smb(t_k) = (k+1)*(x+2y) at t_k = 0, 1, 2 (clamped outside)
double smb_ex (const double x, const double y, const double t) {
  const double tc = std::min(std::max(t,0.0),2.0);
  return (tc+1)*(x + 2*y);
}

// The basal mesh of a disc built with basal_method, gathered on rank 0 (empty on the other
// ranks), and its bounding box (on all ranks)
struct BasalMesh {
  std::vector<int64_t> ids;        // node ids in a file: GID + 1
  std::vector<double>  x, y;
  std::vector<int64_t> triangles;  // positions in the node lists, 3 per triangle
  double xmin = 0, xmax = 0, ymin = 0, ymax = 0;
};

BasalMesh gather_basal_mesh (const Teuchos::RCP<const Teuchos_Comm>& comm, const std::string& method)
{
  using namespace Albany;

  auto disc  = create_disc(comm,method);
  auto bdisc = disc->getSideSetDiscretizations().at("basalside");
  const auto node_dof_mgr = bdisc->getNodeDOFManager();
  const auto ov_vs = node_dof_mgr->ov_vs();
  const int basal_dim = bdisc->getNumDim();
  const auto& node_coords = bdisc->getCoordinates();

  auto ov_coords = Thyra::createMembers(ov_vs,2);
  auto ov_data = getNonconstLocalData(*ov_coords);
  for (int lid=0; lid<getLocalSubdim(ov_vs); ++lid) {
    ov_data[0][lid] = node_coords[basal_dim*lid];
    ov_data[1][lid] = node_coords[basal_dim*lid+1];
  }

  Teuchos::Array<GO> all_gids;
  gatherV(comm,getGlobalElements(node_dof_mgr->vs())(),all_gids,0);
  Teuchos::RCP<const Thyra_VectorSpace> serial_vs = createVectorSpace(comm,all_gids);
  auto cas = createCombineAndScatterManager(serial_vs,ov_vs);
  auto serial_coords = Thyra::createMembers(serial_vs,2);
  cas->combine(*ov_coords,*serial_coords,CombineMode::INSERT);

  // The triangles, as node GIDs
  const auto ov_gids = getGlobalElements(ov_vs);
  const auto elem_lids = node_dof_mgr->elem_dof_lids().host();
  Teuchos::Array<GO> tri_gids, all_tri_gids;
  for (int ie=0; ie<elem_lids.extent_int(0); ++ie) {
    for (int in=0; in<3; ++in) {
      tri_gids.push_back(ov_gids[elem_lids(ie,in)]);
    }
  }
  gatherV(comm,tri_gids(),all_tri_gids,0);

  BasalMesh m;
  double bbox[4] = {0,0,0,0};
  if (comm->getRank()==0) {
    const auto c = getLocalData(*serial_coords);
    std::map<GO,int64_t> pos;
    for (int i=0; i<all_gids.size(); ++i) {
      m.ids.push_back(all_gids[i]+1);
      m.x.push_back(c[0][i]);
      m.y.push_back(c[1][i]);
      pos[all_gids[i]] = i;
    }
    for (const auto gid : all_tri_gids) {
      m.triangles.push_back(pos.at(gid));
    }
    bbox[0] = *std::min_element(m.x.begin(),m.x.end());
    bbox[1] = *std::max_element(m.x.begin(),m.x.end());
    bbox[2] = *std::min_element(m.y.begin(),m.y.end());
    bbox[3] = *std::max_element(m.y.begin(),m.y.end());
  }
  Teuchos::broadcast(*comm,0,4,bbox);
  m.xmin = bbox[0];
  m.xmax = bbox[1];
  m.ymin = bbox[2];
  m.ymax = bbox[3];
  return m;
}

using field_t = std::function<double(double,double,double)>;

// Write (on rank 0) the series of 'smb' at times 0, 1, 2, equal to f, on the given nodes and
// triangles (none: a file of nodes only)
void write_series (const Teuchos_Comm& comm, const std::string& file,
                   const std::vector<int64_t>& ids, const std::vector<double>& x, const std::vector<double>& y,
                   const std::vector<int64_t>& triangles, const field_t& f)
{
  if (comm.getRank()==0) {
    std::vector<std::vector<std::vector<double>>> values(3,std::vector<std::vector<double>>(1));
    for (int k=0; k<3; ++k) {
      for (std::size_t n=0; n<ids.size(); ++n) {
        values[k][0].push_back(f(x[n],y[n],k));
      }
    }
    Albany::exodus::writeNodalTimeSeries(file,2,ids,x,y,{},{0.0,1.0,2.0},{"smb"},values,triangles);
  }
  comm.barrier();
}

// The same, on a grid of nx x ny cells of [x0,x1]x[y0,y1], in triangles
void write_grid_series (const Teuchos_Comm& comm, const std::string& file, const int nx, const int ny,
                        const double x0, const double x1, const double y0, const double y1, const field_t& f)
{
  std::vector<int64_t> ids, triangles;
  std::vector<double> x, y;
  for (int j=0; j<=ny; ++j) {
    for (int i=0; i<=nx; ++i) {
      ids.push_back(1 + j*(nx+1) + i);
      x.push_back(x0 + (x1-x0)*i/nx);
      y.push_back(y0 + (y1-y0)*j/ny);
    }
  }
  for (int j=0; j<ny; ++j) {
    for (int i=0; i<nx; ++i) {
      const int64_t a = j*(nx+1)+i, b = a+1, c = a+nx+2, d = a+nx+1;
      if ((i+j)%2==0) {
        triangles.insert(triangles.end(),{a,b,c, a,c,d});
      } else {
        triangles.insert(triangles.end(),{a,b,d, b,c,d});
      }
    }
  }
  write_series(comm,file,ids,x,y,triangles,f);
}

// Write the series of smb_ex in an Exodus file on the nodes of the basal mesh of a disc built
// with basal_method
void write_smb_series (const Teuchos::RCP<const Teuchos_Comm>& comm,
                       const std::string& method, const std::string& file)
{
  const auto mesh = gather_basal_mesh(comm,method);
  write_series(*comm,file,mesh.ids,mesh.x,mesh.y,{},smb_ex);
}

// Add the 'smb' field, read from the series in file, to the basal 'Required Fields Info'.
// source: the 'Source Mesh' (Same: the file is on the basal mesh, File: on its own mesh)
params_modifier_t series_adder (const std::string& file, const std::string& source = "Same")
{
  return [file,source](Teuchos::ParameterList& req) {
    req.set<int>("Number Of Fields",8);
    auto& f = req.sublist("Field 7");
    f.set<std::string>("Field Name","smb");
    f.set<std::string>("Field Type","Node Scalar");
    f.set<std::string>("Field Origin","File");
    auto& ts = f.sublist("Time Series");
    ts.set<std::string>("File Name",file);
    ts.set<std::string>("Source Mesh",source);
    ts.set<std::string>("Interpolation","Linear");
    ts.set<std::string>("Out Of Range","Clamp");
  };
}
#endif

} // anonymous namespace

TEUCHOS_UNIT_TEST (TimeDependentInputs, Detection)
{
  using namespace Albany;

  auto comm = getDefaultComm();
  for (const auto& method : basal_methods()) {
    out << " -> basal mesh: " << method << "\n";
    auto disc  = create_disc(comm,method);
    auto bdisc = disc->getSideSetDiscretizations().at("basalside");

    TEST_ASSERT (disc->hasTimeDependentInputs());
    TEST_ASSERT (bdisc->hasTimeDependentInputs());

    // The 3d mesh has no inputs of its own; the basal mesh has those with 'Time Dependent: true'
    TEST_ASSERT (disc->getMeshStruct()->getTimeDependentInputs().is_null());
    auto td_inputs = bdisc->getMeshStruct()->getTimeDependentInputs();
    TEST_ASSERT (Teuchos::nonnull(td_inputs));
    auto names = td_inputs->names();
    std::sort(names.begin(),names.end());
    const std::vector<std::string> expected = {"beta","gamma","vec"};
    TEST_COMPARE_ARRAYS (names,expected);
  }
}

TEUCHOS_UNIT_TEST (TimeDependentInputs, Update)
{
  using namespace Albany;

  auto comm = getDefaultComm();
  for (const auto& method : basal_methods()) {
    out << " -> basal mesh: " << method << "\n";
    auto disc  = create_disc(comm,method);
    auto bdisc = disc->getSideSetDiscretizations().at("basalside");
    auto mfa   = disc->getMeshStruct()->get_field_accessor();
    auto bmfa  = bdisc->getMeshStruct()->get_field_accessor();
    const auto& coords  = disc->getCoords();
    const auto& bcoords = bdisc->getCoords();
    const int num_ws = disc->getNumWorksets();

    // Check the states: the static ones, and the time-dependent ones at time t (when they
    // were last evaluated at t). Before the first update, they have no values yet.
    auto check = [&](const std::optional<double>& t, const std::string& msg) {
      out << "    checking states " << msg << "\n";
      for (int ws=0; ws<num_ws; ++ws) {
        const auto& bstates = bmfa->getElemStates()[ws];
        auto b_h = bstates.at("beta").host();
        auto g_h = bstates.at("gamma").host();
        auto s_h = bstates.at("stat").host();
        auto p_h = bstates.at("param_t").host();
        auto v_h = bstates.at("vec").host();
        const int nbelem = b_h.extent_int(0);
        for (int ie=0; ie<nbelem; ++ie) {
          for (int in=0; in<b_h.extent_int(1); ++in) {
            const double* xy = bcoords[ws][ie][in];
            // NOTE: shift values away from 0, since the comparison is relative
            TEST_FLOATING_EQUALITY (s_h(ie,in)+10,stat_ex(xy[0],xy[1])+10,tol);
            TEST_FLOATING_EQUALITY (p_h(ie,in)+10,param_t_ex(xy[0])+10,tol);
            if (not t) continue;
            TEST_FLOATING_EQUALITY (b_h(ie,in)+10,beta_ex(xy[0],xy[1],*t)+10,tol);
            TEST_FLOATING_EQUALITY (g_h(ie,in)+10,gamma_ex(*t)+10,tol);
            for (int j=0; j<vec_dim; ++j) {
              TEST_FLOATING_EQUALITY (v_h(ie,in,j)+10,vec_ex(xy[0],xy[1],*t,j)+10,tol);
            }
          }
        }

        // 3d states, extruded from the basal ones
        const auto& states = mfa->getElemStates()[ws];
        auto b3_h = states.at("beta").host();
        auto s3_h = states.at("stat").host();
        const int nelem3d = b3_h.extent_int(0);
        for (int ie=0; ie<nelem3d; ++ie) {
          for (int in=0; in<b3_h.extent_int(1); ++in) {
            const double* xyz = coords[ws][ie][in];
            TEST_FLOATING_EQUALITY (s3_h(ie,in)+10,stat_ex(xyz[0],xyz[1])+10,tol);
            if (not t) continue;
            TEST_FLOATING_EQUALITY (b3_h(ie,in)+10,beta_ex(xyz[0],xyz[1],*t)+10,tol);
          }
        }
      }

      // The basal nodal field holds the new values too
      if (not t) return;
      const auto node_dof_mgr = bdisc->getNodeDOFManager();
      const auto elem_lids = node_dof_mgr->elem_dof_lids().host();
      const auto& node_coords = bdisc->getCoordinates();
      const int basal_dim = bdisc->getNumDim();
      auto beta_vec = Thyra::createMember(node_dof_mgr->ov_vs());
      bmfa->fillVector(*beta_vec,"beta",node_dof_mgr,true);
      const auto beta_data = getLocalData(beta_vec.getConst());
      for (int ie=0; ie<elem_lids.extent_int(0); ++ie) {
        for (int in=0; in<elem_lids.extent_int(1); ++in) {
          const int lid = elem_lids(ie,in);
          const double x = node_coords[basal_dim*lid];
          const double y = node_coords[basal_dim*lid+1];
          TEST_FLOATING_EQUALITY (beta_data[lid]+10,beta_ex(x,y,*t)+10,tol);
        }
      }
    };

    // At mesh creation, only the static fields have values: the time-dependent ones get them
    // at the first update
    check(std::nullopt,"at creation");

    const std::set<std::string> expected_changed = {"beta","gamma","vec"};
    for (double t : {1.5, -0.25, 1.5}) {
      const auto changed = disc->updateTimeDependentInputs(t);
      TEST_ASSERT (changed==expected_changed);
      check(t,"at t=" + std::to_string(t));
    }

    // The basal disc alone updates the basal states, but not the 3d ones
    bdisc->updateTimeDependentInputs(3.0);
    for (int ws=0; ws<num_ws; ++ws) {
      auto g_h = bmfa->getElemStates()[ws].at("gamma").host();
      auto b3_h = mfa->getElemStates()[ws].at("beta").host();
      for (int ie=0; ie<g_h.extent_int(0); ++ie) {
        TEST_FLOATING_EQUALITY (g_h(ie,0),gamma_ex(3.0),tol);
      }
      for (int ie=0; ie<b3_h.extent_int(0); ++ie) {
        const double* xyz = coords[ws][ie][0];
        TEST_FLOATING_EQUALITY (b3_h(ie,0)+10,beta_ex(xyz[0],xyz[1],1.5)+10,tol);
      }
    }
  }
}

TEUCHOS_UNIT_TEST (TimeDependentInputs, InvalidInputs)
{
  using namespace Albany;
  using TAS = Teuchos::Array<std::string>;

  auto comm = getDefaultComm();
  for (const auto& method : basal_methods()) {
    out << " -> basal mesh: " << method << "\n";

    // Thickness and surface height define the 3d geometry
    for (const std::string geo : {"thickness","surface_height"}) {
      const int ifield = geo=="thickness" ? 0 : 1;
      auto modify = [&](Teuchos::ParameterList& req) {
        auto& f = req.sublist("Field " + std::to_string(ifield));
        f.remove("Field Value");
        f.set<TAS>("Field Expression",{"1+0.1*t"});
        f.set<bool>("Time Dependent",true);
      };
      TEST_THROW (create_disc(comm,method,modify),std::runtime_error);
    }

    // An expression can use 't' only if the field is time dependent...
    auto modify_static = [](Teuchos::ParameterList& req) {
      req.sublist("Field 4").set<TAS>("Field Expression",{"x+t"});
    };
    TEST_THROW (create_disc(comm,method,modify_static),std::logic_error);

    // ... and then 't' is the time, not a parameter (checked at the first update)
    auto modify_param = [](Teuchos::ParameterList& req) {
      req.sublist("Field 2").set<TAS>("Field Expression",{"t=2","x+t"});
    };
    auto disc = create_disc(comm,method,modify_param);
    TEST_THROW (disc->updateTimeDependentInputs(1.0),std::logic_error);

    // 'Time Dependent: true' needs an expression
    auto modify = [](Teuchos::ParameterList& req) {
      req.sublist("Field 4").remove("Field Expression");
      req.sublist("Field 4").set<double>("Field Value",1.0);
      req.sublist("Field 4").set<bool>("Time Dependent",true);
    };
    TEST_THROW (create_disc(comm,method,modify),std::logic_error);
  }
}

TEUCHOS_UNIT_TEST (TimeDependentInputs, MissingFieldSublist)
{
  using TAS = Teuchos::Array<std::string>;

  Teuchos::ParameterList req("Required Fields Info");
  req.set<int>("Number Of Fields",2);
  auto& f = req.sublist("Field 0");
  f.set<std::string>("Field Name","beta");
  f.set<std::string>("Field Type","Node Scalar");
  f.set<std::string>("Field Origin","File");
  f.set<TAS>("Field Expression",{"x+t"});
  f.set<bool>("Time Dependent",true);
  TEST_ASSERT (Albany::TimeDependentInputManager::isTimeDependent(f));

  // 'Field 1' is missing
  TEST_THROW (Albany::TimeDependentInputManager::hasTimeDependentFields(req),std::logic_error);

  const Teuchos::ParameterList f0 = f;  // a copy: adding a sublist may move the others
  auto& f1 = req.sublist("Field 1");
  f1.setParameters(f0);
  f1.set<std::string>("Field Name","gamma");
  TEST_ASSERT (Albany::TimeDependentInputManager::hasTimeDependentFields(req));
}

#ifdef ALBANY_EXODUS
TEUCHOS_UNIT_TEST (TimeDependentInputs, TimeSeries)
{
  using namespace Albany;
  using TAS = Teuchos::Array<std::string>;

  auto comm = getDefaultComm();

  for (const auto& method : basal_methods()) {
    out << " -> basal mesh: " << method << "\n";
    const std::string file = "td_inputs_smb_" + method + "_np" + std::to_string(comm->getSize()) + ".exo";

    write_smb_series(comm,method,file);

    // A disc that reads it
    const auto add_series = series_adder(file);
    auto disc  = create_disc(comm,method,add_series);
    auto bdisc = disc->getSideSetDiscretizations().at("basalside");
    auto td_inputs = bdisc->getMeshStruct()->getTimeDependentInputs();
    TEST_ASSERT (td_inputs->hasField("smb"));

    auto bmfa = bdisc->getMeshStruct()->get_field_accessor();
    const auto& bcoords = bdisc->getCoords();
    for (double t : {0.5, 1.0, 1.75, 5.0}) {
      const auto changed = disc->updateTimeDependentInputs(t);
      TEST_ASSERT (changed.count("smb")==1);
      for (int ws=0; ws<bdisc->getNumWorksets(); ++ws) {
        auto smb_h = bmfa->getElemStates()[ws].at("smb").host();
        for (int ie=0; ie<smb_h.extent_int(0); ++ie) {
          for (int in=0; in<smb_h.extent_int(1); ++in) {
            const double* xy = bcoords[ws][ie][in];
            TEST_FLOATING_EQUALITY (smb_h(ie,in)+10,smb_ex(xy[0],xy[1],t)+10,1e-12);
          }
        }
      }
    }

    // Still past the end of the record: the same snapshot, so the field is not stored again
    TEST_ASSERT (disc->updateTimeDependentInputs(6.0).count("smb")==0);

    // 'Field Origin: Mesh' without a 'File Name' reads the mesh's own file: there is none for an
    // STK2D or an Omega_h mesh
    auto from_mesh_file = [&](Teuchos::ParameterList& req) {
      add_series(req);
      auto& f = req.sublist("Field 7");
      f.set<std::string>("Field Origin","Mesh");
      f.sublist("Time Series").remove("File Name");
    };
    TEST_THROW (create_disc(comm,method,from_mesh_file),std::logic_error);

    // 'Interpolation: Exact': the times where the field is needed must be stored times
    auto exact_series = [&](Teuchos::ParameterList& req) {
      add_series(req);
      req.sublist("Field 7").sublist("Time Series").set<std::string>("Interpolation","Exact");
    };
    auto exact_disc = create_disc(comm,method,exact_series);
    const auto managers = exact_disc->getTimeDependentInputManagers();
    TEST_EQUALITY (managers.size(),std::size_t(1));  // the basal mesh's (its disc is listed twice)
    TEST_NOTHROW (managers[0]->checkExactTimes({0.0,2.0},"test"));
    TEST_THROW (managers[0]->checkExactTimes({0.0,0.5},"test"),std::runtime_error);

    // Errors: misspelled options, and a series with another source (an expression)
    auto bad_option = [&](Teuchos::ParameterList& req) {
      add_series(req);
      req.sublist("Field 7").sublist("Time Series").set<std::string>("Interpolaton","Linear");
    };
    TEST_THROW (create_disc(comm,method,bad_option),std::logic_error);
    auto bad_ts = [&](Teuchos::ParameterList& req) {
      add_series(req);
      req.sublist("Field 7").set<TAS>("Field Expression",{"x"});
    };
    TEST_THROW (create_disc(comm,method,bad_ts),std::logic_error);
  }
}
#endif

#if defined(ALBANY_EXODUS) && defined(ALBANY_STK_SEARCH)
TEUCHOS_UNIT_TEST (TimeDependentInputs, SourceMeshFile)
{
  using namespace Albany;

  auto comm = getDefaultComm();
  const std::string np = "_np" + std::to_string(comm->getSize()) + ".exo";

  // A field that is not linear in x and y: only a mesh with the same nodes gives it exactly
  auto smb_nl = [](const double x, const double y, const double t) {
    const double tc = std::min(std::max(t,0.0),2.0);
    return (tc+1)*(1 + std::sin(3*x)*std::cos(2*y));
  };

  for (const auto& method : basal_methods()) {
    out << " -> basal mesh: " << method << "\n";
    const auto mesh = gather_basal_mesh(comm,method);
    const std::string base = "td_inputs_file_mesh_" + method;

    // The values of 'smb' in the basal elem states at time t, against f
    auto check = [&](const Teuchos::RCP<AbstractDiscretization>& disc, const double t,
                     const std::function<double(double,double)>& f, const std::string& msg) {
      out << "    checking " << msg << " at t=" << t << "\n";
      disc->updateTimeDependentInputs(t);
      auto bdisc = disc->getSideSetDiscretizations().at("basalside");
      auto bmfa  = bdisc->getMeshStruct()->get_field_accessor();
      const auto& bcoords = bdisc->getCoords();
      for (int ws=0; ws<bdisc->getNumWorksets(); ++ws) {
        auto smb_h = bmfa->getElemStates()[ws].at("smb").host();
        for (int ie=0; ie<smb_h.extent_int(0); ++ie) {
          for (int in=0; in<smb_h.extent_int(1); ++in) {
            const double* xy = bcoords[ws][ie][in];
            TEST_FLOATING_EQUALITY (smb_h(ie,in)+10,f(xy[0],xy[1])+10,tol);
          }
        }
      }
    };

    // Grids coarser and finer than the basal mesh, covering it: a field linear in x and y is exact
    const std::vector<std::pair<int,int>> grids = {{1,1},{7,5}};
    for (const auto& g : grids) {
      const std::string file = base + "_grid" + std::to_string(g.first) + np;
      write_grid_series(*comm,file,g.first,g.second,mesh.xmin,mesh.xmax,mesh.ymin,mesh.ymax,smb_ex);
      auto disc = create_disc(comm,method,series_adder(file,"File"));
      for (const double t : {0.5, 1.75, 5.0}) {
        check(disc,t,[t](double x, double y) { return smb_ex(x,y,t); },
              std::to_string(g.first) + "x" + std::to_string(g.second) + " grid");
      }
    }

    // A renumbered copy of the basal mesh (nodes in reverse order, other ids) gives the same
    // values as the basal mesh's own file, for any field
    {
      const std::string same_file = base + "_same" + np;
      const std::string copy_file = base + "_copy" + np;
      write_series(*comm,same_file,mesh.ids,mesh.x,mesh.y,{},smb_nl);
      std::vector<int64_t> copy_ids, copy_triangles;
      std::vector<double> copy_x, copy_y;
      const int64_t n = mesh.ids.size();
      for (int64_t p=0; p<n; ++p) {
        copy_ids.push_back(5000 + 2*p);
        copy_x.push_back(mesh.x[n-1-p]);
        copy_y.push_back(mesh.y[n-1-p]);
      }
      for (const auto v : mesh.triangles) {
        copy_triangles.push_back(n-1-v);
      }
      write_series(*comm,copy_file,copy_ids,copy_x,copy_y,copy_triangles,smb_nl);

      auto disc_same = create_disc(comm,method,series_adder(same_file,"Same"));
      auto disc_copy = create_disc(comm,method,series_adder(copy_file,"File"));
      for (const double t : {0.5, 1.75}) {
        check(disc_same,t,[&](double x, double y) { return smb_nl(x,y,t); },"the basal mesh's file");
        check(disc_copy,t,[&](double x, double y) { return smb_nl(x,y,t); },"a renumbered copy");
      }
    }

    // A grid of the left half only: the basal nodes on the right take the values of the closest
    // point of the grid, on its right edge ('Outside Policy: Nearest', the default)...
    const double xmid = 0.5*(mesh.xmin+mesh.xmax);
    const std::string half_file = base + "_half" + np;
    write_grid_series(*comm,half_file,3,2,mesh.xmin,xmid,mesh.ymin,mesh.ymax,smb_ex);
    auto half_disc = create_disc(comm,method,series_adder(half_file,"File"));
    check(half_disc,1.5,[&](double x, double y) { return smb_ex(std::min(x,xmid),y,1.5); },"a grid of the left half");

    // ... or an error with 'Outside Policy: Error'
    auto set_ts = [](const std::string& file, const std::string& source,
                     const std::function<void(Teuchos::ParameterList&)>& modify) {
      return [=](Teuchos::ParameterList& req) {
        series_adder(file,source)(req);
        modify(req.sublist("Field 7").sublist("Time Series"));
      };
    };
    auto outside_error = [](Teuchos::ParameterList& ts) { ts.set<std::string>("Outside Policy","Error"); };
    TEST_THROW (create_disc(comm,method,set_ts(half_file,"File",outside_error)),std::runtime_error);

    // Invalid options: a 'Source Mesh' other than Same and File, an 'Outside Policy' for a file on
    // the basal mesh or with an invalid value, and a 'Mesh Check Tolerance' for a file mesh
    const std::string grid_file = base + "_grid1" + np;
    auto nothing = [](Teuchos::ParameterList&) {};
    TEST_THROW (create_disc(comm,method,set_ts(grid_file,"Grid",nothing)),std::logic_error);
    TEST_THROW (create_disc(comm,method,set_ts(base + "_same" + np,"Same",outside_error)),std::logic_error);
    auto bad_policy = [](Teuchos::ParameterList& ts) { ts.set<std::string>("Outside Policy","Clamp"); };
    TEST_THROW (create_disc(comm,method,set_ts(grid_file,"File",bad_policy)),std::logic_error);
    auto mesh_check = [](Teuchos::ParameterList& ts) { ts.set<double>("Mesh Check Tolerance",1e-6); };
    TEST_THROW (create_disc(comm,method,set_ts(grid_file,"File",mesh_check)),std::logic_error);
  }
}
#endif

#if defined(ALBANY_OMEGAH) && defined(ALBANY_STK_SEARCH)
TEUCHOS_UNIT_TEST (TimeDependentInputs, Adaptation)
{
  using namespace Albany;

  auto comm = getDefaultComm();

  // The time series of 'smb' on the basal mesh, and on a grid of its own (remapped from the
  // grid after each adaptation)
  std::vector<std::pair<std::string,params_modifier_t>> series;
#ifdef ALBANY_EXODUS
  const std::string np = "_np" + std::to_string(comm->getSize()) + ".exo";
  const std::string file = "td_inputs_smb_adapt" + np;
  write_smb_series(comm,"Omegah",file);
  series.emplace_back("Same",series_adder(file,"Same"));
  const auto mesh = gather_basal_mesh(comm,"Omegah");
  const std::string grid_file = "td_inputs_smb_adapt_grid" + np;
  write_grid_series(*comm,grid_file,5,3,mesh.xmin,mesh.xmax,mesh.ymin,mesh.ymax,smb_ex);
  series.emplace_back("File",series_adder(grid_file,"File"));
#else
  series.emplace_back("none",params_modifier_t());
#endif

  // 'Null Adapt' leaves the mesh unchanged (the remap must be the identity), 'Refine Only'
  // splits the edges (the remap must be exact for fields linear in x and y)
  for (const auto& source_and_adder : series) {
    const auto& add_series = source_and_adder.second;
    for (const std::string knob : {"Null Adapt","Refine Only"}) {
      out << " -> " << knob << ", time series source mesh: " << source_and_adder.first << "\n";
      auto adaptive = [&](Teuchos::ParameterList& basal) {
        auto& adapt_params = basal.sublist("Mesh Adaptivity");
        adapt_params.set<std::string>("Type","Test");
        adapt_params.set<bool>(knob,true);
      };
      auto disc  = create_disc(comm,"Omegah",add_series,adaptive);
      auto bdisc = disc->getSideSetDiscretizations().at("basalside");
      auto bmfa  = bdisc->getMeshStruct()->get_field_accessor();
      auto mfa   = disc->getMeshStruct()->get_field_accessor();

      // By default, all the nodal inputs are remapped from the reference mesh
      auto bmesh = Teuchos::rcp_dynamic_cast<OmegahGenericMesh>(bdisc->getMeshStruct(),true);
      std::set<std::string> expected = {"thickness","surface_height","beta","gamma","stat","param_t","vec"};
#ifdef ALBANY_EXODUS
      expected.insert("smb");
#endif
      TEST_ASSERT (bmesh->getFieldsRemappedFromReference()==expected);

      // All the inputs at time t, in the basal elem states and in the 3d states extruded from them
      auto check = [&](const double t, const std::string& msg) {
        out << "    checking states " << msg << "\n";
        const std::map<std::string,std::function<double(double,double)>> scalars = {
          {"thickness", [](double,double)       { return 1.0; }},
          {"stat",      [](double x,double y)   { return stat_ex(x,y); }},
          {"param_t",   [](double x,double)     { return param_t_ex(x); }},
          {"beta",      [t](double x,double y)  { return beta_ex(x,y,t); }},
          {"gamma",     [t](double,double)      { return gamma_ex(t); }},
#ifdef ALBANY_EXODUS
          {"smb",       [t](double x,double y)  { return smb_ex(x,y,t); }},
#endif
        };
        const auto& bcoords = bdisc->getCoords();
        for (int ws=0; ws<bdisc->getNumWorksets(); ++ws) {
          const auto& bstates = bmfa->getElemStates()[ws];
          for (const auto& [name,f] : scalars) {
            auto v_h = bstates.at(name).host();
            for (int ie=0; ie<v_h.extent_int(0); ++ie) {
              for (int in=0; in<v_h.extent_int(1); ++in) {
                const double* xy = bcoords[ws][ie][in];
                TEST_FLOATING_EQUALITY (v_h(ie,in)+10,f(xy[0],xy[1])+10,tol);
              }
            }
          }
          auto v_h = bstates.at("vec").host();
          for (int ie=0; ie<v_h.extent_int(0); ++ie) {
            for (int in=0; in<v_h.extent_int(1); ++in) {
              const double* xy = bcoords[ws][ie][in];
              for (int j=0; j<vec_dim; ++j) {
                TEST_FLOATING_EQUALITY (v_h(ie,in,j)+10,vec_ex(xy[0],xy[1],t,j)+10,tol);
              }
            }
          }
        }
        const auto& coords = disc->getCoords();
        for (int ws=0; ws<disc->getNumWorksets(); ++ws) {
          auto b3_h = mfa->getElemStates()[ws].at("beta").host();
          auto s3_h = mfa->getElemStates()[ws].at("stat").host();
          for (int ie=0; ie<b3_h.extent_int(0); ++ie) {
            for (int in=0; in<b3_h.extent_int(1); ++in) {
              const double* xyz = coords[ws][ie][in];
              TEST_FLOATING_EQUALITY (b3_h(ie,in)+10,beta_ex(xyz[0],xyz[1],t)+10,tol);
              TEST_FLOATING_EQUALITY (s3_h(ie,in)+10,stat_ex(xyz[0],xyz[1])+10,tol);
            }
          }
        }
      };

      disc->updateTimeDependentInputs(1.5);
      check(1.5,"before adapting");

      const auto num_nodes_before = bdisc->getNodeDOFManager()->vs()->dim();
      auto adapt_data = Teuchos::rcp(new AdaptationData());
      adapt_data->type = AdaptationType::Topology;
      disc->adapt(adapt_data);
      const auto num_nodes_after = bdisc->getNodeDOFManager()->vs()->dim();
      if (knob=="Null Adapt") {
        TEST_EQUALITY (num_nodes_after,num_nodes_before);
      } else {
        TEST_ASSERT (num_nodes_after>num_nodes_before);
      }

      // The adaptation brought the time-dependent inputs to their last time on the new mesh
      check(1.5,"after adapting");

      // The time series interpolate their snapshots on the new mesh
      disc->updateTimeDependentInputs(0.5);
      check(0.5,"at a new time, after adapting");

      // A second adaptation remaps from the reference mesh again
      disc->adapt(adapt_data);
      check(0.5,"after adapting again");
    }
  }

  // 'Transfer On Adaptation'
  auto interpolate = [](const std::string& field) {
    return [field](Teuchos::ParameterList& req) {
      for (int i=0; i<req.get<int>("Number Of Fields"); ++i) {
        auto& f = req.sublist("Field " + std::to_string(i));
        if (f.get<std::string>("Field Name")==field) {
          f.set<std::string>("Transfer On Adaptation","Interpolate From Previous");
        }
      }
    };
  };
  auto adaptive = [](Teuchos::ParameterList& basal) {
    auto& adapt_params = basal.sublist("Mesh Adaptivity");
    adapt_params.set<std::string>("Type","Test");
    adapt_params.set<bool>("Refine Only",true);
  };
  {
    // A static input can be interpolated from the previous mesh instead
    auto disc = create_disc(comm,"Omegah",interpolate("stat"),adaptive);
    auto bmesh = Teuchos::rcp_dynamic_cast<OmegahGenericMesh>(
        disc->getSideSetDiscretizations().at("basalside")->getMeshStruct(),true);
    TEST_ASSERT (bmesh->getFieldsRemappedFromReference().count("stat")==0);
    TEST_ASSERT (bmesh->getFieldsRemappedFromReference().count("thickness")==1);
  }
  // ... but not a time-dependent one, and the value must be valid
  TEST_THROW (create_disc(comm,"Omegah",interpolate("beta"),adaptive),std::logic_error);
  auto bad_value = [](Teuchos::ParameterList& req) {
    req.sublist("Field 4").set<std::string>("Transfer On Adaptation","Remap");
  };
  TEST_THROW (create_disc(comm,"Omegah",bad_value,adaptive),std::logic_error);
}

TEUCHOS_UNIT_TEST (TimeDependentInputs, ReferenceMeshOutput)
{
  using namespace Albany;
  using TAS = Teuchos::Array<std::string>;

  auto comm = getDefaultComm();
  const std::string np = "_np" + std::to_string(comm->getSize());

  // 'Refine Only' adaptation, and some fields written on the reference mesh
  auto with_output = [](const std::function<void(Teuchos::ParameterList&)>& set_output) {
    return [=](Teuchos::ParameterList& basal) {
      auto& adapt_params = basal.sublist("Mesh Adaptivity");
      adapt_params.set<std::string>("Type","Test");
      adapt_params.set<bool>("Refine Only",true);
      set_output(basal.sublist("Reference Mesh Output"));
    };
  };
  auto adapt_data = Teuchos::rcp(new AdaptationData());
  adapt_data->type = AdaptationType::Topology;

#ifdef ALBANY_EXODUS
  {
    // Exodus: the fields at 0.5 (on the reference mesh, not adapted yet), and at 1 and 1.5, after
    // one and two adaptations. A time not after the last one written is skipped.
    const std::string file = "td_inputs_reference_output" + np + ".exo";
    auto exodus_output = [&](Teuchos::ParameterList& out_params) {
      out_params.set<std::string>("File Name",file);
      out_params.set<TAS>("Fields",{"stat","beta","vec"});
      out_params.set<std::string>("Format","Exodus");
    };
    auto disc  = create_disc(comm,"Omegah",{},with_output(exodus_output));
    auto bdisc = disc->getSideSetDiscretizations().at("basalside");
    const auto num_ref_nodes = bdisc->getNodeDOFManager()->vs()->dim();

    disc->updateTimeDependentInputs(0.5);
    disc->writeMeshDatabaseToFile(0.5,true);
    disc->adapt(adapt_data);
    TEST_ASSERT (bdisc->getNodeDOFManager()->vs()->dim()>num_ref_nodes);
    disc->updateTimeDependentInputs(1.0);
    disc->writeMeshDatabaseToFile(1.0,true);
    disc->writeMeshDatabaseToFile(1.0,true);
    disc->adapt(adapt_data);
    disc->updateTimeDependentInputs(1.5);
    disc->writeMeshDatabaseToFile(1.5,true);
    comm->barrier();

    // The file: the reference mesh (ids = vertex globals + 1, and its 8 triangles), and the values
    // there, exact for these linear fields
    const auto info = exodus::readNodalFileInfo(file,true);
    const std::vector<double> times = {0.5, 1.0, 1.5};
    TEST_COMPARE_ARRAYS (info.times,times);
    const std::vector<std::string> vars = {"stat","beta","vec_x","vec_y"};
    TEST_COMPARE_ARRAYS (info.nodal_vars,vars);
    TEST_EQUALITY (info.numNodes(),num_ref_nodes);
    for (int64_t n=0; n<info.numNodes(); ++n) {
      TEST_EQUALITY (info.node_ids[n],n+1);
    }
    TEST_EQUALITY (exodus::readTriangles(file).size(),std::size_t(24));
    for (std::size_t k=0; k<times.size(); ++k) {
      const double t = times[k];
      const auto v = exodus::readNodalVariables(file,k,vars);
      for (int64_t n=0; n<info.numNodes(); ++n) {
        const double x = info.x[n], y = info.y[n];
        TEST_FLOATING_EQUALITY (v[0][n]+10,stat_ex(x,y)+10,tol);
        TEST_FLOATING_EQUALITY (v[1][n]+10,beta_ex(x,y,t)+10,tol);
        TEST_FLOATING_EQUALITY (v[2][n]+10,vec_ex(x,y,t,0)+10,tol);
        TEST_FLOATING_EQUALITY (v[3][n]+10,vec_ex(x,y,t,1)+10,tol);
      }
    }

    // The file can be read back as a time series on the (not adapted) basal mesh: 'beta', between
    // the stored times
    auto read_back = [&](Teuchos::ParameterList& req) {
      series_adder(file,"Same")(req);
      req.sublist("Field 7").sublist("Time Series").set<std::string>("Database Field Name","beta");
    };
    auto disc_back  = create_disc(comm,"Omegah",read_back);
    auto bdisc_back = disc_back->getSideSetDiscretizations().at("basalside");
    disc_back->updateTimeDependentInputs(1.25);
    auto bmfa = bdisc_back->getMeshStruct()->get_field_accessor();
    const auto& bcoords = bdisc_back->getCoords();
    for (int ws=0; ws<bdisc_back->getNumWorksets(); ++ws) {
      auto smb_h = bmfa->getElemStates()[ws].at("smb").host();
      for (int ie=0; ie<smb_h.extent_int(0); ++ie) {
        for (int in=0; in<smb_h.extent_int(1); ++in) {
          const double* xy = bcoords[ws][ie][in];
          TEST_FLOATING_EQUALITY (smb_h(ie,in)+10,beta_ex(xy[0],xy[1],1.25)+10,tol);
        }
      }
    }
  }
#endif

  {
    // VTK, every other output (and the forced ones): 3 of the 5 outputs
    const std::string dir = "td_inputs_reference_output" + np + "_vtk";
    auto vtk_output = [&](Teuchos::ParameterList& out_params) {
      out_params.set<std::string>("File Name",dir);
      out_params.set<TAS>("Fields",{"stat","vec"});
      out_params.set<int>("Write Interval",2);
    };
    auto disc = create_disc(comm,"Omegah",{},with_output(vtk_output));
    for (int k=0; k<4; ++k) {
      disc->updateTimeDependentInputs(0.5*k);
      disc->writeMeshDatabaseToFile(0.5*k,false);
      if (k<2) {
        disc->adapt(adapt_data);
      }
    }
    disc->writeMeshDatabaseToFile(2.0,true);
    comm->barrier();

    int num_steps = 0;
    if (comm->getRank()==0) {
      std::ifstream pvd(dir + "/steps.pvd");
      TEST_ASSERT (pvd.good());
      std::stringstream ss;
      ss << pvd.rdbuf();
      const std::string text = ss.str();
      for (std::size_t pos=text.find("<DataSet"); pos!=std::string::npos; pos=text.find("<DataSet",pos+1)) {
        ++num_steps;
      }
    }
    Teuchos::broadcast(*comm,0,&num_steps);
    TEST_EQUALITY (num_steps,3);
  }

  // Errors: a field that is not on the mesh (when writing), and invalid options
  auto set = [&](const std::string& key, const std::string& value) {
    const std::string dir = "td_inputs_reference_output" + np + "_errors";
    return [=](Teuchos::ParameterList& out_params) {
      out_params.set<std::string>("File Name",dir);
      out_params.set<TAS>("Fields",{"stat"});
      if (key=="Fields") {
        out_params.set<TAS>("Fields",{value});
      } else if (not key.empty()) {
        out_params.set<std::string>(key,value);
      }
    };
  };
  auto bad_field = create_disc(comm,"Omegah",{},with_output(set("Fields","no_such_field")));
  TEST_THROW (bad_field->writeMeshDatabaseToFile(0.0,true),std::runtime_error);
  TEST_THROW (create_disc(comm,"Omegah",{},with_output(set("Format","NetCDF"))),std::logic_error);
  TEST_THROW (create_disc(comm,"Omegah",{},with_output(set("Fromat","VTK"))),std::logic_error);
  TEST_THROW (create_disc(comm,"Omegah",{},with_output(set("File Name",""))),std::logic_error);
}
#elif defined(ALBANY_OMEGAH)
TEUCHOS_UNIT_TEST (TimeDependentInputs, AdaptationNeedsStkSearch)
{
  // Without STK search, the inputs can't be remapped from the reference mesh after an adaptation
  auto comm = Albany::getDefaultComm();
  auto adaptive = [](Teuchos::ParameterList& basal) {
    auto& adapt_params = basal.sublist("Mesh Adaptivity");
    adapt_params.set<std::string>("Type","Test");
    adapt_params.set<bool>("Refine Only",true);
  };
  TEST_THROW (create_disc(comm,"Omegah",{},adaptive),std::logic_error);
}
#endif
