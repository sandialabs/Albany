//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_ExodusNodalIO.hpp"

#include <exodusII.h>

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace Albany {
namespace exodus {

namespace {

std::string lower (std::string s) {
  std::transform(s.begin(),s.end(),s.begin(),[](unsigned char c) { return std::tolower(c); });
  return s;
}

[[noreturn]] void fail (const std::string& file_name, const std::string& what, const int err = 0) {
  std::ostringstream msg;
  msg << "Error! " << what << "\n"
      << "  - file: " << file_name << "\n";
  if (err!=0) {
    msg << "  - Exodus error: " << ex_strerror(err) << " (" << err << ")\n";
  }
  throw std::runtime_error(msg.str());
}

void check (const int ierr, const std::string& file_name, const std::string& what) {
  if (ierr<0) {
    fail(file_name,what,ierr);
  }
}

// Open/close a file, closing it also if an exception is thrown
class ExodusFile
{
public:
  // create: create the file (with the extra ex_create mode flags create_mode), or open an
  // existing one, for reading, or for writing if write is true
  ExodusFile (const std::string& file_name, const bool create, const int create_mode = 0,
              const bool write = false)
   : m_name (file_name)
  {
    int cpu_ws = sizeof(double);
    int io_ws  = create ? static_cast<int>(sizeof(double)) : 0;
    if (create) {
      m_id = ex_create(file_name.c_str(), EX_CLOBBER | EX_ALL_INT64_API | create_mode, &cpu_ws, &io_ws);
    } else {
      float version = 0;
      m_id = ex_open(file_name.c_str(), (write ? EX_WRITE : EX_READ) | EX_ALL_INT64_API, &cpu_ws, &io_ws, &version);
    }
    if (m_id<0) {
      fail(file_name, create ? "Could not create the Exodus file." : "Could not open the Exodus file.", m_id);
    }
  }

  ~ExodusFile () {
    if (m_id>=0) {
      ex_close(m_id);
    }
  }

  ExodusFile (const ExodusFile&) = delete;
  ExodusFile& operator= (const ExodusFile&) = delete;

  int id () const { return m_id; }
  const std::string& name () const { return m_name; }

private:
  std::string m_name;
  int         m_id = -1;
};

std::vector<std::string> readNodalVarNames (const ExodusFile& f)
{
  int num_vars = 0;
  check(ex_get_variable_param(f.id(),EX_NODAL,&num_vars), f.name(), "Could not read the number of nodal variables.");

  std::vector<std::string> names;
  if (num_vars>0) {
    // Names longer than the default (32) would be truncated otherwise
    const int len = std::max<int>(ex_inquire_int(f.id(),EX_INQ_DB_MAX_USED_NAME_LENGTH),1);
    check(ex_set_max_name_length(f.id(),len), f.name(), "Could not set the name length.");

    std::vector<std::vector<char>> buffers(num_vars,std::vector<char>(len+1,'\0'));
    std::vector<char*> ptrs(num_vars);
    for (int i=0; i<num_vars; ++i) {
      ptrs[i] = buffers[i].data();
    }
    check(ex_get_variable_names(f.id(),EX_NODAL,num_vars,ptrs.data()), f.name(), "Could not read the nodal variable names.");
    for (const auto& b : buffers) {
      names.emplace_back(b.data());
    }
  }
  return names;
}

} // anonymous namespace

NodalFileInfo readNodalFileInfo (const std::string& file_name, const bool read_coords)
{
  ExodusFile f(file_name,false);
  NodalFileInfo info;

  info.num_dim = ex_inquire_int(f.id(),EX_INQ_DIM);
  const int64_t num_nodes = ex_inquire_int(f.id(),EX_INQ_NODES);
  if (info.num_dim<0 or num_nodes<0) {
    fail(file_name,"Could not read the number of dimensions and nodes.");
  }

  // Node ids (Exodus returns 1..N if the file has no id map)
  info.node_ids.resize(num_nodes);
  if (num_nodes>0) {
    check(ex_get_id_map(f.id(),EX_NODE_MAP,info.node_ids.data()), file_name, "Could not read the node id map.");
  }

  if (read_coords and num_nodes>0) {
    info.x.resize(num_nodes);
    if (info.num_dim>1) info.y.resize(num_nodes);
    if (info.num_dim>2) info.z.resize(num_nodes);
    check(ex_get_coord(f.id(), info.x.data(),
                       info.num_dim>1 ? info.y.data() : nullptr,
                       info.num_dim>2 ? info.z.data() : nullptr),
          file_name, "Could not read the node coordinates.");
  }

  const int num_times = ex_inquire_int(f.id(),EX_INQ_TIME);
  if (num_times<0) {
    fail(file_name,"Could not read the number of time steps.");
  }
  info.times.resize(num_times);
  if (num_times>0) {
    check(ex_get_all_times(f.id(),info.times.data()), file_name, "Could not read the times.");
  }

  info.nodal_vars = readNodalVarNames(f);
  return info;
}

std::vector<std::string>
nodalComponentNames (const std::vector<std::string>& file_vars,
                     const std::string& base,
                     const int num_components)
{
  if (num_components<1) {
    throw std::invalid_argument("Error! Invalid number of components (" + std::to_string(num_components) +
                                ") for nodal field '" + base + "'.\n");
  }

  // Look up a name ignoring case; return it as spelled in the file, or "" if missing
  auto find = [&](const std::string& name) -> std::string {
    const auto lname = lower(name);
    for (const auto& v : file_vars) {
      if (lower(v)==lname) {
        return v;
      }
    }
    return "";
  };

  std::vector<std::vector<std::string>> conventions;
  if (num_components==1) {
    conventions.push_back({base});
  } else {
    if (num_components<=3) {
      const char* xyz[] = {"_x","_y","_z"};
      conventions.emplace_back();
      for (int c=0; c<num_components; ++c) {
        conventions.back().push_back(base + xyz[c]);
      }
    }
    conventions.emplace_back();
    for (int c=0; c<num_components; ++c) {
      conventions.back().push_back(base + "_" + std::to_string(c+1));
    }
    const int width = std::to_string(num_components).size();
    if (width>1) {
      conventions.emplace_back();
      for (int c=0; c<num_components; ++c) {
        const auto num = std::to_string(c+1);
        conventions.back().push_back(base + "_" + std::string(width-num.size(),'0') + num);
      }
    }
  }

  for (const auto& names : conventions) {
    std::vector<std::string> found;
    for (const auto& n : names) {
      const auto v = find(n);
      if (v.empty()) {
        break;
      }
      found.push_back(v);
    }
    if (found.size()==names.size()) {
      return found;
    }
  }

  std::ostringstream msg;
  msg << "Error! Could not find the nodal variable" << (num_components>1 ? "s" : "")
      << " of field '" << base << "' (" << num_components << " component" << (num_components>1 ? "s" : "") << ").\n"
      << "  - names tried:";
  for (const auto& names : conventions) {
    msg << " [";
    for (std::size_t i=0; i<names.size(); ++i) {
      msg << (i>0 ? ", " : "") << names[i];
    }
    msg << "]";
  }
  msg << "\n  - nodal variables in the file:";
  for (const auto& v : file_vars) {
    msg << " " << v;
  }
  msg << "\n";
  throw std::runtime_error(msg.str());
}

std::vector<int64_t> readTriangles (const std::string& file_name)
{
  ExodusFile f(file_name,false);

  const int64_t num_nodes  = ex_inquire_int(f.id(),EX_INQ_NODES);
  const int64_t num_blocks = ex_inquire_int(f.id(),EX_INQ_ELEM_BLK);
  if (num_nodes<0 or num_blocks<0) {
    fail(file_name,"Could not read the number of nodes and element blocks.");
  }
  std::vector<int64_t> block_ids(num_blocks);
  if (num_blocks>0) {
    check(ex_get_ids(f.id(),EX_ELEM_BLOCK,block_ids.data()), file_name, "Could not read the element block ids.");
  }

  std::vector<int64_t> triangles;
  for (const auto id : block_ids) {
    ex_block block {};
    block.id   = id;
    block.type = EX_ELEM_BLOCK;
    check(ex_get_block_param(f.id(),&block), file_name,
          "Could not read the parameters of element block " + std::to_string(id) + ".");
    if (block.num_entry==0) {
      continue;
    }
    // TRI3, TRIANGLE, TRISHELL3, ... (3 nodes, so not a 3-node bar)
    const std::string topology = block.topology;
    if (block.num_nodes_per_entry!=3 or lower(topology).rfind("tri",0)!=0) {
      fail(file_name,"Element block " + std::to_string(id) + " has elements of type '" + topology + "' (" +
                     std::to_string(block.num_nodes_per_entry) + " nodes): only triangles are supported.");
    }

    std::vector<int64_t> conn(3*block.num_entry);
    check(ex_get_conn(f.id(),EX_ELEM_BLOCK,id,conn.data(),nullptr,nullptr), file_name,
          "Could not read the connectivity of element block " + std::to_string(id) + ".");
    for (const auto n : conn) {
      if (n<1 or n>num_nodes) {
        fail(file_name,"Element block " + std::to_string(id) + " has an invalid node (" + std::to_string(n) +
                       "; the file has " + std::to_string(num_nodes) + " nodes).");
      }
      triangles.push_back(n-1);
    }
  }
  if (triangles.empty()) {
    fail(file_name,"The file has no elements: its mesh can't be used ('Source Mesh: File' needs triangles).");
  }
  return triangles;
}

std::vector<std::vector<double>>
readNodalVariables (const std::string& file_name,
                    const int step,
                    const std::vector<std::string>& var_names)
{
  ExodusFile f(file_name,false);

  const int num_times = ex_inquire_int(f.id(),EX_INQ_TIME);
  if (step<0 or step>=num_times) {
    fail(file_name,"Invalid time step " + std::to_string(step) + " (the file has " +
                   std::to_string(num_times) + " time steps).");
  }
  const int64_t num_nodes = ex_inquire_int(f.id(),EX_INQ_NODES);

  // Indices (1-based) of the requested variables
  const auto file_vars = readNodalVarNames(f);
  std::vector<std::vector<double>> values;
  for (const auto& name : var_names) {
    auto it = std::find(file_vars.begin(),file_vars.end(),name);
    if (it==file_vars.end()) {
      fail(file_name,"Nodal variable '" + name + "' not found.");
    }
    const int var_index = static_cast<int>(it-file_vars.begin()) + 1;

    values.emplace_back(num_nodes);
    if (num_nodes>0) {
      check(ex_get_var(f.id(),step+1,EX_NODAL,var_index,1,num_nodes,values.back().data()),
            file_name, "Could not read nodal variable '" + name + "' at time step " + std::to_string(step) + ".");
    }
  }
  return values;
}

void createNodalTimeSeries (const std::string& file_name,
                            const int num_dim,
                            const std::vector<int64_t>& node_ids,
                            const std::vector<double>& x,
                            const std::vector<double>& y,
                            const std::vector<double>& z,
                            const std::vector<std::string>& var_names,
                            const std::vector<int64_t>& triangles)
{
  const auto num_nodes = node_ids.size();
  if (num_dim<1 or num_dim>3 or x.size()!=num_nodes or
      (num_dim>1 and y.size()!=num_nodes) or (num_dim>2 and z.size()!=num_nodes)) {
    throw std::invalid_argument("Error! Inconsistent dimension, node ids and coordinates for file '" + file_name + "'.\n");
  }
  const int64_t num_tris = triangles.size()/3;
  if (triangles.size()%3!=0 or (num_tris>0 and num_dim<2)) {
    throw std::invalid_argument("Error! Triangles need 3 nodes each and at least 2 dimensions, for file '" + file_name + "'.\n");
  }
  for (const auto n : triangles) {
    if (n<0 or n>=static_cast<int64_t>(num_nodes)) {
      throw std::invalid_argument("Error! Invalid node (" + std::to_string(n) + ") in the triangles, for file '" + file_name + "'.\n");
    }
  }

  // Ids that don't fit in 32 bits need 64-bit integers in the file
  int64_t max_id = 0;
  for (const auto id : node_ids) {
    max_id = std::max(max_id,id);
  }
  const int create_mode = max_id>std::numeric_limits<int32_t>::max() ? EX_ALL_INT64_DB : 0;

  ExodusFile f(file_name,true,create_mode);
  check(ex_put_init(f.id(),"Albany nodal time series",num_dim,num_nodes,num_tris,num_tris>0 ? 1 : 0,0,0),
        file_name, "Could not write the file header.");
  check(ex_put_coord(f.id(), x.data(), num_dim>1 ? y.data() : nullptr, num_dim>2 ? z.data() : nullptr),
        file_name, "Could not write the node coordinates.");
  check(ex_put_id_map(f.id(),EX_NODE_MAP,node_ids.data()), file_name, "Could not write the node id map.");

  if (num_tris>0) {
    check(ex_put_block(f.id(),EX_ELEM_BLOCK,1,"TRI3",num_tris,3,0,0,0), file_name, "Could not write the element block.");
    std::vector<int64_t> conn(triangles);
    for (auto& n : conn) {
      n += 1;
    }
    check(ex_put_conn(f.id(),EX_ELEM_BLOCK,1,conn.data(),nullptr,nullptr), file_name, "Could not write the triangles.");
  }

  const int num_vars = var_names.size();
  if (num_vars>0) {
    int len = 0;
    for (const auto& n : var_names) {
      len = std::max<int>(len,n.size());
    }
    check(ex_set_max_name_length(f.id(),len), file_name, "Could not set the name length.");
    check(ex_put_variable_param(f.id(),EX_NODAL,num_vars), file_name, "Could not write the number of nodal variables.");
    std::vector<char*> ptrs;
    for (const auto& n : var_names) {
      ptrs.push_back(const_cast<char*>(n.c_str()));
    }
    check(ex_put_variable_names(f.id(),EX_NODAL,num_vars,ptrs.data()), file_name, "Could not write the nodal variable names.");
  }
}

void writeNodalTimeStep (const std::string& file_name,
                         const int step,
                         const double time,
                         const std::vector<std::vector<double>>& values)
{
  ExodusFile f(file_name,false,0,true);

  const int num_times = ex_inquire_int(f.id(),EX_INQ_TIME);
  if (step<0 or step>num_times) {
    fail(file_name,"Invalid time step " + std::to_string(step) + " to write (the file has " +
                   std::to_string(num_times) + " time steps).");
  }
  int num_vars = 0;
  check(ex_get_variable_param(f.id(),EX_NODAL,&num_vars), file_name, "Could not read the number of nodal variables.");
  const int64_t num_nodes = ex_inquire_int(f.id(),EX_INQ_NODES);
  if (static_cast<int>(values.size())!=num_vars) {
    fail(file_name,"Wrong number of variables (" + std::to_string(values.size()) + ") to write at time step " +
                   std::to_string(step) + ": the file has " + std::to_string(num_vars) + ".");
  }

  check(ex_put_time(f.id(),step+1,&time), file_name, "Could not write the time of step " + std::to_string(step) + ".");
  for (int i=0; i<num_vars; ++i) {
    if (static_cast<int64_t>(values[i].size())!=num_nodes) {
      fail(file_name,"Wrong number of values (" + std::to_string(values[i].size()) + ") for variable " +
                     std::to_string(i) + " at time step " + std::to_string(step) + ": the file has " +
                     std::to_string(num_nodes) + " nodes.");
    }
    check(ex_put_var(f.id(),step+1,EX_NODAL,i+1,1,num_nodes,values[i].data()),
          file_name, "Could not write variable " + std::to_string(i) + " at time step " + std::to_string(step) + ".");
  }
}

void writeNodalTimeSeries (const std::string& file_name,
                           const int num_dim,
                           const std::vector<int64_t>& node_ids,
                           const std::vector<double>& x,
                           const std::vector<double>& y,
                           const std::vector<double>& z,
                           const std::vector<double>& times,
                           const std::vector<std::string>& var_names,
                           const std::vector<std::vector<std::vector<double>>>& values,
                           const std::vector<int64_t>& triangles)
{
  if (values.size()!=times.size()) {
    throw std::invalid_argument("Error! The values must have one entry per time, for file '" + file_name + "'.\n");
  }
  for (std::size_t k=0; k<times.size(); ++k) {
    if (values[k].size()!=var_names.size()) {
      throw std::invalid_argument("Error! Wrong number of variables at time step " + std::to_string(k) +
                                  ", for file '" + file_name + "'.\n");
    }
    for (std::size_t i=0; i<var_names.size(); ++i) {
      if (values[k][i].size()!=node_ids.size()) {
        throw std::invalid_argument("Error! Wrong number of values for variable '" + var_names[i] +
                                    "' at time step " + std::to_string(k) + ", for file '" + file_name + "'.\n");
      }
    }
  }

  createNodalTimeSeries(file_name,num_dim,node_ids,x,y,z,var_names,triangles);
  for (std::size_t k=0; k<times.size(); ++k) {
    writeNodalTimeStep(file_name,k,times[k],values[k]);
  }
}

} // namespace exodus
} // namespace Albany
