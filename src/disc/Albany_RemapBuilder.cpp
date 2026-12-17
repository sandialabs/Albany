//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_RemapBuilder.hpp"

#include <stk_search/BoundingBox.hpp>
#include <stk_search/CoarseSearch.hpp>
#include <stk_search/IdentProc.hpp>
#include <stk_search/SearchMethod.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace Albany {
namespace remap {

namespace {

using IdentProc   = stk::search::IdentProc<std::uint64_t,int>;
using SearchPoint = stk::search::Point<double>;
using SearchBox   = stk::search::Box<double>;

constexpr int max_dim = 2;

// An element, as shipped to the ranks of the points that may be in it
struct ElemRecord {
  gid_type gid = -1;
  gid_type vert_gids[max_dim+1] = {};
  double   coords[max_dim+1][max_dim] = {};
  double   h = 0;   // diameter
};

double diameter (const ElemRecord& e, const int dim)
{
  double h = 0;
  for (int i=0; i<=dim; ++i) {
    for (int j=i+1; j<=dim; ++j) {
      double d2 = 0;
      for (int k=0; k<dim; ++k) {
        const double d = e.coords[i][k] - e.coords[j][k];
        d2 += d*d;
      }
      h = std::max(h,std::sqrt(d2));
    }
  }
  return h;
}

// The closest point of an element to a query point: its barycentric coordinates in the
// element, and its distance to the query point
struct Closest {
  double lambda[max_dim+1] = {};
  double distance = std::numeric_limits<double>::max();
};

Closest closestOnSegment (const double* p, const double* a, const double* b, const int dim)
{
  double ab2 = 0, ap_ab = 0;
  for (int k=0; k<dim; ++k) {
    const double ab = b[k] - a[k];
    ab2   += ab*ab;
    ap_ab += (p[k]-a[k])*ab;
  }
  double t = ab2>0 ? ap_ab/ab2 : 0.0;
  t = std::min(std::max(t,0.0),1.0);

  Closest c;
  double d2 = 0;
  for (int k=0; k<dim; ++k) {
    const double x = a[k] + t*(b[k]-a[k]);
    d2 += (p[k]-x)*(p[k]-x);
  }
  c.distance = std::sqrt(d2);
  c.lambda[0] = 1-t;
  c.lambda[1] = t;
  return c;
}

Closest closestPoint (const double* p, const ElemRecord& e, const int dim)
{
  if (dim==1) {
    return closestOnSegment(p,e.coords[0],e.coords[1],1);
  }

  // Triangle: barycentric coordinates of p, if the triangle is not degenerate
  const double* a = e.coords[0];
  const double* b = e.coords[1];
  const double* c = e.coords[2];
  const double v0x = b[0]-a[0], v0y = b[1]-a[1];
  const double v1x = c[0]-a[0], v1y = c[1]-a[1];
  const double det = v0x*v1y - v1x*v0y;
  if (std::fabs(det) > 1e-14*e.h*e.h) {
    const double px = p[0]-a[0], py = p[1]-a[1];
    const double l1 = (px*v1y - v1x*py)/det;
    const double l2 = (v0x*py - px*v0y)/det;
    const double l0 = 1 - l1 - l2;
    if (l0>=0 and l1>=0 and l2>=0) {
      Closest in;
      in.lambda[0] = l0;
      in.lambda[1] = l1;
      in.lambda[2] = l2;
      in.distance = 0;
      return in;
    }
  }

  // Outside (or degenerate): the closest point is on an edge
  Closest best;
  for (int i=0; i<3; ++i) {
    const int j = (i+1)%3;
    const auto s = closestOnSegment(p,e.coords[i],e.coords[j],2);
    if (s.distance<best.distance) {
      best = Closest();
      best.distance = s.distance;
      best.lambda[i] = s.lambda[0];
      best.lambda[j] = s.lambda[1];
    }
  }
  return best;
}

// Throw on all ranks if any rank has an error (msg not empty on that rank)
void throwIfAnyError (const std::string& msg, MPI_Comm comm)
{
  int local = msg.empty() ? 0 : 1;
  int global = 0;
  MPI_Allreduce(&local,&global,1,MPI_INT,MPI_MAX,comm);
  if (global!=0) {
    throw std::runtime_error(msg.empty() ? std::string("Error! RemapBuilder failed on another rank.\n") : msg);
  }
}

// The candidate elements of some of the query points, shipped to this rank
struct Candidates {
  std::vector<ElemRecord> elems;
  std::vector<std::vector<int>> of_point;  // for each searched point, indices in elems
};

// Find the elements whose bounding box, padded by padding[e], contains each of the points
// pts (indices of local query points), and ship them to the rank of the points
Candidates searchCandidates (const std::vector<ElemRecord>& local_elems,
                             const std::vector<double>& padding,
                             const QueryPoints& targets,
                             const std::vector<int>& pts,
                             const int dim,
                             MPI_Comm comm)
{
  int rank, size;
  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&size);

  // STK search works in 3d: unused coordinates are 0 for the points, [-1,1] for the boxes
  std::vector<std::pair<SearchPoint,IdentProc>> domain;
  domain.reserve(pts.size());
  for (std::size_t i=0; i<pts.size(); ++i) {
    const double* x = &targets.coords[dim*pts[i]];
    domain.emplace_back(SearchPoint(x[0], dim>1 ? x[1] : 0.0, 0.0), IdentProc(i,rank));
  }

  std::vector<std::pair<SearchBox,IdentProc>> range;
  range.reserve(local_elems.size());
  for (std::size_t ie=0; ie<local_elems.size(); ++ie) {
    const auto& e = local_elems[ie];
    double lo[3] = {-1,-1,-1}, hi[3] = {1,1,1};
    for (int k=0; k<dim; ++k) {
      lo[k] = hi[k] = e.coords[0][k];
      for (int v=1; v<=dim; ++v) {
        lo[k] = std::min(lo[k],e.coords[v][k]);
        hi[k] = std::max(hi[k],e.coords[v][k]);
      }
      lo[k] -= padding[ie];
      hi[k] += padding[ie];
    }
    range.emplace_back(SearchBox(lo[0],lo[1],lo[2],hi[0],hi[1],hi[2]), IdentProc(ie,rank));
  }

  // Both the rank of the point and the rank of the element get each pair
  std::vector<std::pair<IdentProc,IdentProc>> pairs;
  stk::search::coarse_search(domain, range, stk::search::KDTREE, comm, pairs,
                             /* enforceSearchResultSymmetry = */ true);

  // Ship each element once to each rank that has a point in its box
  std::vector<std::vector<std::uint64_t>> to_send(size);
  for (const auto& pr : pairs) {
    if (pr.second.proc()==rank) {
      to_send[pr.first.proc()].push_back(pr.second.id());
    }
  }
  std::vector<int> send_counts(size), recv_counts(size);
  for (int p=0; p<size; ++p) {
    auto& v = to_send[p];
    std::sort(v.begin(),v.end());
    v.erase(std::unique(v.begin(),v.end()),v.end());
    send_counts[p] = v.size();
  }
  MPI_Alltoall(send_counts.data(),1,MPI_INT,recv_counts.data(),1,MPI_INT,comm);

  // Per element: [owner-local index, gid, vertex gids] and the vertex coordinates
  const int nv = dim+1;
  const int ni = 2 + nv;
  const int nd = nv*dim;
  std::vector<int> si_counts(size), si_displs(size), sd_counts(size), sd_displs(size);
  std::vector<int> ri_counts(size), ri_displs(size), rd_counts(size), rd_displs(size);
  int si = 0, sd = 0, ri = 0, rd = 0;
  for (int p=0; p<size; ++p) {
    si_counts[p] = ni*send_counts[p];  si_displs[p] = si;  si += si_counts[p];
    sd_counts[p] = nd*send_counts[p];  sd_displs[p] = sd;  sd += sd_counts[p];
    ri_counts[p] = ni*recv_counts[p];  ri_displs[p] = ri;  ri += ri_counts[p];
    rd_counts[p] = nd*recv_counts[p];  rd_displs[p] = rd;  rd += rd_counts[p];
  }
  std::vector<long long> send_i(si), recv_i(ri);
  std::vector<double> send_d(sd), recv_d(rd);
  for (int p=0; p<size; ++p) {
    long long* bi = send_i.data() + si_displs[p];
    double*    bd = send_d.data() + sd_displs[p];
    for (auto lid : to_send[p]) {
      const auto& e = local_elems[lid];
      *bi++ = static_cast<long long>(lid);
      *bi++ = e.gid;
      for (int v=0; v<nv; ++v) {
        *bi++ = e.vert_gids[v];
        for (int k=0; k<dim; ++k) {
          *bd++ = e.coords[v][k];
        }
      }
    }
  }
  MPI_Alltoallv(send_i.data(),si_counts.data(),si_displs.data(),MPI_LONG_LONG,
                recv_i.data(),ri_counts.data(),ri_displs.data(),MPI_LONG_LONG,comm);
  MPI_Alltoallv(send_d.data(),sd_counts.data(),sd_displs.data(),MPI_DOUBLE,
                recv_d.data(),rd_counts.data(),rd_displs.data(),MPI_DOUBLE,comm);

  Candidates c;
  std::map<std::pair<int,std::uint64_t>,int> rec_of_key;  // (owner rank, owner-local index)
  for (int p=0; p<size; ++p) {
    const long long* bi = recv_i.data() + ri_displs[p];
    const double*    bd = recv_d.data() + rd_displs[p];
    for (int n=0; n<recv_counts[p]; ++n) {
      ElemRecord e;
      const auto lid = static_cast<std::uint64_t>(*bi++);
      e.gid = *bi++;
      for (int v=0; v<nv; ++v) {
        e.vert_gids[v] = *bi++;
        for (int k=0; k<dim; ++k) {
          e.coords[v][k] = *bd++;
        }
      }
      e.h = diameter(e,dim);
      rec_of_key[std::make_pair(p,lid)] = c.elems.size();
      c.elems.push_back(e);
    }
  }

  c.of_point.resize(pts.size());
  for (const auto& pr : pairs) {
    if (pr.first.proc()==rank) {
      const auto key = std::make_pair(pr.second.proc(),pr.second.id());
      c.of_point[pr.first.id()].push_back(rec_of_key.at(key));
    }
  }
  for (auto& v : c.of_point) {
    std::sort(v.begin(),v.end());
    v.erase(std::unique(v.begin(),v.end()),v.end());
  }
  return c;
}

// The element chosen for a point
struct Choice {
  int elem = -1;           // index in the candidates' elems
  Closest closest;
  PointStatus status = PointStatus::Outside;
};

// Among the candidates of a point: the element containing it with the smallest gid; else the
// near element closest to it; else the closest element (Outside). Ties by the smallest gid.
Choice choose (const double* x, const std::vector<int>& cands,
               const std::vector<ElemRecord>& elems, const RemapOptions& opts, const int dim)
{
  Choice inside, other;
  for (const int ie : cands) {
    const auto& e = elems[ie];
    const auto c = closestPoint(x,e,dim);
    if (c.distance<=opts.search_tolerance*e.h) {
      if (inside.elem<0 or e.gid<elems[inside.elem].gid) {
        inside.elem = ie;
        inside.closest = c;
      }
    } else if (other.elem<0 or c.distance<other.closest.distance or
               (c.distance==other.closest.distance and e.gid<elems[other.elem].gid)) {
      other.elem = ie;
      other.closest = c;
    }
  }
  if (inside.elem>=0) {
    inside.status = PointStatus::Inside;
    return inside;
  }
  if (other.elem>=0) {
    const auto& e = elems[other.elem];
    other.status = other.closest.distance<=opts.near_tolerance*e.h ? PointStatus::Near
                                                                     : PointStatus::Outside;
  }
  return other;
}

} // anonymous namespace

StatusCounts countStatus (const RemapWeights& w, MPI_Comm comm)
{
  long long local[3] = {0,0,0};
  for (const auto s : w.status) {
    ++local[static_cast<int>(s)];
  }
  long long global[3];
  MPI_Allreduce(local,global,3,MPI_LONG_LONG,MPI_SUM,comm);
  StatusCounts c;
  c.inside  = global[0];
  c.near    = global[1];
  c.outside = global[2];
  return c;
}

RemapWeights buildP1Weights (const SimplexMeshGeometry& source,
                             const QueryPoints& targets,
                             const RemapOptions& opts,
                             MPI_Comm comm)
{
  static_assert(sizeof(gid_type)==sizeof(long long), "gid_type must match MPI_LONG_LONG");

  const int dim = source.dim;

  // Check the inputs on all ranks before any collective search
  {
    std::ostringstream err;
    if (dim<1 or dim>max_dim) {
      err << "Error! RemapBuilder supports 1d and 2d simplex meshes only (dim = " << dim << ").\n";
    } else if (targets.dim!=dim) {
      err << "Error! The query points (dim " << targets.dim << ") and the source mesh (dim "
          << dim << ") have different dimensions.\n";
    } else if (source.coords.size()!=dim*source.vert_gids.size() or
               source.elem_verts.size()!=(dim+1)*source.elem_gids.size()) {
      err << "Error! Inconsistent sizes in the source mesh geometry.\n";
    } else if (targets.coords.size()!=dim*targets.gids.size()) {
      err << "Error! Inconsistent sizes of the query points.\n";
    } else if (not (opts.search_tolerance>=0) or not (opts.near_tolerance>=0)) {
      err << "Error! The search and near tolerances must be nonnegative.\n";
    } else {
      const int nverts = source.vert_gids.size();
      for (const int v : source.elem_verts) {
        if (v<0 or v>=nverts) {
          err << "Error! Invalid local vertex id (" << v << ") in the source mesh elements.\n";
          break;
        }
      }
    }
    throwIfAnyError(err.str(),comm);
  }

  RemapOptions o = opts;
  o.near_tolerance = std::max(o.near_tolerance,o.search_tolerance);

  // The local source elements
  const int nv = dim+1;
  std::vector<ElemRecord> elems(source.elem_gids.size());
  double h_max = 0;
  for (std::size_t ie=0; ie<elems.size(); ++ie) {
    auto& e = elems[ie];
    e.gid = source.elem_gids[ie];
    for (int v=0; v<nv; ++v) {
      const int lv = source.elem_verts[nv*ie+v];
      e.vert_gids[v] = source.vert_gids[lv];
      for (int k=0; k<dim; ++k) {
        e.coords[v][k] = source.coords[dim*lv+k];
      }
    }
    e.h = diameter(e,dim);
    h_max = std::max(h_max,e.h);
  }
  double global_h_max = 0;
  MPI_Allreduce(&h_max,&global_h_max,1,MPI_DOUBLE,MPI_MAX,comm);
  long long nelems = elems.size(), global_nelems = 0;
  MPI_Allreduce(&nelems,&global_nelems,1,MPI_LONG_LONG,MPI_SUM,comm);
  throwIfAnyError(global_nelems==0 ? "Error! The source mesh of the remap has no elements.\n" : "",comm);

  const int npts = targets.gids.size();
  RemapWeights w;
  w.num_cols_per_row = nv;
  w.row_gids = targets.gids;
  w.col_gids.assign(nv*npts,-1);
  w.vals.assign(nv*npts,0.0);
  w.status.assign(npts,PointStatus::Outside);
  w.source_elem.assign(npts,-1);
  w.h_source.assign(npts,0.0);
  w.distance.assign(npts,0.0);

  auto store = [&](const int ip, const Choice& ch, const std::vector<ElemRecord>& recs) {
    const auto& e = recs[ch.elem];
    for (int v=0; v<nv; ++v) {
      w.col_gids[nv*ip+v] = e.vert_gids[v];
      w.vals[nv*ip+v] = ch.closest.lambda[v];
    }
    w.status[ip] = ch.status;
    w.source_elem[ip] = e.gid;
    w.h_source[ip] = e.h;
    w.distance[ip] = ch.closest.distance;
  };

  // Pass 0: boxes padded by the near tolerance, so that every element containing a point, or
  // near it, is a candidate
  std::vector<int> unresolved;
  {
    std::vector<int> all(npts);
    for (int i=0; i<npts; ++i) {
      all[i] = i;
    }
    std::vector<double> padding(elems.size());
    for (std::size_t ie=0; ie<elems.size(); ++ie) {
      padding[ie] = o.near_tolerance*elems[ie].h;
    }
    const auto cands = searchCandidates(elems,padding,targets,all,dim,comm);
    for (int i=0; i<npts; ++i) {
      const auto ch = choose(&targets.coords[dim*i],cands.of_point[i],cands.elems,o,dim);
      if (ch.elem>=0 and ch.status!=PointStatus::Outside) {
        store(i,ch,cands.elems);
      } else {
        unresolved.push_back(i);
      }
    }
  }

  long long num_unresolved = unresolved.size(), global_unresolved = 0;
  MPI_Allreduce(&num_unresolved,&global_unresolved,1,MPI_LONG_LONG,MPI_SUM,comm);
  if (global_unresolved==0) {
    return w;
  }

  if (o.outside_policy==OutsidePolicy::Error) {
    std::ostringstream err;
    if (not unresolved.empty()) {
      err << "Error! " << global_unresolved << " point(s) are outside the source mesh of the remap,\n"
          << "  by more than " << o.near_tolerance << " times the size of the closest element"
          << " ('Outside Policy: Error'). On this rank:\n";
      for (std::size_t n=0; n<std::min<std::size_t>(unresolved.size(),5); ++n) {
        const int i = unresolved[n];
        err << "   - point " << targets.gids[i] << " at (";
        for (int k=0; k<dim; ++k) {
          err << (k>0 ? ", " : "") << targets.coords[dim*i+k];
        }
        err << ")\n";
      }
    }
    throwIfAnyError(err.str(),comm);
  }

  // Outside points, 'Nearest' policy: pad the boxes by P = h_max*2^k, k = 0, 1, ... The
  // elements within distance P of a point are all candidates, so the closest candidate, if
  // within P, is the closest element of the whole mesh.
  std::vector<double> padding(elems.size());
  double P = global_h_max;
  for (int pass=0; global_unresolved>0; ++pass, P*=2) {
    throwIfAnyError(pass>=64 ? "Error! RemapBuilder could not find the closest source element of some points.\n" : "",comm);
    std::fill(padding.begin(),padding.end(),P);
    const auto cands = searchCandidates(elems,padding,targets,unresolved,dim,comm);
    std::vector<int> still;
    for (std::size_t n=0; n<unresolved.size(); ++n) {
      const int i = unresolved[n];
      Choice best;
      for (const int ie : cands.of_point[n]) {
        const auto& e = cands.elems[ie];
        const auto c = closestPoint(&targets.coords[dim*i],e,dim);
        if (best.elem<0 or c.distance<best.closest.distance or
            (c.distance==best.closest.distance and e.gid<cands.elems[best.elem].gid)) {
          best.elem = ie;
          best.closest = c;
        }
      }
      if (best.elem>=0 and best.closest.distance<=P) {
        best.status = PointStatus::Outside;
        store(i,best,cands.elems);
      } else {
        still.push_back(i);
      }
    }
    unresolved.swap(still);
    num_unresolved = unresolved.size();
    MPI_Allreduce(&num_unresolved,&global_unresolved,1,MPI_LONG_LONG,MPI_SUM,comm);
  }

  return w;
}

} // namespace remap
} // namespace Albany
