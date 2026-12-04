# MISMIP_coarse: coarse MISMIP 2D test mesh and fields

A coarser version of `../MISMIP` (mesh `mismip_2d.exo` and the nodal fields
`thickness.ascii`, `surface_height.ascii`, `bed_topography.ascii`, `averaged_velocity.ascii`),
for tests that need to run faster. The files have the same names as in `../MISMIP`, so a test
switches to the coarse data by changing `AsciiMeshes/MISMIP/` into `AsciiMeshes/MISMIP_coarse/`.

|                 | `../MISMIP`        | `MISMIP_coarse`     |
|-----------------|--------------------|---------------------|
| nodes           | 4187               | 504                 |
| triangles       | 7992               | 880                 |
| rows of nodes   | 25 (dy = 3.33 km)  | 9 (dy = 10 km)      |
| edge length     | 3.85 km            | 11.55 km            |
| x range [km]    | 0 - 642.78         | 0 - 640.86          |

## How it is made

The MISMIP mesh is a lattice of equilateral triangles: rows of nodes at y = j*dy, with spacing
a = 2*dy/sqrt(3) along each row, and consecutive rows shifted by a/2. The coarse mesh is the same
lattice with 3 times the spacing, built on every third row of the fine mesh and on its nodes only.
So:
- every node of the coarse mesh is a node of the fine mesh, and the coarse fields are the values
  of the fine fields at those nodes (no interpolation: the bed is still the MISMIP+ bed, and the
  surface is still consistent with the thickness and the bed where the ice is grounded);
- the node sets and side sets are the same in both meshes (names, ids and meaning). Each kind is a
  partition of the boundary into three disjoint pieces:
  - node sets: `boundary_node_set_1` (first node of each row, x ~ 0: the left side),
    `boundary_node_set_2` (last node of each row, except the first and last rows: the front),
    `boundary_node_set_3` (first and last rows, y = 0 and y = 80, except their first node);
  - side sets: `boundary_side_set_1` (edges between the first nodes of the rows: the left side),
    `boundary_side_set_2` (edges between the last nodes of the rows: the calving front),
    `boundary_side_set_3` (the other boundary edges, i.e., those of the first and last rows).
  The script checks that they do not overlap (and that they cover the boundary).

The only change of geometry is at the calving front: the last node of the rows alternates between
x = 640.86 and x = 635.09 (in the fine mesh, 640.86 and 642.78), since the fine mesh has no nodes
beyond x = 642.78.

## Using the meshes with Omega_h

See `src/disc/omegah/README.md` for how Omega_h meshes handle node sets and side sets, and what
they must satisfy. Here are the details for these meshes.

The Omega_h converter (`exo2osh`) gives each boundary edge a single class id (the last set that
contains it wins), and derives the class of each vertex from the edges around it. So only disjoint
sets can be represented, which is why nothing overlaps in these meshes. A node set with *every* node
(which the meshes used to have) would make every edge a boundary edge and leave no interior vertex,
and operations that need interior vertices would then loop forever (e.g., `Omega_h::project_by_fit`,
used by the SPR error estimate of the mesh adaptation, whose safety check is compiled out in release
builds); and union side sets would be emptied by the sets processed after them.

The node sets and the side sets cover the same boundary edges, so the side sets (processed last) win:
after the conversion the side sets are kept, and the node sets are empty. `--classify-with side_sets`
ignores the node sets explicitly. Node sets can be taken as the vertices of the edges of side sets;
the corners then belong to two neighboring sets, which is irrelevant for the PDE (they are lower
dimensional). With this, the nodes of `boundary_side_set_1` are exactly those of `boundary_node_set_1`,
and those of `boundary_side_set_1` and `boundary_side_set_3` together are exactly those of
`boundary_node_set_1` and `boundary_node_set_3`, i.e., the nodes where the MISMIP tests prescribe
velocity Dirichlet conditions (the nodes of `boundary_side_set_3` also include the corners of the
left side, where the left side prescribes the same).

## Regenerating the files

    ./make_coarse_mesh.py --fine-dir ../MISMIP --out-dir . -m 3
    ./make_coarse_mesh.py --fine-dir ../MISMIP --out-dir ../MISMIP -m 1 --mesh-only

(requires Python with numpy and netCDF4). The first command writes the coarse mesh and fields, the
second rewrites the fine mesh (without touching its fields). Both first rebuild the fine mesh from the
lattice (`-m 1`) and check that it matches `../MISMIP/mismip_2d.exo` (nodes, triangles, node sets
and side sets, up to the order of the elements), then write the mesh with the layout of the fine one
(netCDF3 64-bit offset Exodus file, as written by IOSS). Running them again changes nothing. Other
factors that divide the 24 row intervals of the fine mesh (2, 4, 6, ...) also work for the coarse mesh.

Note that the elements of the fine mesh are in the order of the script (the lattice, row by row), not
in the order of the file that was generated before; the nodes and the triangles are the same.
