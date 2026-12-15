# Time-dependent input fields

Input fields (e.g., a surface mass balance, a basal melt rate, observations for a
calibration) can change in time. Such a field is an entry of `Required Fields Info`, as
any input field, whose values come either from

- an expression in the time `t`, or
- a time series stored in an Exodus file: snapshots at given times, interpolated in time.

Before each evaluation at a new time, Albany computes the fields at that time and stores
them in the mesh. The evaluators that load input states (`Load State Field`,
`Load Side Set State Field`) read them at every evaluation, so they see the new values.
The mesh doesn't load these fields when it is created: they get their values at the first
evaluation.

## Which time is used

- Transient solves (Tempus): the time of each evaluation, including the stages of a
  stepper and the adjoint sweep of a transient sensitivity or calibration.
- Steady and continuation solves: the value of the `Time` parameter, if the problem has
  one, and otherwise `Steady Evaluation Time`. It has no default, since any value would be
  arbitrary: without either, the first evaluation stops with an error.

```yaml
Discretization:
  Time Dependent Inputs:
    Steady Evaluation Time: 2.5
```

## Fields from an expression in `t`

An input field with `Field Origin: File`, a `Field Expression` and `Time Dependent: true`
is time-dependent, and its expression can use the time `t`:

```yaml
Field 2:
  Field Name: obs_solution
  Field Type: Node Scalar
  Field Origin: File
  Field Expression: ['t0=2.5', '1.0-0.05*x*x+(t-t0)']
  Time Dependent: true
```

Without `Time Dependent: true`, the field is static, and its expression can use `t` only as
one of its parameters (e.g., `['t=10', 't*x']`): an expression that uses `t` without defining
it is an error. Conversely, the expression of a time-dependent field can't define `t`. Only
`Node Scalar` and `Node Vector` fields can depend on time.

Example: `tests/landIce/EllipticMockModel/input_slab_mockmodel_fwd_steady_time.yaml`.

## Fields from a time series in an Exodus file

A `Time Series` sublist reads the field from the time steps of an Exodus file:

```yaml
Field 3:
  Field Name: forcing
  Field Type: Node Scalar
  Field Origin: File
  Time Series:
    File Name: forcing_series.exo
    Interpolation: Linear      # Linear, Piecewise Constant, Closest, Exact
    Out Of Range: Clamp        # Clamp or Error
```

The `Time Series` options (all optional, except the file):

| Option | Default | Meaning |
|---|---|---|
| `File Name` | | The Exodus file. With `Field Origin: Mesh` it defaults to the mesh's own input file, for an STK mesh read from one Exodus file (`Method: Exodus` or `Ioss`, and `Use Serial Mesh: true` or one rank); otherwise it must be given. |
| `File Format` | `Exodus` | Only Exodus for now. |
| `Database Field Name` | the `Field Name` | The name of the variable in the file. |
| `Source Mesh` | `Same` | `Same`: the file is on the simulation mesh. `File`: the file has a mesh of triangles of its own, and the field is remapped from it (see below). |
| `Interpolation` | `Linear` | How to get values between stored times (see below). |
| `Out Of Range` | `Clamp` | Before the first or after the last stored time: `Clamp` uses the first or last snapshot (and prints a warning once), `Error` stops. |
| `Time Scale`, `Time Offset` | 1, 0 | model time = scale × file time + offset (e.g., `Time Scale: 0.0027397260273972603` for file times in days and model times in years). |
| `Period`, `Period Start` | 0 (none), 0 | If `Period` > 0, the record repeats with this period (in model time), and all the stored times must lie in [`Period Start`, `Period Start` + `Period`). Blending between the last and the first stored times wraps around. |
| `Time Tolerance` | 1e-10 | A time within this tolerance (relative to the length of the record, or to the period) of a stored time is that stored time. |
| `Mesh Check Tolerance` | 1e-6 | With `Source Mesh: Same`: tolerance (relative to the diagonal of the mesh's bounding box) of the check of the file's coordinates against the mesh's. |
| `Outside Policy` | `Nearest` | With `Source Mesh: File`: the mesh nodes outside the file's mesh take the values of its closest point (`Nearest`, with a warning), or are an error (`Error`). |

In the field sublist, `Scale Factor` (a number, or one per component) multiplies the
values read from the file, as for static fields.

The interpolation modes, with t_k ≤ t < t_k+1:

- `Linear`: blends the snapshots at t_k and t_k+1.
- `Piecewise Constant`: the snapshot at t_k.
- `Closest`: the snapshot at the stored time closest to t.
- `Exact`: as `Closest`, but meant for data that must be used only at the stored times,
  e.g., the observations of a transient calibration. At setup, Albany checks that the
  response times of the ROL analysis are stored times: the `Response Time List` of a
  `Sum Over Times` response, or the final time of the Tempus integrator for a
  `Final Time` response. A missing time is an error, which lists the stored times.

### The file

- A single (not decomposed) Exodus file. With `Source Mesh: Same` (the default), it has the
  same nodes as the mesh where the field lives: same number of nodes, same node ids, and the
  same coordinates for each id. Albany checks this when it reads the file, and stops if they
  don't match (use `Source Mesh: File` for a file on another mesh, see below). For STK meshes,
  a file written by Albany on the same mesh has the right ids.
- For Omega_h meshes, the node ids are the vertex globals plus 1. For box meshes
  (`Mesh Creation Method: Box2D`), Omega_h numbers the vertices before distributing the mesh,
  so the ids don't depend on the number of ranks (see `make_box_forcing_series.cpp`).
- For a side mesh of an extruded mesh:
  - `Method: Extruded`: `basalside` and `upperside` are both the basal mesh, so the file
    has the basal nodes and ids.
  - `Method: STKExtruded`: each side mesh has its nodes with their ids in the 3d mesh. E.g.,
    with `Columnwise Ordering: false`, the node ids of the upper surface are the basal ids
    plus the largest basal id times the number of layers.
- Only the coordinates that both the file and the mesh have are compared: a 2d file (x, y)
  works for the upper surface of a 3d mesh.
- Scalar fields are the variable `Database Field Name`. The components of vector fields
  (`Vector Dim`) are named `name_x`, `name_y`, `name_z`, or `name_1`, `name_2`, ... or
  `name_01`, `name_02`, ... (names compared ignoring case).
- The times must increase. All the snapshots are read at setup (rank 0 reads them, and each
  rank keeps the values of its nodes), so the memory used grows with the number of
  snapshots. The two snapshots around the current time are also kept on the mesh nodes.

Examples (in `tests/landIce/FO_Test`):

- `input_mismip_transient_2d_series.yaml`: linear interpolation.
- `input_mismip_transient_2d_series_periodic.yaml`: periodic record, file times in days.
- `input_mismip_transient_2d_series_clamp.yaml`: times past the end of the record.
- `input_mismip_transient_opt_mu_tempus_sum_over_times_series.yaml`: observations for a
  transient calibration, with `Exact`.
- `input_mismip_transient_dirichlet_series.yaml`: Dirichlet data, on the 3d nodes of an
  extruded mesh (`SDBC on NS ... prescribe Field: dirichlet_velocity_x`).
- `input_fo_box_transient_omegah_forcing_series.yaml`: a forcing on an Omega_h basal mesh,
  which must give the same response as the same forcing given as an expression in `t`
  (`input_fo_box_transient_omegah_forcing_expr.yaml`).
- `input_fo_box_transient_omegah_refine_forcing_series.yaml`: the same, with mesh adaptation
  (see below), which must give the same response as
  `input_fo_box_transient_omegah_refine_forcing_expr.yaml`.

### A file on another mesh (`Source Mesh: File`)

With `Source Mesh: File`, the file's own mesh is the source of the field: its nodes and its
triangles (all its element blocks). Albany interpolates the snapshots at the mesh nodes (P1
interpolation in x and y), with the same machinery as mesh adaptation (it needs STK search,
see below):

- The file's mesh must be made of triangles (2d, or 3d with z ignored). Its node ids don't
  matter: a renumbered copy of the simulation mesh gives the same values as a file on the
  simulation mesh (the weights are 1 at coincident nodes).
- The simulation mesh must be 2d (e.g., the basal mesh of an extruded mesh).
- The interpolation is exact for fields linear in x and y, and keeps constants. Where the
  simulation mesh is finer than the file's mesh, the field has the file's resolution.
- Mesh nodes outside the file's mesh take the values of its closest point, and Albany prints
  how many there are; with `Outside Policy: Error`, they are an error.
- The fields read from the same file share the interpolation weights. They are computed at
  setup, and again after each mesh adaptation (from the file's mesh, not from the reference
  mesh).
- The snapshots are stored on the file's nodes, split over the ranks.

Examples: `input_mismip_transient_2d_series_file_mesh.yaml` (a grid coarser than the mesh),
`input_mismip_transient_2d_series_renumbered.yaml` (a renumbered copy of the mesh), and
`input_fo_box_transient_omegah_refine_forcing_file_mesh.yaml` (with mesh adaptation).

The files are written by `make_mismip_forcing_series.cpp`,
`make_mismip_observation_series.cpp`, `make_mismip_dirichlet_series.cpp` and
`make_box_forcing_series.cpp` (test fixtures), with the functions in
`src/disc/Albany_ExodusNodalIO.hpp`.

## Mesh adaptation (Omega_h)

With `Mesh Adaptivity` on, Omega_h interpolates the fields stored on the mesh from the previous
mesh onto the adapted one. Input fields are treated differently: their data are on the mesh as
it was loaded (the *reference* mesh), and they are interpolated from it after every adaptation
(P1 interpolation at the vertices of the adapted mesh). So input data don't degrade over
repeated adaptations, and time series keep their snapshots on the reference mesh:

- Time-dependent inputs: a time series interpolates its snapshots onto the adapted mesh (from
  the reference mesh, or, with `Source Mesh: File`, from the file's mesh); an expression in `t`
  is evaluated on the new vertices.
- Static inputs (`Field Usage: Input`): their values on the reference mesh are interpolated.
- `Field Usage: Input-Output` fields, which the run changes, are interpolated from the
  previous mesh, as the solution and the other stored fields.

`Transfer On Adaptation` in the field sublist changes the default for static fields:
`Remap From Reference` or `Interpolate From Previous`. Time-dependent fields must be
remapped from the reference. Only nodal fields are remapped from the reference mesh.

Interpolating from the reference mesh (or from a file's mesh) needs Albany built with STK search
(`Trilinos_ENABLE_STKSearch=ON`, which defines `ALBANY_STK_SEARCH`). Without it, a mesh with
`Mesh Adaptivity` on and fields remapped from the reference is an error (static inputs can
use `Transfer On Adaptation: Interpolate From Previous` instead), and so is
`Source Mesh: File`.

The reference mesh should be at least as fine as the adapted meshes: where the adapted mesh
is finer, the input fields still have the reference resolution. After each adaptation,
Albany warns if, at some vertices, the elements of the reference mesh are more than
`Finer Than Reference Ratio` (default 2) times larger than the edges of the adapted mesh
(both in the `Mesh Adaptivity` sublist; `Warn If Finer Than Reference: false` turns the
warning off). The check is done only if some fields take their data from the reference mesh
(static inputs, or time series with `Source Mesh: Same`). The ratio compares the diameter of the reference element containing a vertex
with the mean length of the edges at that vertex, so it is about 1.4 on the reference mesh
itself. Vertices outside the reference mesh (if the adapted mesh's boundary moved) take the
values of the closest point of the reference mesh, with a warning.

### Output on the reference mesh

The native output of an adaptive Omega_h mesh (one VTK file per output, see
`VTK Output File Name`) is on the mesh of each time. `Reference Mesh Output`, in the
sublist of the Omega_h mesh (e.g., `basalside`), also writes some fields on the reference
mesh, at each output:

```yaml
basalside:
  Method: Omegah
  Reference Mesh Output:
    File Name: run_on_reference      # VTK: a directory; Exodus: a file
    Fields: [ice_thickness, thickness_forcing]
    Format: Exodus                   # VTK (default) or Exodus
    Write Interval: 1                # every n-th output (forced outputs are always written)
```

- The fields are vertex fields of the mesh: the nodal states (inputs, time-dependent or not,
  and the other nodal fields), the `solution` and, on the basal mesh of an extruded mesh, the
  fields of each level of the solution, as in the native VTK output (e.g., `Velocity_level0`).
- After an adaptation, they are interpolated at the vertices of the reference mesh (P1
  interpolation from the current mesh, rebuilt after each adaptation, which needs STK search);
  before the first one, they are copied. Where the current mesh is finer than the reference
  mesh, the output loses the detail. Integrated quantities are better computed as responses on
  the current mesh.
- The result is one time series on a fixed mesh, which can be compared across runs that adapted
  differently, or used by codes with a fixed mesh. With `VTK`, it is a series written by
  `Omega_h::vtk::Writer` (`steps.pvd`, with a directory per step). With `Exodus`, it is one file
  with the reference mesh (node ids = vertex globals + 1, and its triangles) and one nodal
  variable per component (`name`, or `name_x`, `name_y`, `name_z`, or `name_1`, `name_2`, ...),
  which can be read back as a time series, on the reference mesh (`Source Mesh: Same`) or on any
  mesh (`Source Mesh: File`). Exodus needs a 2d mesh.
- An output at a time that is not after the last one written is skipped, so the times of the
  series increase.
- It is for analysis only: restarts use the native output.

Examples: `input_fo_box_transient_omegah_refine_forcing_expr.yaml` (VTK) and
`input_fo_box_transient_omegah_refine_forcing_file_mesh.yaml` (Exodus).

## Limitations

- Time series need Albany built with the Exodus library (SEACASExodus in Trilinos). They work
  on STK meshes and on Omega_h meshes (with mesh adaptation, if Albany has STK search).
- `Source Mesh: File` needs STK search, a file's mesh of triangles and a 2d simulation mesh.
- Only nodal fields (`Node Scalar`, `Node Vector`). Layered fields and quadrature-point
  fields are not supported.
- Fields that are used only when the mesh is built cannot change in time: the thickness
  and surface height that define the geometry of an extruded mesh, and, with
  `Method: STKExtruded`, the basal fields extruded or interpolated in the 3d mesh (use
  `Method: Extruded`, which re-extrudes them when they change). These are errors.
- A time-dependent field cannot be a distributed parameter controlled by the solver. A
  distributed parameter that is not a solver parameter (e.g., the data of a misfit
  response, or Dirichlet data given with `prescribe Field`) is updated with the field.
- Transient sensitivities, and transient calibrations with ROL (e.g., a `Sum Over Times`
  response), don't work with mesh adaptation: Albany stops at setup if both are on.

## Notes for developers

- `Application::updateTimeDependentInputs(t)`, called before each evaluation, does nothing
  if the time did not change. Otherwise it updates the discretization
  (`AbstractDiscretization::updateTimeDependentInputs`), refreshes the distributed
  parameters that hold these fields, and reboots the memoizer.
- Each mesh owns a `TimeDependentInputManager` (`AbstractMeshStruct::getTimeDependentInputs`),
  built from its `Required Fields Info`. The time series engine is in `src/utility`
  (`TimeAxis`, `TimeSeriesField`, and the reader and remapper interfaces).
- Omega_h adaptation (`OmegahDiscretization::adapt`): before the first adaptation,
  `OmegahGenericMesh::captureReference` keeps the reference geometry and the values of the
  static inputs; Omega_h's transfer leaves out the fields remapped from the reference; after
  adapting, `remapFieldsFromReference` builds the interpolation (`RemapBuilder`,
  `CrsFieldRemapper`), sets the static inputs, tells the time series that the mesh changed
  (`TimeDependentInputManager::meshChanged`: the series on the simulation mesh take the
  remapper from the reference, the series on a file's mesh get new weights from it), and
  updates the time-dependent inputs at their last time, before `updateMesh` copies them into
  the element states.
- `Source Mesh: File`: `ExodusFileNodes` keeps the file's triangles
  (`exodusRemapSource` in `Albany_ExodusRemapGeometry.hpp`: rank 0 reads them and sends each
  rank a block) and puts the snapshots on the file's nodes, split over the ranks. The manager
  builds the weights at the owned mesh nodes (`RemapBuilder`, `CrsFieldRemapper`), and copies
  the values to the shared nodes of STK meshes.
- `Reference Mesh Output`: `OmegahReferenceOutput` (owned by `OmegahDiscretization`) keeps a
  copy of the Omega_h mesh as the reference mesh (Omega_h's arrays are shared and immutable, so
  the copy keeps them when the mesh is adapted), and writes from
  `writeMeshDatabaseToFile`; `adapt` captures the reference before adapting and tells it that
  the mesh changed afterwards. The Exodus file is written by rank 0 with
  `exodus::createNodalTimeSeries` and `exodus::writeNodalTimeStep`.
- Code that copies or precomputes from an input field at setup won't see it change. No
  LandIce problem does this: the evaluators load input states at every evaluation.
