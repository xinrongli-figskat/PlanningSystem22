"""planning: GUI-independent trajectory evaluation and anatomy utilities.

Phase-0 package for PlanningSystem22.  Nothing in here imports PyQt; the GUI
only calls these functions and draws the results.

Modules
-------
coords        CTGeometry / Volume: physical <-> index conversion with the
              full direction matrix, nearest and trilinear sampling.
trajectory    Screw pose (bit-for-bit the ScrewController convention),
              Trajectory dataclass, legacy and axial HU profiles.
trajectory_mesh  Mesh-based evaluation that reproduces imageView_page
              .computeResult (needs pyvista / VTK).
anatomy       Voxelisation, pedicle localisation, signed distance fields
              and safety constraints.

Only numpy and SimpleITK are required by coords, trajectory, anatomy.pedicle,
anatomy.distance_fields and anatomy.safety.  pyvista/VTK are imported lazily by
trajectory_mesh and anatomy.voxelize.
"""

__version__ = "0.4.0-phase0"
