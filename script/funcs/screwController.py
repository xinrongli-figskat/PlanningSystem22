import pyvista as pv
import numpy as np
import math
import copy


class ScrewController():
    def __init__(self, screwModel: pv.PolyData, point: list, pl):
        self.screwModel = screwModel
        self.transform_matrix = np.array([[1, 0, 0, point[0]],
                                          [0, 1, 0, point[1]],
                                          [0, 0, 1, point[2]],
                                          [0, 0, 0, 1]], dtype=float)
        self.Original_matrix = copy.deepcopy(self.transform_matrix)
        self.OriginalModel = pv.PolyData()  # DeepCopy
        self.OriginalModel.copy_from(self.screwModel)
        # 螺钉初始值
        self.valueTemp1 = 0
        self.valueTemp2 = 0
        self.driveTemp = 0
        self.pl = pl
        self.screw_reset()
        # self.addSliders()

    def current_plan(self, level, side):
        """Read the actual shaft, including cumulative rotation and drive."""
        from funcs.review_inputs import proposed_geometry
        from planning.plan import Plan

        if hasattr(self, "_nominal"):
            length, diameter, core = self._nominal
            return Plan(self.transform_matrix[:3, 3].copy(), -self.transform_matrix[:3, 1],
                        length, diameter, core, level, side)
        (entry, tip), diameter = proposed_geometry(self)
        return Plan(entry, tip-entry, np.linalg.norm(tip-entry), diameter,
                    level=level, side=side)

    def place_shaft(self, entry, theta_x, theta_y):
        """Move the local shaft start (which need not be the mesh origin)."""
        from planning.trajectory import direction_to_angles, screw_rotation
        from planning.pose_recovery import shaft_estimate

        local = np.zeros(3)
        basis = np.eye(3)
        if not hasattr(self, "_nominal"):
            fit = shaft_estimate(self.OriginalModel, [0, -1, 0])
            local = np.asarray(fit["entry"])
            basis = screw_rotation(*direction_to_angles(np.asarray(fit["tip"]) - local))
        rotation = screw_rotation(theta_x, theta_y) @ basis.T
        self.Original_matrix[:3, :3] = rotation
        self.Original_matrix[:3, 3] = np.asarray(entry) - rotation @ local
        self.screw_reset()

    @classmethod
    def schematic(cls, plan, plotter):
        """Exact outer envelope, with local shaft from (0,0,0) to (0,-L,0)."""
        from planning.trajectory import direction_to_angles
        mesh = pv.Cylinder(center=(0, -plan.length/2, 0), direction=(0, -1, 0),
                           height=plan.length, radius=plan.outer_diameter/2, resolution=64)
        controller = cls(mesh, plan.entry, plotter)
        controller._nominal = plan.length, plan.outer_diameter, plan.inner_diameter
        controller.place_shaft(plan.entry, *direction_to_angles(plan.axis))
        return controller

    def transformScrewComposite(self, inputMatrix):
        # 注意：切片为前闭后开
        newMatrix = np.array([self.transform_matrix[0][0:3],
                              self.transform_matrix[1][0:3],
                              self.transform_matrix[2][0:3]])
        outputMatrix = np.matmul(newMatrix, inputMatrix)
        self.transform_matrix[0][0:3] = outputMatrix[0][0:3]
        self.transform_matrix[1][0:3] = outputMatrix[1][0:3]
        self.transform_matrix[2][0:3] = outputMatrix[2][0:3]

    def drive_screw(self, value):
        newVal = value - self.driveTemp
        newVal = -newVal
        coord1 = self.transform_matrix[0][1] * newVal\
            + self.transform_matrix[0][3]
        coord2 = self.transform_matrix[1][1] * newVal\
            + self.transform_matrix[1][3]
        coord3 = self.transform_matrix[2][1] * newVal\
            + self.transform_matrix[2][3]

        self.transform_matrix[0][3] = coord1
        self.transform_matrix[1][3] = coord2
        self.transform_matrix[2][3] = coord3
        self.screwModel.copy_from(self.OriginalModel.transform(
            self.transform_matrix, inplace=False))
        self.driveTemp = value

    # Slider Callback Function:
    def transform_x(self, value):
        newValue = value - self.valueTemp1
        angle1 = math.pi / 180.0 * newValue   # Match screw direction
        Matrix1 = np.array([[1, 0, 0],
                           [0, math.cos(angle1), -math.sin(angle1)],
                           [0, math.sin(angle1), math.cos(angle1)]])
        self.transformScrewComposite(Matrix1)
        self.screwModel.copy_from(self.OriginalModel.transform(
            self.transform_matrix, inplace=False))
        self.valueTemp1 = value

    # Slider Callback Function:
    def transform_y(self, value):
        newValue = value - self.valueTemp2
        angle2 = math.pi / 180.0 * newValue * -1  # Match screw direction
        Matrix2 = np.array([[math.cos(angle2), -math.sin(angle2), 0],
                            [math.sin(angle2), math.cos(angle2), 0],
                            [0, 0, 1]])
        self.transformScrewComposite(Matrix2)
        self.screwModel.copy_from(self.OriginalModel.transform(
            self.transform_matrix, inplace=False))
        self.valueTemp2 = value

    def addSliders(self):
        self.pl.add_slider_widget(callback=self.transform_x,
                                  rng=[-45, 45],
                                  value=self.valueTemp1,
                                  title='Horizontal',
                                  pointa=(0.025, 0.1),
                                  pointb=(0.31, 0.1),
                                  title_height=0.03,
                                  interaction_event='always')
        self.pl.add_slider_widget(callback=self.transform_y,
                                  rng=[-45, 45],
                                  value=self.valueTemp2,
                                  title='Vertical',
                                  pointa=(0.12, 0.15),
                                  pointb=(0.12, 0.51),
                                  title_height=0.03,
                                  interaction_event='always')
        self.pl.add_slider_widget(callback=self.drive_screw,
                                  rng=[0, 35],
                                  value=self.driveTemp,
                                  title='Screw_Length',
                                  pointa=(0.33, 0.1),
                                  pointb=(0.61, 0.1),
                                  title_height=0.03,
                                  interaction_event='always')
        # self.pl.add_slider_widget(callback=self.opacity_callback,
        #                           rng=[0, 1],
        #                           value=self.S_Opacity,
        #                           title='Bone Opacity',
        #                           pointa=(0.63, 0.1),
        #                           pointb=(0.93, 0.1),
        #                           fmt='%0.2f',
        #                           title_height=0.03,
        #                           event_type='end')

    def screw_reset(self):
        self.transform_matrix = copy.deepcopy(self.Original_matrix)
        self.valueTemp1 = 0
        self.valueTemp2 = 0
        self.driveTemp = 0
        self.screwModel.copy_from(self.OriginalModel.transform(
            self.transform_matrix, inplace=False))
