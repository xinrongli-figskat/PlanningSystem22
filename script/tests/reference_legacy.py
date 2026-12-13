"""Pure-python copy of imageView_page.calculateGraphJIT (numba decorator removed),
used only as the reference for planning.trajectory.legacy_profile."""
import math
import numpy as np

def calculateGraphJIT(bounds: tuple,
                      resultN_points: int,
                      resultPoints: np.ndarray,
                      resultPoint_data: np.ndarray,
                      shaftBounds: float):
    # Graph Plot
    xCenter = (bounds[0] + bounds[1])/2
    yCenter = (bounds[2] + bounds[3])/2
    zCenter = (bounds[4] + bounds[5])/2
    lowerBound = bounds[2]  # ymin
    pointConut = 100
    count = np.zeros(pointConut, dtype=np.int32)
    # number of points along the screw
    points = np.zeros(pointConut, dtype=np.int32)
    # sum of values in countQ[quadrant][longitudinalSection]
    countQ = np.zeros((4, pointConut), dtype=np.int32)
    # number of points in pointQ[quadrant][longitudinalSection]
    pointsQ = np.zeros((4, pointConut), dtype=np.int32)
    for i in range(0, resultN_points):
        pointxyz = resultPoints[i]
        point_data = resultPoint_data[i]
        longitudinalIndex = int(math.floor(
            (pointxyz[1]-lowerBound)/shaftBounds * pointConut))
        if longitudinalIndex < 0 or longitudinalIndex >= pointConut:
            continue
        if pointxyz[0] < xCenter and pointxyz[2] >= zCenter:
            quadrantIndex = 0
        elif pointxyz[0] >= xCenter and pointxyz[2] >= zCenter:
            quadrantIndex = 1
        elif pointxyz[0] < xCenter and pointxyz[2] < zCenter:
            quadrantIndex = 2
        else:
            quadrantIndex = 3
        count[longitudinalIndex] += point_data
        points[longitudinalIndex] += 1
        countQ[quadrantIndex][longitudinalIndex] += point_data
        pointsQ[quadrantIndex][longitudinalIndex] += 1
    # Calculate averages
    avgQuad = np.zeros((4, pointConut), dtype=np.int32)  # average in quadrants
    for quadrantIndex in range(4):
        for longitudinalIndex in range(pointConut):
            numSamples = pointsQ[quadrantIndex][longitudinalIndex]
            if numSamples == 0:
                continue
            avgQuad[quadrantIndex][longitudinalIndex] = float(
                countQ[quadrantIndex][longitudinalIndex] / numSamples)
            # if avgQuad[quadrantIndex][longitudinalIndex] <= 0:
            #     pass
            # return
    avg = np.zeros(pointConut, dtype=np.float64)  # average along the screw
    for longitudinalIndex in range(pointConut):
        if points[longitudinalIndex] > 0:
            avg[longitudinalIndex] = count[longitudinalIndex] / \
                points[longitudinalIndex]
    return avg

