import typing
from matplotlib.cm import get_cmap
import numpy as np
import pyvista as pv
from PyQt5.QtGui import QPalette
import platform
import os
from time import perf_counter as pf


########################
### Color Processing ###
########################
def get_widget_rgb(widget):
    color = widget.palette().color(QPalette.Background)
    hex_value = color.name()
    rgb = hex_to_rgb(hex_value)
    return rgb


# Colorizing, color in RGB format
def update_widget_color(widget, color):
    widget.setStyleSheet(
        f"border: 1px solid gray; background: rgb({color[0]}, {color[1]}, {color[2]});"
    )
    return


def rgb_to_hex(rgb: typing.Union[list, tuple]) -> str:
    """Convert an RGB iterable into a hex color.
    Parameters:
    rgb : list, tuple
        A (3,) iterable of RGB values.
    Returns:
    str : A str representation of the RGB in hex format.
    """
    if not isinstance(rgb, (list, tuple)):
        raise TypeError("rgb must be passed as a list or tuple")
    if not len(rgb) == 3:
        raise TypeError("rgb must have exactly three values")

    hex_color = f"{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return hex_color


def hex_to_rgb(hex_value: str, normalize=True) -> tuple:
    """Convert a hex string into a tuple of three values.
    The returned values can either be uint8 or 0-1 floats.
    Parameters:
    hex : str
    normalized : bool
        Determines whether the values are returned as uint8 values or 0-1 float
        values. ``True`` return 0-1 float values, ``False`` return 0-255 values.
        Default ``True``.
    Returns:
    list : A tuple containing three uint8 values
    """
    if not isinstance(hex_value, str):
        raise TypeError("hex_value must be passed as a string")
    hex_value = hex_value.strip("#")

    rgb = tuple(int(hex_value[i: i + 2], base=16) for i in (0, 2, 4))

    if normalize:
        rgb = tuple(value / 255 for value in rgb)

    return rgb


def prep_opacity_update(p2):
    ids = [None] * 4
    return ids


def get_colortable(colormap):
    cmap = get_cmap(colormap)
    ctable = cmap(np.linspace(0, 1, 256)) * 255
    ctable = ctable.astype(np.uint8)
    return ctable


def get_clim(mesh, scalar):
    scalars = pv.utilities.get_array(mesh, scalar)
    clim = [np.min(scalars), np.max(scalars)]
    return clim


def load_cmaps():
    cmaps = ["Viridis", "Jet", "Turbo", "Plasma", "Hot", "HSV", "Rainbow"]

    return cmaps


#############################
### Edge hex colorization ###
#############################
def annotation_colorization_input(graph, meshes):
    # First get all of the colors from the graph
    hexes = graph.es["hex"]
    # then find the unique values
    unique_hexes = get_unique_hexes(hexes)

    # Add ROI
    if "roi_ID" in graph.es.attributes():
        ids = graph.es["roi_ID"]
    else:
        ids = match_hex_ids(hexes, unique_hexes)
        graph.es["roi_ID"] = ids

    # Zip the two together
    id_hex_dict = generate_id_hex_dict(ids, hexes)

    # First create a key that contains shifted colors from the original color
    shifted_dict = {
        roi_ID: generate_shifted_rgb(hex_to_rgb(id_hex_dict[roi_ID])) for roi_ID in ids
    }

    # Then create a key that links all ids to a random rainbow color
    colortable = get_colortable("gist_rainbow")[:, :3]
    rainbow_dict = {roi_ID: generate_rainbow_rgb(colortable) for roi_ID in ids}

    # Then iterate through each ID and add the original, shifted, or rainbow hexes to new arrays
    original_rgb = [
        hex_to_rgb(roi_hex) for roi_hex in hexes
    ]  # Just convert hexes to RGB
    shifted_rgb = [shifted_dict[roi_ID] for roi_ID in ids]
    rainbow_rgb = [rainbow_dict[roi_ID] for roi_ID in ids]

    del graph.es["hex"]
    # Add the color arrays to the graph
    graph.es["original_rgb"] = original_rgb
    graph.es["shifted_rgb"] = shifted_rgb
    graph.es["rainbow_rgb"] = rainbow_rgb

    # To re-randomize shifted colors, keep track of the ID and the original color that it pointed it
    meshes.id_hex_dict = id_hex_dict

    return graph


def get_unique_hexes(hexes):
    unique = []
    for hex_val in hexes:
        if hex_val not in unique:
            unique.append(hex_val)
    return unique


# Build an id array that matches to the corresponding
# unique hex values in the original array
def match_hex_ids(hexes, unique_hexes):
    hex_array = np.array(hexes)
    id_array = np.zeros(hex_array.shape[0])
    for i, unique_hex in unique_hexes:
        indices = np.where(hex_array == unique_hex)
        id_array[indices] = i
    return id_array


def generate_id_hex_dict(ids, hexes):
    id_to_hex = {roi_ID: hexes[i] for i, roi_ID in enumerate(ids)}
    return id_to_hex


# This function is set up to generate a random rgb rainbow color from a rainbow input
def generate_shifted_rgb(rgb):
    shift = np.random.uniform(-0.25, 0.25, 3)
    rgb = np.abs(np.array(rgb) - shift)
    rgb[rgb > 1] = 1
    rgb = rgb.tolist()
    return rgb


def generate_rainbow_rgb(colortable):
    rgb = colortable[np.random.randint(0, 256)]
    # h,s,l = random.random(), 0.5 + random.random()/2.0, 0.4 + random.random()/5.0
    # rgb = [i for i in colorsys.hls_to_rgb(h,l,s)]
    return rgb


def randomize_mesh_colors(meshes, rainbow=False, shifted=False):
    id_hex_dict = meshes.id_hex_dict

    # Randomize rainbow colors.
    if rainbow:
        # Generate a new rainbow color for each unique color
        colortable = get_colortable("gist_rainbow")[:, :3]  # sent back as RGBA
        id_rainbow_dict = {
            roi_ID: generate_rainbow_rgb(colortable) for roi_ID in id_hex_dict.keys()
        }

        for mesh in meshes.iter_vessel_meshes():
            if not mesh:
                continue
            # Get the rainbow and id arrays
            rainbow_array = mesh["Rainbow_RGB"]
            ids = mesh["ids"]
            for key in id_rainbow_dict.keys():
                indices = np.where(ids == key)
                # Convert the old rainbow colors into the new ones
                rainbow_array[indices] = id_rainbow_dict[key]
            mesh["Rainbow_RGB"] = rainbow_array  # Update the mesh

    # Reshift the original RGB values
    if shifted:
        # Create a new dict that matches ids to shifted RGBs based on their original color
        id_shifted_dict = {
            roi_ID: generate_shifted_rgb(hex_to_rgb(id_hex_dict[roi_ID]))
            for roi_ID in id_hex_dict.keys()
        }

        for mesh in meshes.iter_vessel_meshes():
            if not mesh:
                continue
            # Get the shifted color and id arrays
            shifted_array = mesh["Shifted_RGB"]
            ids = mesh["ids"]
            for key in id_shifted_dict.keys():
                indices = np.where(ids == key)
                # Convert the old shifted to the new shifted
                shifted_array[indices] = id_shifted_dict[key]
            mesh["Shifted_RGB"] = shifted_array  # Update the mesh

    return


#######################
### Analysis Speeds ###
#######################
def get_time(tic_time):
    time = pf() - tic_time
    if time > 3600:
        time /= 3600
        speed = f"{time:.1f} hours"
    if time > 60:
        time /= 60
        speed = f"{time:.1f} minutes"
    else:
        speed = f"{time:.1f} seconds"
    return speed

def get_OS():
    sys_os = platform.system()
    return sys_os
def get_dir(location):
    sys_os = get_OS()
    if sys_os == "Darwin":
        load_dir = os.path.join(os.path.expanduser("~"), location)
    elif sys_os == "Windows":
        load_dir = os.path.join(os.path.join(
        os.environ["USERPROFILE"]), location)
    return load_dir
##########################
### Pyvista Processing ###
##########################
# Stripped from pyvista==0.29.1. Was removed in the higher version for some reason
def remove_legend(plotter, actor, reset_camera=False, render=False):
    """Remove this actor's mapper from the given plotter's _scalar_bar_mappers."""
    try:
        mapper = actor.GetMapper()
    except AttributeError:
        return
    for name in list(plotter.scalar_bars._scalar_bar_mappers.keys()):
        try:
            plotter.scalar_bars._scalar_bar_mappers[name].remove(mapper)

        except ValueError:
            pass

        if len(plotter.scalar_bars._scalar_bar_mappers[name]) < 1:
            slot = plotter._scalar_bar_slot_lookup.pop(name, None)
            if slot is not None:
                # plotter.scalar_bars._scalar_bar_widgets.pop(name) # For interactive widgets
                plotter.scalar_bars._scalar_bar_mappers.pop(name)
                plotter.scalar_bars._scalar_bar_ranges.pop(name)
                plotter.remove_actor(
                    plotter.scalar_bars._scalar_bar_actors.pop(name),
                    reset_camera=reset_camera,
                    render=True,
                )
                plotter._scalar_bar_slots.add(slot)
    return


def get_scalar(comboBox):
    scalar = comboBox.currentText()
    if scalar == "PAF %":
        scalar = "Volume"
    return scalar
