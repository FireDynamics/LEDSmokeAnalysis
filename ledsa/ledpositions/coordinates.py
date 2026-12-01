import os
import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit

from ledsa.core.ConfigData import EQUAL_SPACING, PIXEL_INTERPOLATION, ConfigData
from ledsa.core.file_handling import read_table

warnings.filterwarnings("ignore",
                        message="Covariance of the parameters could not be estimated")  # TODO: Find a better workaround for not letting tests crash

# Number of neighbouring spacings on each side that tell how far apart two adjacent LEDs appear in the image. The
# distance changes along the strip with the perspective and the distortion of the lens, so only close ones do.
NUM_NEIGHBOUR_SPACINGS = 7

# Largest deviation of a distance in the image from a whole number of spacings. Beyond it, the number of LEDs missing
# in between is not certain, or one of the LEDs is none, but a reflection for example.
MAX_SPACING_DEVIATION = 0.3

# Largest gap in spacings whose number of missing LEDs is taken as certain. The distance between adjacent LEDs is not
# known within the gap, so a longer one may be off by a whole spacing without deviating from a whole number.
MAX_CERTAIN_SPACINGS = 10

# Difference [m] between the length of a strip counted in spacings and the distance of its edge coordinates that is
# accepted as the uncertainty of a tape measure.
LENGTH_TOLERANCE = 0.02

# Number of doubtful distances a warning names, so that a strip full of them does not flood the output.
MAX_NAMED_SPACINGS = 5


def calculate_coordinates() -> None:
    """Calculate and save the 3D and 2D coordinates of LEDs."""
    coordinates_3d = _calculate_3d_coordinates()
    coordinates_2d = _calculate_2d_coordinates(coordinates_3d[0:, 3:6])
    coord = np.append(coordinates_3d, coordinates_2d.T, axis=1)

    file_path = os.path.join('analysis', 'led_search_areas_with_coordinates.csv')
    np.savetxt(file_path, coord, header='LED id, pixel position x, pixel position y, x, y, z, width, height',
               fmt='%d,%d,%d,%f,%f,%f,%f,%f')
    print(f"\nCoordinates successfully saved in {file_path}")


def _calculate_3d_coordinates() -> np.ndarray:
    """
    Calculate the 3D coordinates of the LEDs from the measured coordinates of the two edge LEDs of every LED array.

    By default, the LEDs are placed at equal spacings between the edge LEDs, see _number_leds. Where an LED appears
    between them in the image only tells its number on the strip, as the perspective and the distortion of the lens
    shift it there. This holds for straight strips on which the LEDs have the same distance from each other.

    The legacy placement of LEDSA up to 0.13.0, led_placement = pixel_interpolation, takes the place of an LED
    between the edge LEDs in the image as its place on the strip. It neither needs nor uses the numbers of the
    LEDs, so they are only counted if the length of the strip is to be checked with led_pitch.

    A config that does not name the placement gets equal spacings. This changes the results of a config written by
    an earlier version, so it is reported once and written to the config.

    :return: An array containing the LED IDs, the pixel positions and the 3D coordinates of the LEDs.
    :rtype: np.ndarray
    """
    conf = ConfigData(load_config_file=True)
    file_path = os.path.join('analysis', 'led_search_areas.csv')
    search_areas = read_table(file_path, delim=',')
    search_areas = np.pad(search_areas, ((0, 0), (0, 3)), constant_values=(-1, -1))
    if conf['analyse_positions']['led_array_edge_coordinates'] == 'None':
        conf.in_led_array_edge_coordinates()
        conf.save()
    led_coordinates = conf.get2dnparray('analyse_positions', 'led_array_edge_coordinates', 6, float)
    led_pitch = conf.get_led_pitch()
    configured_placement = conf.get_led_placement()
    led_placement = configured_placement or EQUAL_SPACING
    if led_placement == PIXEL_INTERPOLATION:
        print(f'The LEDs are placed with the legacy led_placement = {PIXEL_INTERPOLATION}, which ignores the '
              f'perspective and the distortion of the lens.')
    print("Loaded coordinates from config.ini:")
    print(led_coordinates)

    # loop over the led-arrays
    for led_array in range(int(conf['analyse_positions']['num_arrays'])):
        file_path = os.path.join('analysis', f'led_array_indices_{led_array:03d}.csv')
        # The LED array indices file holds the array in the reverse order of led_array_edge_indices,
        # so its last entry is the LED whose coordinates come first in led_array_edge_coordinates.
        led_ids = read_table(file_path, dtype=int)[::-1]
        rows = [np.flatnonzero(search_areas[:, 0] == led_id)[0] for led_id in led_ids]
        first_edge, last_edge = led_coordinates[led_array, :3], led_coordinates[led_array, 3:]

        places = _project_on_led_array(search_areas[rows, 1:3], led_array)
        if led_placement == EQUAL_SPACING or led_pitch is not None:
            led_numbers = _number_leds(places, led_ids, led_array, led_placement)
            _check_length(led_array, len(led_ids), led_numbers[-1], np.linalg.norm(last_edge - first_edge),
                          led_pitch)
            if led_placement == EQUAL_SPACING:
                places = led_numbers
        search_areas[rows, -3:] = first_edge + np.outer(places / places[-1], last_edge - first_edge)

    if configured_placement is None:
        print(f'Note: config.ini did not set led_placement, so the LEDs were placed at equal spacings, and '
              f'led_placement = {led_placement} was added to it. LEDSA up to 0.13.0 interpolated their pixel '
              f'positions instead, so the coordinates differ from earlier ones. To get those, set '
              f'led_placement = {PIXEL_INTERPOLATION} and run -coord again.')
        conf['analyse_positions']['led_placement'] = led_placement
        conf.save()
    return search_areas


def _project_on_led_array(pixel_positions: np.ndarray, led_array: int) -> np.ndarray:
    """
    Project the pixel positions of the LEDs of an array onto the line through its edge LEDs.

    :param pixel_positions: Pixel positions of the LEDs, from the first to the last edge LED.
    :type pixel_positions: np.ndarray
    :param led_array: Index of the LED array, for the error message.
    :type led_array: int
    :return: Distances in pixels of the projected LEDs from the first edge LED, towards the last one.
    :rtype: np.ndarray
    :raises ValueError: If the edge LEDs are at the same pixel position, as for an array of a single LED.
    """
    direction = pixel_positions[-1] - pixel_positions[0]
    if not direction.any():
        raise ValueError(f'The edge LEDs of LED array {led_array} are at the same pixel position, so the positions '
                         f'of its LEDs cannot be calculated. Check led_array_edge_indices in config.ini: an LED '
                         f'array needs two different edge LEDs.')
    return (pixel_positions - pixel_positions[0]) @ direction / np.linalg.norm(direction)


def _number_leds(positions: np.ndarray, led_ids: Sequence[int], led_array: int, led_placement: str) -> np.ndarray:
    """
    Number the LEDs of an array along the strip, starting with 0 at the first edge LED.

    LEDs that are missing from the array, because they are dead, were not found or are ignored, are counted as
    well. Their IDs do not tell, because step 2 numbers the LEDs consecutively, but they leave a gap of a whole
    number of spacings in the image. The gaps that are found are printed, the doubtful ones are warned about.

    :param positions: Positions of the LEDs along the array in pixels, from the first to the last edge LED.
    :type positions: np.ndarray
    :param led_ids: IDs of the LEDs in the same order.
    :type led_ids: Sequence[int]
    :param led_array: Index of the LED array, for the messages.
    :type led_array: int
    :param led_placement: How the LEDs are placed, which tells what a wrong number affects.
    :type led_placement: str
    :return: The numbers of the LEDs in the given order. The one of the last edge LED is the number of spacings
        between the edge LEDs.
    :rtype: np.ndarray
    """
    # Step 2 may take two LEDs in the wrong order, the positions along the strip put them right
    order = np.argsort(positions, kind='stable')
    num_steps, distances = _count_spacings(np.diff(positions[order]))

    doubtful = []
    for i, (steps, distance) in enumerate(zip(num_steps, distances)):
        between = f'LED {led_ids[order[i]]} and LED {led_ids[order[i + 1]]}'
        if steps > 1:
            print(f'LED array {led_array}: {steps - 1} missing LED(s) between {between}')
        if abs(distance - steps) > MAX_SPACING_DEVIATION or steps > MAX_CERTAIN_SPACINGS:
            doubtful.append(f'{between} ({distance:.2f} spacings, taken as {steps})')
    if doubtful:
        named = '; '.join(doubtful[:MAX_NAMED_SPACINGS])
        if len(doubtful) > MAX_NAMED_SPACINGS:
            named += f'; and {len(doubtful) - MAX_NAMED_SPACINGS} more'
        if led_placement == EQUAL_SPACING:
            effect = 'The LEDs are placed at equal spacings, so a wrong number shifts the LEDs of the array.'
        else:
            effect = (f'With led_placement = {led_placement}, a wrong number does not shift the LEDs, but the '
                      f'length compared with led_pitch is wrong.')
        warnings.warn(f'LED array {led_array}: the number of LED spacings is uncertain between {named}. {effect} Check '
                      f'plots/led_search_areas.plot_reordered.pdf for reflections, missing LEDs and strips on '
                      f'which the LEDs do not have the same distance from each other.')

    led_numbers = np.empty(len(order), dtype=int)
    led_numbers[order] = np.concatenate(([0], np.cumsum(num_steps)))
    return led_numbers - led_numbers[0]


def _count_spacings(pixel_distances: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Count the LED spacings that lie between successive LEDs of a strip, 1 for adjacent LEDs.

    A distance is divided by the length of a spacing at its place, which is taken from the distances next to it.
    The numbers of spacings in those are not known at first, so the calculation starts with the median of the
    distances, which a few gaps do not change. It is repeated with the mean spacing of the neighbours, which is
    more precise than the median of distances in whole pixels, until the numbers no longer change.

    :param pixel_distances: Distances in pixels between successive LEDs along the strip.
    :type pixel_distances: np.ndarray
    :return: The numbers of spacings, and the distances in spacings they were rounded from.
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    num_distances = len(pixel_distances)
    if num_distances < 2:  # there is no other distance to compare it with
        return np.ones(num_distances, dtype=int), np.ones(num_distances)

    windows = [np.arange(max(i - NUM_NEIGHBOUR_SPACINGS, 0), min(i + NUM_NEIGHBOUR_SPACINGS + 1, num_distances))
               for i in range(num_distances)]
    spacings = np.array([np.median(pixel_distances[window]) for window in windows])
    num_steps = _round_to_steps(pixel_distances, spacings)
    neighbours = [window[window != i] for i, window in enumerate(windows)]
    for _ in range(20):  # a few rounds are enough, the limit only guards against alternating numbers
        spacings = np.array([pixel_distances[i].sum() / num_steps[i].sum() for i in neighbours])
        previous, num_steps = num_steps, _round_to_steps(pixel_distances, spacings)
        if np.array_equal(num_steps, previous):
            break
    return num_steps, pixel_distances / spacings


def _round_to_steps(pixel_distances: np.ndarray, spacings: np.ndarray) -> np.ndarray:
    """Round the distances to whole numbers of spacings of at least 1, as no two LEDs are at the same place."""
    return np.maximum(np.rint(pixel_distances / spacings), 1).astype(int)


def _check_length(led_array: int, num_leds: int, num_spacings: int, edge_distance: float,
                  led_pitch: Optional[float]) -> None:
    """
    Print the LED spacing the edge coordinates of an array result in and compare it with the one of the strip.

    This also shows LEDs that are missing at the ends of the strip, which leave no gap in the image. It is not
    known which of the edge coordinates is wrong, so a difference is warned about, but not corrected.

    :param led_array: Index of the LED array.
    :type led_array: int
    :param num_leds: Number of LEDs in the array.
    :type num_leds: int
    :param num_spacings: Number of spacings between the edge LEDs.
    :type num_spacings: int
    :param edge_distance: Distance [m] between the coordinates of the edge LEDs.
    :type edge_distance: float
    :param led_pitch: Distance [m] between adjacent LEDs on the strip, None if it is not known.
    :type led_pitch: float or None
    """
    print(f'LED array {led_array}: {num_leds} LEDs, {num_spacings} spacings of '
          f'{1000 * edge_distance / num_spacings:.2f} mm between edge coordinates {edge_distance:.3f} m apart')
    if led_pitch is None:
        return
    length = num_spacings * led_pitch
    if abs(edge_distance - length) > LENGTH_TOLERANCE:
        warnings.warn(f'LED array {led_array}: the edge coordinates are {edge_distance:.3f} m apart, but '
                      f'{num_spacings} spacings of led_pitch = {led_pitch:g} m are {length:.3f} m long, a difference '
                      f'of {1000 * (edge_distance - length):+.0f} mm. The LEDs are placed by the edge coordinates. '
                      f'Check in config.ini that led_array_edge_coordinates holds the centres of the very LEDs '
                      f'named in led_array_edge_indices, which are not the ends of the strip if LEDs are missing '
                      f'there, and that led_pitch is right.')


# uses least squares to fit a plane through the points, projects the points onto the plane and changes the coordinate
# system such that there is a width axis in [0,inf) and a height axis which stays the same as the z axis
def _calculate_2d_coordinates(points: np.ndarray) -> np.ndarray:
    """
    Calculate 2D coordinates by projecting 3D points onto a plane.

    :param points: An array of 3D points.
    :type points: np.ndarray
    :return: An array of 2D coordinates.
    :rtype: np.ndarray
    """
    if points.shape[1] == 3 and points.shape[0] != 3:
        points = points.T
    plane = _fit_plane(points)
    projections = _project_points_to_plane(points, plane)
    return _get_plane_coordinates(projections, plane)


def _fit_plane(points: np.ndarray) -> np.ndarray:
    """
    Fit a plane through the given points using the least squares method.

    :param points: An array of points with 3d physical coordinates to fit the plane through.
    :type points: np.ndarray
    :return: The optimization coefficients of the fitted plane.
    :rtype: np.ndarray
    """
    def plane_func(point, a, b, d):
        return -1. / b * (a * point[0] + d)

    popt, pcov = curve_fit(plane_func, points, points[1])
    popt = np.insert(popt, 2, 0)
    return popt


def _project_points_to_plane(points: np.ndarray, plane: np.ndarray) -> np.ndarray:
    """
    Project points onto a specified plane.

    :param points: An array of points to project with 3d physical coordinates to fit the plane through.
    :type points: np.ndarray
    :param plane: The coefficients of the plane as normal vector.
    :type plane: np.ndarray
    :return: An array of the projected points onto the plane with 3d physical coordinates.
    :rtype: np.ndarray
    """
    t = -(plane[0] * points[0] + plane[1] * points[1] + plane[3]) / (plane[0] ** 2 + plane[1] ** 2)
    t = np.atleast_2d(t)
    plane = np.atleast_2d(plane[0:3])
    print(points.shape, plane.T.shape, t.shape)
    projection = points + plane.T * t
    return projection


# Transforms the coordinate system of points on a plane orthogonal to the xy-plane from 3D to 2D.
def _get_plane_coordinates(points: np.ndarray, plane: np.ndarray) -> np.ndarray:
    """
    Convert 3D points on a plane to 2D plane coordinates.

    :param points:An array of points to project with 3d physical coordinates on a plane.
    :type points: np.ndarray
    :param plane: The coefficients of the plane as normal vector.
    :type plane: np.ndarray
    :return: An array of the 2D physical coordinates of the points on the plane.
    :rtype: np.ndarray
    """
    plane_coordinates = np.ndarray((2, points.shape[1]))

    # move the plane so it goes through the origin
    y = points[1] + plane[3] / plane[1]

    # coordinate transformation x -> width
    plane_coordinates[0] = np.sqrt(points[0] ** 2 + y ** 2) / (np.dot([0, 1], plane[0:2]) / np.linalg.norm(plane[0:2]))

    # transform so width is in [0,inf)
    plane_coordinates[0] = plane_coordinates[0] - np.min(plane_coordinates[0])

    plane_coordinates[1] = points[2]
    return plane_coordinates
