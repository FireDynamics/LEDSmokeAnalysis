"""Unit tests for the physical coordinates computed from the edge LEDs of a LED array.

led_array_edge_coordinates holds the coordinates of the two LEDs of led_array_edge_indices in
the same order, while step 2 writes the LED array indices file in the reverse order of the
array: the coordinates that come first in the config belong to the *last* LED of that file.
Pairing them the other way round mirrors the height of every LED of the array without leaving a
trace in the result, because the edge LEDs alone decide where the others are placed. The LED
array indices file is therefore written here by step 2 itself instead of by hand.

By default, the LEDs between the edges are placed at equal spacings. The perspective and the distortion of
the lens shift them in the image, so the strips of these tests are seen by a pinhole camera with
a distorting lens and their LEDs are found at whole pixels. Step 2 numbers the LEDs of an array
consecutively, so a missing LED only shows by the gap it leaves in the image.

The legacy placement, led_placement = pixel_interpolation, has to reproduce the coordinates of
LEDSA up to 0.13.0, so it is compared with coordinates computed by that version.
"""
import warnings

import numpy as np
import pytest

from ledsa.core.ConfigData import EQUAL_SPACING, PIXEL_INTERPOLATION, ConfigData
from ledsa.data_extraction.step_2_functions import generate_led_array_indices_files
from ledsa.ledpositions.coordinates import _calculate_3d_coordinates

TOP_EDGE_LED = 0  # named first in led_array_edge_indices, so its coordinates come first
MIDDLE_LED = 1
BOT_EDGE_LED = 2
LED_ARRAY = [TOP_EDGE_LED, MIDDLE_LED, BOT_EDGE_LED]
PIXEL_POSITIONS = {TOP_EDGE_LED: (50, 100), MIDDLE_LED: (150, 100), BOT_EDGE_LED: (250, 100)}
TOP_EDGE_COORDINATES = (0.0, 4.0, 3.0)
BOT_EDGE_COORDINATES = (0.0, 4.0, 1.0)

NUM_LEDS = 120
CAMERA_HEIGHT = 1.5
# From near and low to far and high, so that the depth changes by a factor of 1.5 along the strip
OBLIQUE_STRIP = ((-0.8, 3.4, 0.5), (0.6, 5.1, 2.6))
VERTICAL_STRIP = ((0.3, 4.0, 2.7), (0.3, 4.0, 0.3))

# Coordinates LEDSA 0.13.0 computed for LEDs of the oblique strip, by LED ID
COORDINATES_OF_0_13_0 = {
    0: (-0.8, 3.4, 0.5),
    1: (-0.7826198675393222, 3.4211044465593945, 0.5260701986910169),
    30: (-0.3333864964059594, 3.9666021115070498, 1.199920255391061),
    60: (0.04412138366335672, 4.4250045373055045, 1.7661820754950348),
    90: (0.3523961790289253, 4.7993382173922665, 2.228594268543388),
    118: (0.5923002251076391, 5.09065027334499, 2.5884503376614587),
    119: (0.6, 5.1, 2.6),
}


def create_analysis_files(tmp_path, monkeypatch, led_arrays, pixel_positions, edge_coordinates,
                          led_pitch=None, led_placement=EQUAL_SPACING) -> None:
    """Write the config and the step 1 and step 2 results of LED arrays.

    :param led_arrays: LED IDs of every array, from the first to the last edge LED.
    :param pixel_positions: Pixel position of every LED by its ID.
    :param edge_coordinates: Coordinates of the first and the last edge LED of every array.
    """
    monkeypatch.chdir(tmp_path)
    ConfigData(load_config_file=False, img_directory='imgs/', img_name_string='img{:04d}.jpg',
               num_arrays=len(led_arrays), led_pitch=led_pitch, led_placement=led_placement,
               led_array_edge_indices=' '.join(f'{array[0]} {array[-1]}' for array in led_arrays),
               led_array_edge_coordinates=' '.join(str(value) for edges in edge_coordinates
                                                   for edge in edges for value in edge))

    (tmp_path / 'analysis').mkdir(exist_ok=True)
    search_areas = '\n'.join(f'{led_id},{row},{column}' for led_id, (row, column) in
                             sorted(pixel_positions.items()))
    search_areas_path = tmp_path / 'analysis' / 'led_search_areas.csv'
    search_areas_path.write_text(search_areas + '\n', encoding='utf-8')
    generate_led_array_indices_files(led_arrays)


def fail_on_input(monkeypatch) -> None:
    """Let a prompt fail the test, so an option already in the config cannot be asked for again."""
    def fail(prompt=''):
        raise AssertionError(f'asked for an option that is set in the config: {prompt}')

    monkeypatch.setattr('builtins.input', fail)


def coordinates_of_leds(tmp_path, monkeypatch, led_arrays=(LED_ARRAY,), pixel_positions=None,
                        edge_coordinates=((TOP_EDGE_COORDINATES, BOT_EDGE_COORDINATES),),
                        **options) -> dict:
    """Return the computed physical coordinates of every LED by its ID.

    :param options: led_pitch and led_placement of the config.
    """
    create_analysis_files(tmp_path, monkeypatch, led_arrays, pixel_positions or PIXEL_POSITIONS,
                          edge_coordinates, **options)
    fail_on_input(monkeypatch)
    computed = _calculate_3d_coordinates()
    return {int(row[0]): row[-3:] for row in computed}


def leds_on_strip(strip, num_leds=NUM_LEDS) -> np.ndarray:
    """Return the physical positions of LEDs at equal spacings from one edge to the other."""
    return np.linspace(*strip, num_leds)


def see_leds(positions, focal_length=4500, distortion=-0.06) -> np.ndarray:
    """Return the whole pixels a camera at (0, 0, CAMERA_HEIGHT) looking along y sees LEDs at."""
    x, depth, z = np.transpose(positions)
    image = np.column_stack(((CAMERA_HEIGHT - z) / depth, x / depth))
    image *= 1 + distortion * np.sum(image ** 2, axis=1, keepdims=True)
    return np.rint(2500 + focal_length * image).astype(int)


def coordinates_of_strip(tmp_path, monkeypatch, strip, pixel_positions, **kwargs) -> np.ndarray:
    """Return the coordinates computed for the LEDs of a single strip, numbered as step 2 does."""
    led_ids = list(range(len(pixel_positions)))
    computed = coordinates_of_leds(tmp_path, monkeypatch, led_arrays=[led_ids],
                                   pixel_positions=dict(zip(led_ids, pixel_positions)),
                                   edge_coordinates=[strip], **kwargs)
    return np.array([computed[led_id] for led_id in led_ids])


@pytest.fixture
def no_warnings():
    """Let a warning fail the test."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


def test_the_edge_leds_get_the_coordinates_they_are_configured_with(tmp_path, monkeypatch):
    coordinates = coordinates_of_leds(tmp_path, monkeypatch)

    assert coordinates[TOP_EDGE_LED] == pytest.approx(TOP_EDGE_COORDINATES)
    assert coordinates[BOT_EDGE_LED] == pytest.approx(BOT_EDGE_COORDINATES)


def test_the_led_between_the_edges_is_interpolated(tmp_path, monkeypatch):
    coordinates = coordinates_of_leds(tmp_path, monkeypatch)

    assert coordinates[MIDDLE_LED] == pytest.approx(np.mean([TOP_EDGE_COORDINATES,
                                                             BOT_EDGE_COORDINATES], axis=0))


def test_every_array_is_placed_between_its_own_edges(tmp_path, monkeypatch):
    leds = np.concatenate([leds_on_strip(OBLIQUE_STRIP), leds_on_strip(VERTICAL_STRIP)])
    led_ids = list(range(2 * NUM_LEDS))

    coordinates = coordinates_of_leds(tmp_path, monkeypatch,
                                      led_arrays=[led_ids[:NUM_LEDS], led_ids[NUM_LEDS:]],
                                      pixel_positions=dict(zip(led_ids, see_leds(leds))),
                                      edge_coordinates=[OBLIQUE_STRIP, VERTICAL_STRIP])

    assert np.array([coordinates[led_id] for led_id in led_ids]) == pytest.approx(leds)


def test_an_array_of_a_single_led_is_reported(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='LED array 0 are at the same pixel position'):
        coordinates_of_leds(tmp_path, monkeypatch, led_arrays=[[MIDDLE_LED]])


class TestPerspectiveAndDistortion:
    def test_the_image_of_the_oblique_strip_is_not_linear(self):
        # otherwise the next test would not tell equal spacings from equal distances in the image
        pixels = see_leds(leds_on_strip(OBLIQUE_STRIP))
        direction = pixels[-1] - pixels[0]
        fractions = (pixels - pixels[0]) @ direction / (direction @ direction)
        error = np.abs(fractions - np.linspace(0, 1, NUM_LEDS)).max()
        assert error * (OBLIQUE_STRIP[1][2] - OBLIQUE_STRIP[0][2]) > 0.1

    @pytest.mark.parametrize('strip', [OBLIQUE_STRIP, OBLIQUE_STRIP[::-1], VERTICAL_STRIP])
    def test_leds_are_placed_at_equal_spacings(self, tmp_path, monkeypatch, no_warnings, strip):
        leds = leds_on_strip(strip)
        computed = coordinates_of_strip(tmp_path, monkeypatch, strip, see_leds(leds))
        assert computed == pytest.approx(leds)


class TestMissingLeds:
    @pytest.mark.parametrize('missing', [[40], [1], [NUM_LEDS - 2], [20, 22, 23, 70],
                                         list(range(50, 58))],
                             ids=['one', 'next to the first edge', 'next to the last edge',
                                  'several', 'eight in a row'])
    def test_missing_leds_are_counted(self, tmp_path, monkeypatch, no_warnings, missing):
        leds = leds_on_strip(OBLIQUE_STRIP)
        found = np.delete(np.arange(NUM_LEDS), missing)
        computed = coordinates_of_strip(tmp_path, monkeypatch, OBLIQUE_STRIP, see_leds(leds)[found])
        assert computed == pytest.approx(leds[found])

    def test_gaps_are_printed(self, tmp_path, monkeypatch, capsys):
        pixels = see_leds(leds_on_strip(VERTICAL_STRIP))
        coordinates_of_strip(tmp_path, monkeypatch, VERTICAL_STRIP, np.delete(pixels, [40, 41], axis=0))
        assert 'LED array 0: 2 missing LED(s) between LED 39 and LED 40' in capsys.readouterr().out

    def test_a_long_gap_is_warned_about(self, tmp_path, monkeypatch):
        pixels = see_leds(leds_on_strip(VERTICAL_STRIP))
        with pytest.warns(UserWarning, match='uncertain between LED 39 and LED 40 .*taken as 16'):
            coordinates_of_strip(tmp_path, monkeypatch, VERTICAL_STRIP,
                                 np.delete(pixels, range(40, 55), axis=0))


class TestWrongLeds:
    def test_leds_in_the_wrong_order_are_put_right(self, tmp_path, monkeypatch, no_warnings):
        leds = leds_on_strip(OBLIQUE_STRIP)
        order = np.arange(NUM_LEDS)
        order[[30, 31]] = order[[31, 30]]
        computed = coordinates_of_strip(tmp_path, monkeypatch, OBLIQUE_STRIP, see_leds(leds)[order])
        assert computed == pytest.approx(leds[order])

    def test_a_reflection_between_two_leds_is_warned_about(self, tmp_path, monkeypatch):
        pixels = see_leds(leds_on_strip(VERTICAL_STRIP))
        reflection = np.rint(pixels[40:42].mean(axis=0)).astype(int)
        with pytest.warns(UserWarning, match='LED array 0: .*between LED 40 and LED 41 .*LED 42'):
            coordinates_of_strip(tmp_path, monkeypatch, VERTICAL_STRIP,
                                 np.insert(pixels, 41, reflection, axis=0))

    def test_a_warning_names_only_some_of_many_distances(self, tmp_path, monkeypatch):
        # a strip of eight pieces, joined with gaps of half a spacing
        rows = np.cumsum(np.tile([20, 20, 20, 20, 20, 30], 8))
        with pytest.warns(UserWarning, match='and 3 more') as caught:
            coordinates_of_strip(tmp_path, monkeypatch, VERTICAL_STRIP, [(row, 100) for row in rows])
        assert str(caught[0].message).count(' spacings, taken as ') == 5


class TestLengthCheck:
    """The vertical strip is 2.4 m long."""
    pitch = 2.4 / (NUM_LEDS - 1)

    def run(self, tmp_path, monkeypatch, strip=VERTICAL_STRIP, missing=(), led_pitch=pitch):
        pixels = np.delete(see_leds(leds_on_strip(VERTICAL_STRIP)), list(missing), axis=0)
        return coordinates_of_strip(tmp_path, monkeypatch, strip, pixels, led_pitch=led_pitch)

    def test_matching_edge_coordinates(self, tmp_path, monkeypatch, no_warnings):
        self.run(tmp_path, monkeypatch)

    def test_a_gap_counts_towards_the_length(self, tmp_path, monkeypatch, no_warnings):
        self.run(tmp_path, monkeypatch, missing=[40, 41, 42])

    def test_the_uncertainty_of_a_tape_measure_is_accepted(self, tmp_path, monkeypatch, no_warnings):
        self.run(tmp_path, monkeypatch, strip=((0.3, 4.0, 2.715), (0.3, 4.0, 0.3)))

    def test_missing_leds_at_an_edge_are_warned_about(self, tmp_path, monkeypatch):
        # The edge coordinates are those of the whole strip, the last LEDs of which were not found
        missing = range(NUM_LEDS - 6, NUM_LEDS)
        with pytest.warns(UserWarning, match=r'2\.400 m apart, but 113 spacings .*2\.279 m long.*\+121 mm'):
            computed = self.run(tmp_path, monkeypatch, missing=missing)
        # which edge is wrong is not known, so the LEDs stay between the given ones
        assert computed[0] == pytest.approx(VERTICAL_STRIP[0])
        assert computed[-1] == pytest.approx(VERTICAL_STRIP[1])

    def test_leds_missing_at_regular_distances_are_warned_about(self, tmp_path, monkeypatch):
        # Every other LED is missing, which looks in the image like a strip with twice the spacing
        with pytest.warns(UserWarning, match='but 59 spacings .*1.190 m long'):
            self.run(tmp_path, monkeypatch, missing=range(1, NUM_LEDS, 2))

    def test_without_a_pitch_only_the_spacing_is_printed(self, tmp_path, monkeypatch, capsys, no_warnings):
        self.run(tmp_path, monkeypatch, missing=range(NUM_LEDS - 6, NUM_LEDS), led_pitch=None)
        assert ('LED array 0: 114 LEDs, 113 spacings of 21.24 mm between edge coordinates 2.400 m apart'
                in capsys.readouterr().out)


class TestLegacyPlacement:
    def run(self, tmp_path, monkeypatch, strip, pixel_positions, **options) -> np.ndarray:
        return coordinates_of_strip(tmp_path, monkeypatch, strip, pixel_positions,
                                    led_placement=PIXEL_INTERPOLATION, **options)

    def test_the_coordinates_of_0_13_0_are_reproduced(self, tmp_path, monkeypatch, no_warnings):
        computed = self.run(tmp_path, monkeypatch, OBLIQUE_STRIP, see_leds(leds_on_strip(OBLIQUE_STRIP)))
        assert {led_id: tuple(computed[led_id]) for led_id in COORDINATES_OF_0_13_0} == {
            led_id: pytest.approx(expected, abs=1e-9) for led_id, expected in COORDINATES_OF_0_13_0.items()}

    def test_a_missing_led_does_not_move_the_others(self, tmp_path, monkeypatch, no_warnings):
        pixels = see_leds(leds_on_strip(OBLIQUE_STRIP))
        all_leds = self.run(tmp_path, monkeypatch, OBLIQUE_STRIP, pixels)
        without = self.run(tmp_path, monkeypatch, OBLIQUE_STRIP, np.delete(pixels, 40, axis=0))
        assert without == pytest.approx(np.delete(all_leds, 40, axis=0))

    def test_a_strip_in_line_with_the_corner_of_the_image(self, tmp_path, monkeypatch, no_warnings):
        # 0.13.0 solved a singular system of equations for this strip
        pixels = [(row, row) for row in (1000, 1500, 2000, 2500, 3000)]
        computed = self.run(tmp_path, monkeypatch, VERTICAL_STRIP, pixels)
        assert computed == pytest.approx(leds_on_strip(VERTICAL_STRIP, 5))

    def test_spacings_are_not_checked_without_a_pitch(self, tmp_path, monkeypatch, capsys, no_warnings):
        pixels = see_leds(leds_on_strip(VERTICAL_STRIP))
        reflection = np.rint(pixels[40:42].mean(axis=0)).astype(int)
        self.run(tmp_path, monkeypatch, VERTICAL_STRIP,
                 np.delete(np.insert(pixels, 41, reflection, axis=0), 80, axis=0))
        output = capsys.readouterr().out
        assert 'missing LED(s)' not in output
        assert 'legacy led_placement = pixel_interpolation' in output

    def test_the_pitch_checks_the_length_but_moves_no_led(self, tmp_path, monkeypatch):
        pixels = see_leds(leds_on_strip(VERTICAL_STRIP))[:-6]
        unchecked = self.run(tmp_path, monkeypatch, VERTICAL_STRIP, pixels)
        with pytest.warns(UserWarning, match=r'but 113 spacings .*\+121 mm'):
            checked = self.run(tmp_path, monkeypatch, VERTICAL_STRIP, pixels,
                               led_pitch=2.4 / (NUM_LEDS - 1))
        assert np.array_equal(checked, unchecked)

    def test_the_warning_about_spacings_says_that_they_move_no_led(self, tmp_path, monkeypatch):
        pixels = np.delete(see_leds(leds_on_strip(VERTICAL_STRIP)), range(40, 55), axis=0)
        with pytest.warns(UserWarning, match='a wrong number does not shift the LEDs'):
            self.run(tmp_path, monkeypatch, VERTICAL_STRIP, pixels, led_pitch=2.4 / (NUM_LEDS - 1))


class TestPlacementOfTheConfig:
    def create_config(self, tmp_path, monkeypatch, line):
        """Write the files of the oblique strip, with line in place of led_placement in the config."""
        pixels = see_leds(leds_on_strip(OBLIQUE_STRIP))
        create_analysis_files(tmp_path, monkeypatch, [list(range(NUM_LEDS))],
                              dict(enumerate(pixels)), [OBLIQUE_STRIP])
        fail_on_input(monkeypatch)
        path = tmp_path / 'config.ini'
        template_line = f'led_placement = {EQUAL_SPACING}'
        text = path.read_text(encoding='utf-8')
        assert text.count(template_line) == 1
        path.write_text(text.replace(template_line, line), encoding='utf-8')
        return path

    @pytest.mark.parametrize('line', ['', 'led_placement = None', 'led_placement ='],
                             ids=['config of an earlier version', 'None', 'empty'])
    def test_equal_spacings_are_used_and_written_to_a_config_without_it(self, tmp_path, monkeypatch,
                                                                        capsys, line):
        path = self.create_config(tmp_path, monkeypatch, line)
        comments = [text for text in path.read_text(encoding='utf-8').splitlines() if '#' in text]

        computed = _calculate_3d_coordinates()

        assert computed[:, -3:] == pytest.approx(leds_on_strip(OBLIQUE_STRIP))
        assert 'Note: config.ini did not set led_placement' in capsys.readouterr().out
        assert ConfigData().get_led_placement() == EQUAL_SPACING
        saved = path.read_text(encoding='utf-8').splitlines()
        assert [text for text in saved if '#' in text] == comments

        capsys.readouterr()
        _calculate_3d_coordinates()
        assert 'Note:' not in capsys.readouterr().out

    @pytest.mark.parametrize('placement', [EQUAL_SPACING, PIXEL_INTERPOLATION])
    def test_a_placement_in_the_config_is_kept(self, tmp_path, monkeypatch, capsys, placement):
        path = self.create_config(tmp_path, monkeypatch, f'led_placement = {placement}')
        before = path.read_text(encoding='utf-8')
        _calculate_3d_coordinates()
        assert path.read_text(encoding='utf-8') == before
        assert 'Note:' not in capsys.readouterr().out

    def test_a_config_is_not_changed_by_a_failed_run(self, tmp_path, monkeypatch):
        path = self.create_config(tmp_path, monkeypatch, '')
        before = path.read_text(encoding='utf-8')
        generate_led_array_indices_files([[MIDDLE_LED]])
        with pytest.raises(ValueError, match='at the same pixel position'):
            _calculate_3d_coordinates()
        assert path.read_text(encoding='utf-8') == before

    @pytest.mark.parametrize('value', ['legacy', 'equal_spacing  # the default'])
    def test_an_unknown_placement_is_reported(self, tmp_path, monkeypatch, value):
        self.create_config(tmp_path, monkeypatch, f'led_placement = {value}')
        with pytest.raises(ValueError, match=f"holds '{value}', while it takes equal_spacing or "
                                             f"pixel_interpolation"):
            _calculate_3d_coordinates()

    def test_upper_case_is_accepted(self, tmp_path, monkeypatch):
        self.create_config(tmp_path, monkeypatch, 'led_placement = Pixel_Interpolation')
        assert ConfigData().get_led_placement() == PIXEL_INTERPOLATION


class TestLedPitchOption:
    def config(self, tmp_path, monkeypatch, line) -> ConfigData:
        monkeypatch.chdir(tmp_path)
        text = f'[analyse_positions]\nnum_arrays = 1\n{line}\n'
        (tmp_path / 'config.ini').write_text(text, encoding='utf-8')
        return ConfigData()

    @pytest.mark.parametrize('line', ['', 'led_pitch = None', 'led_pitch = none', 'led_pitch ='],
                             ids=['config of an earlier version', 'None', 'none', 'empty'])
    def test_not_given(self, tmp_path, monkeypatch, line):
        assert self.config(tmp_path, monkeypatch, line).get_led_pitch() is None

    def test_the_template_gives_none(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        ConfigData(load_config_file=False)
        assert ConfigData().get_led_pitch() is None

    def test_given(self, tmp_path, monkeypatch):
        assert self.config(tmp_path, monkeypatch, 'led_pitch = 0.016667').get_led_pitch() == 0.016667

    @pytest.mark.parametrize('value', ['0', '-0.01', 'nan', 'inf', '16.7 mm'])
    def test_not_a_distance(self, tmp_path, monkeypatch, value):
        with pytest.raises(ValueError, match='led_pitch of config.ini holds'):
            self.config(tmp_path, monkeypatch, f'led_pitch = {value}').get_led_pitch()
