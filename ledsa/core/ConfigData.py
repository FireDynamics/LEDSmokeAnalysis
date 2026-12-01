import configparser as cp
import os.path
from datetime import datetime, timedelta
from typing import List, Optional

import numpy as np

from ledsa.core.config_file import report_removed_options, save_config
from ledsa.core.image_reading import AUTO_ROTATION, get_exif_datetime

# Options of config.ini that a release of LEDSA has removed, with what became of them. A config
# written by an older version still sets them, and loading it names them.
REMOVED_OPTIONS = {
    option: 'It belonged to the background corrections of step 3 (bgsub_sum_col_val, bgsub2_sum_col_val, '
            'sidebg_sum_col_val), which LEDSA 0.13.0 removed until they are validated; they are kept on the '
            'develop branch of the repository.'
    for option in ('sideband_distances', 'background_floor', 'sideband_exclusion_margin')
}


# Values of led_placement: how -coord places the LEDs between the edge LEDs of an array.
EQUAL_SPACING = 'equal_spacing'
PIXEL_INTERPOLATION = 'pixel_interpolation'  # legacy, the method of LEDSA up to 0.13.0
LED_PLACEMENTS = (EQUAL_SPACING, PIXEL_INTERPOLATION)


class ConfigData(cp.ConfigParser):
    """
    Class responsible for handling configuration data related to LEDSA.

    """
    def __init__(self, load_config_file=True, img_directory=None, search_area_radius=10, pixel_value_percentile=99.875, channel=0,
                 max_num_leds=None, num_arrays=None, num_cores=1, date=None, start_time=None, time_ref_img_id=None, time_ref_img_file=None, time_ref_img_time=None,
                 time_diff_to_image_time=None, img_name_string=None, num_img_overflow=None,
                 img_rotation=AUTO_ROTATION,
                 first_img_experiment_id=None, last_img_experiment_id=None, ref_img_id=None, ignore_led_indices=None,
                 led_array_edge_indices=None, led_array_edge_coordinates=None, first_img_analysis_id=None,
                 last_img_analysis_id=None, num_skip_imgs=0, ref_img_experiment_ids=None, num_skip_leds=0,
                 merge_led_array_indices=None, farfield_distances=None, led_pitch=None,
                 led_placement=EQUAL_SPACING):  # TODO: merge LED arrays
        """
        :param load_config_file: Determines whether to load the config file on initialization. Defaults to True.
        :type load_config_file: bool
        :param img_directory: Path to the image directory. Defaults to None.
        :type img_directory: str or None
        :param search_area_radius: Pixel radius of search area around each LED. Defaults to 10.
        :type search_area_radius: int
        :param pixel_value_percentile: Threshold percentile of pixel value for LED detection. Defaults to 99.875.
        :type pixel_value_percentile: float
        :param channel: Camera channel on which the LED should be detected. Defaults to 0. Can also be "all".
        :type channel: str or int
        :param max_num_leds: Maximum number of LEDs to be detected on the reference image. Defaults to None
        :type max_num_leds: int
        :param num_arrays: Number of LED arrays. Defaults to None.
        :type num_arrays: int or None
        :param num_cores: Number of CPU cores for (multicore) processing. If greater than 1, multicore processing is applied. Defaults to 1.
        :type num_cores: int
        :param date: Date of the experiment. Defaults to None. #TODO: format
        :type date: str or None
        :param start_time: Start time for the experiment. Will be calculated from first image if None. Defaults to None. #TODO: format
        :type start_time: str or None
        :param time_ref_img_id: ID of time reference image with a visible clock used for synchronization. Defaults to None.
        :type time_ref_img_id: str or None
        :param time_ref_img_file: File path of time reference image with a visible clock used for synchronization. Defaults to None.
        :type time_ref_img_file: str or None
        :param time_ref_img_time: Time shown on the time reference image with. Defaults to None. #TODO: format
        :type time_ref_img_time: str or None
        :param time_diff_to_image_time: Time difference in seconds to the actual image time. Defaults to None.
        :type time_diff_to_image_time: int or None
        :param img_name_string: Naming convention of the image files, for example 'img{}.jpg', or
            'img{:04d}.jpg' for the zero padded ids most cameras write. Defaults to None.
        :type img_name_string: str or None
        :param num_img_overflow: Maximal number an image file ID can have. Defaults to None.
        :type num_img_overflow: int or None
        :param img_rotation: Degrees the images are turned clockwise to be upright, one of 0, 90, 180 and 270.
            Defaults to 'auto', which takes the rotation from the metadata of every image.
        :type img_rotation: str or int
        :param first_img_experiment_id: ID of the first image of the experiment. Defaults to None.
        :type first_img_experiment_id: int or None
        :param last_img_experiment_id: ID of the last image of the experiment. Defaults to None.
        :type last_img_experiment_id: int or None
        :param ref_img_id: ID of the reference image used to identify and label the LEDs. Defaults to None.
        :type ref_img_id: int or None
        :param ignore_led_indices: Indices of LEDs to ignore during analysis. Defaults to None.
        :type ignore_led_indices: list[int] or None
        :param led_array_edge_indices: Pairs of LED indices of the edges of each LED array. Defaults to None.
        :type led_array_edge_indices: list[int] or None
        :param led_array_edge_coordinates: Physical positions of each LED array edges given in led_array_edge_indices. Defaults to None.
        :type led_array_edge_coordinates: list[float] or None
        :param first_img_analysis_id: ID of the first image for analysis. Defaults to None.
        :type first_img_analysis_id: int or None
        :param last_img_analysis_id: ID of the last image for analysis. Defaults to None.
        :type last_img_analysis_id: int or None
        :param num_skip_imgs: Number of images to skip during analysis. Defaults to 0.
        :type num_skip_imgs: int
        :param ref_img_experiment_ids: Experiment IDs of the images the LED intensities are normalized with.
            Defaults to None.
        :type ref_img_experiment_ids: str or None
        :param num_skip_leds: Only consider LEDs with ID divisible by skip_leds + 1. Defaults to 0.
        :type num_skip_leds: int
        :param merge_led_array_indices: Flag to merge LED arrays for analysis. Defaults to None. TODO: not a flag but list of arrays to merge?
        :type merge_led_array_indices: bool or None
        :param farfield_distances: Inner and outer distance in pixels across the LED strip of the far-field bands
            the pedestal of farbg_sum_col_val is estimated in, e.g. '150 300'. None, the default, estimates no
            pedestal: step 3 writes sum_col_val, mean_col_val and max_col_val only.
        :type farfield_distances: str or None
        :param led_pitch: Distance [m] between adjacent LEDs on the strips, e.g. 0.016667 for 60 LEDs per metre.
            The coordinates step checks the edge coordinates with it. None, the default, skips the check.
        :type led_pitch: float or None
        :param led_placement: How the coordinates step places the LEDs between the edge LEDs of an array:
            'equal_spacing', the default, or the legacy 'pixel_interpolation' of LEDSA up to 0.13.0.
        :type led_placement: str
        """
        cp.ConfigParser.__init__(self, allow_no_value=True)
        if load_config_file:
            self.load()
        else:
            self['DEFAULT'] = {}
            self.set('DEFAULT', '# Variables used in multiple parts of LEDSA.')
            self.set('DEFAULT', '   # Directory where the images for one experiment are stored.')
            self['DEFAULT']['   img_directory'] = str(img_directory)
            self.set('DEFAULT', '   # String representing the naming convention of the image files.')
            self['DEFAULT']['   img_name_string'] = str(img_name_string)
            self.set('DEFAULT', '   # Maximum number of image counter.')
            self['DEFAULT']['   num_img_overflow'] = str(num_img_overflow)
            self.set('DEFAULT', '   # Degrees the images have to be turned clockwise to be upright, for photos')
            self.set('DEFAULT', '   # taken with the camera on its side: 0, 90, 180 or 270. "auto" takes the')
            self.set('DEFAULT', '   # rotation from the metadata of every image, which is what cameras store.')
            self['DEFAULT']['   img_rotation'] = str(img_rotation)
            self.set('DEFAULT', '# Specify which images ar part of the experiment by image indices.')
            self['DEFAULT']['   first_img_experiment_id'] = str(first_img_experiment_id)
            self['DEFAULT']['   last_img_experiment_id'] = str(last_img_experiment_id)
            self.set('DEFAULT', '   # Number of CPUs, multicore processing is applied if > 1.')
            self['DEFAULT']['   num_cores'] = str(num_cores)
            self.set('DEFAULT', '')
            self.set('DEFAULT', '# Variables used to calculate the timeline of the experiment.')
            self.set('DEFAULT', '   # Date of the experiment.')
            self['DEFAULT']['   date'] = str(date)
            self.set('DEFAULT', '   # Beginning of the experiment, will be calculated from image with first_img_experiment_id if None.')
            self['DEFAULT']['   start_time'] = str(start_time)
            self.set('DEFAULT', '   # ID of time reference image name with a clock to calculate the offset of the camera time. Can be None,')
            self.set('DEFAULT', '   # if time_diff_to_img_time in seconds is given. You might also use time_ref_img_file instead.')
            self['DEFAULT']['   time_ref_img_id'] = str(time_ref_img_id)
            self.set('DEFAULT', '   # Path of time reference image with a clock to calculate the offset of the camera time. Can be None,')
            self.set('DEFAULT', '   # if time_diff_to_img_time in seconds is given. You might also use time_ref_img_id instead.')
            self['DEFAULT']['   time_ref_img_file'] = str(time_ref_img_file)
            self.set('DEFAULT', '   # Time shown on the time reference image')
            self['DEFAULT']['   time_ref_img_time'] = str(time_ref_img_time)
            self.set('DEFAULT', '   # Seconds the camera clock is ahead of the real time. Decimals are allowed.')
            self['DEFAULT']['   exif_time_infront_real_time'] = str(time_diff_to_image_time)

            self['find_search_areas'] = {}
            self.set('find_search_areas', '# Variables used to find the pixel positions of every led.')
            self.set('find_search_areas', '   # ID of reference image used to find and label the leds.')
            self['find_search_areas']['   ref_img_id'] = str(ref_img_id)
            self.set('find_search_areas', '   # Threshold percentile of pixel value to find LEDs on the reference image.')
            self['find_search_areas']['   pixel_value_percentile'] = str(pixel_value_percentile)
            self.set('find_search_areas', '   # Camera channel on which LEDs should be found, "all" only works for RAW '
                                          'image files')
            self['find_search_areas']['   channel'] = str(channel)
            self.set('find_search_areas', '   # Radius of pixels assigned to each LED')
            self['find_search_areas']['   search_area_radius'] = str(search_area_radius)
            self.set('find_search_areas', '   # Maximum number of LEDs to detect on the reference image')
            self['find_search_areas']['   max_num_leds'] = str(max_num_leds)

            self['analyse_positions'] = {}
            self.set('analyse_positions', '# Variables used to find the physical positions of every led')
            self.set('analyse_positions', '   # Number of LED arrays')
            self['analyse_positions']['   num_arrays'] = str(num_arrays)
            self.set('analyse_positions', '# Indices of LEDs to be ignored in further analysis')
            self['analyse_positions']['   ignore_led_indices'] = str(ignore_led_indices)
            self.set('analyse_positions', '   # Pairs of led indices of the edges of each led array')
            self['analyse_positions']['   led_array_edge_indices'] = str(led_array_edge_indices)
            self.set('analyse_positions', '   # Six coordinates per led array representing the physical positions of '
                                          'the')
            self.set('analyse_positions', '   # edges given in led_array_edge_indices, measured at the centres of '
                                          'these two LEDs.')
            self['analyse_positions']['   led_array_edge_coordinates'] = str(led_array_edge_coordinates)
            self.set('analyse_positions', '   # How -coord places the LEDs between the edges of an array, which has '
                                          'to be straight:')
            self.set('analyse_positions', '   # equal_spacing puts them at equal distances from each other.')
            self.set('analyse_positions', '   # pixel_interpolation (legacy) interpolates their pixel positions, as '
                                          'LEDSA up to 0.13.0 did.')
            self.set('analyse_positions', '   # It ignores the perspective and the distortion of the lens, use it to '
                                          'reproduce earlier results.')
            self['analyse_positions']['   led_placement'] = str(led_placement)
            self.set('analyse_positions', '   # Distance [m] between adjacent LEDs on the strips, e.g. 0.016667 for '
                                          '60 LEDs per metre.')
            self.set('analyse_positions', '   # -coord warns if the edge coordinates do not match it. None: no check.')
            self['analyse_positions']['   led_pitch'] = str(led_pitch)
            self.set('analyse_positions', '   # Indices of the LED arrays to merge for further analysis.')
            self['analyse_positions']['   merge_led_array_indices'] = str(merge_led_array_indices)

            self['analyse_photo'] = {}
            self.set('analyse_photo', '# Variables used for the final fitting of the intensity function.')
            self.set('analyse_photo', ' ')
            self.set('analyse_photo', '# Specify which images are used for analysis by image indices.')
            self['analyse_photo']['   first_img_analysis_id'] = str(first_img_analysis_id)
            self['analyse_photo']['   last_img_analysis_id'] = str(last_img_analysis_id)
            self.set('analyse_photo', '   # In the analysis, only images are considered with id dividable by skip_imgs + 1.')
            self['analyse_photo']['   num_skip_imgs'] = str(num_skip_imgs)
            self.set('analyse_photo', '   # Experiment IDs of the images the LED intensities are normalized with,')
            self.set('analyse_photo', '   # separated by spaces. They are analysed whatever num_skip_imgs leaves out')
            self.set('analyse_photo', '   # and are never summarized by average_images, so that the reference window')
            self.set('analyse_photo', '   # keeps the time span it is meant to have. None: the analysis takes its reference images')
            self.set('analyse_photo', '   # from num_ref_images or ref_img_indices of config_analysis.ini.')
            self['analyse_photo']['   ref_img_experiment_ids'] = str(ref_img_experiment_ids)
            self.set('analyse_photo', '   # In the analysis, only LEDs are considered with id dividable by skip_leds + 1.')
            self['analyse_photo']['   num_skip_leds'] = str(num_skip_leds)
            self.set('analyse_photo', '   # Pedestal of the search areas from the far field of the LED strips (farbg_sum_col_val):')
            self.set('analyse_photo', '   # inner and outer distance in pixels across the strip of the bands on both of its sides,')
            self.set('analyse_photo', '   # e.g. 150 300. The bands have to lie beyond the light of the LEDs and of their halo.')
            self.set('analyse_photo', '   # None: no pedestal is estimated.')
            self['analyse_photo']['   farfield_distances'] = str(farfield_distances)

            with open('config.ini', 'w', encoding='utf-8') as configfile:
                self.write(configfile)
            print('config.ini created')

    def get(self, section, option, *, raw=False, vars=None, fallback='None') -> str:
        """
        Retrieve a config value, returning 'None' by default if the key is missing.

        :param section: Section name in the configuration.
        :param option: Option name within the section.
        :param raw: If True, interpolation is not performed.
        :param vars: Additional variables for interpolation.
        :param fallback: Value to return if the key is missing. Defaults to 'None'.
        :return: The configuration value as a string.
        :rtype: str
        """
        return super().get(section, option, raw=raw, vars=vars, fallback=fallback)

    def load(self) -> None:
        """
        Loads the configuration data from 'config.ini' file.

        Raises:
            FileNotFoundError: If 'config.ini' is not found in the working directory.
        """
        try:
            with open('config.ini', encoding='utf-8-sig') as config_file:
                self.read_file(config_file)
        except FileNotFoundError:
            print('config.ini not found in working directory! Please create it with argument "--config".')
        print('config.ini loaded')
        report_removed_options(self, 'config.ini', REMOVED_OPTIONS)

    def save(self) -> None:
        """
        Saves the current configuration to 'config.ini' file.

        The comments of the file, which hold the help texts of the options, are kept.
        """
        save_config(self, 'config.ini')
        print('config.ini saved')

    def get_ref_img_experiment_ids(self) -> Optional[List[int]]:
        """
        Experiment IDs of the images the LED intensities are normalized with.

        The IDs are the ones the image names are built from, as first_img_experiment_id and
        ref_img_id are, and not the analysis IDs that config_analysis.ini names. A configuration
        written before the option existed holds none, which is read as None.

        :return: The configured experiment IDs, or None if none are named.
        :rtype: Optional[List[int]]
        :raises ValueError: If the option holds something other than whitespace separated integers.
        """
        raw = self.get('analyse_photo', 'ref_img_experiment_ids').strip()
        if raw.lower() == 'none' or raw == '':
            return None
        try:
            return [int(img_id) for img_id in raw.split()]
        except ValueError:
            raise ValueError(f"ref_img_experiment_ids of config.ini holds '{raw}', while it takes the "
                             f"experiment IDs of the images used for normalization, separated by "
                             f"spaces, or None.")

    def get_led_pitch(self) -> Optional[float]:
        """
        Distance between adjacent LEDs on the strips, which the edge coordinates are checked with.

        A configuration written before the option existed holds none, which is read as None.

        :return: The configured distance [m], or None if it is not given.
        :rtype: Optional[float]
        :raises ValueError: If the option holds something other than a positive, finite number.
        """
        raw = self.get('analyse_positions', 'led_pitch').strip()
        if raw.lower() == 'none' or raw == '':
            return None
        try:
            led_pitch = float(raw)
        except ValueError:
            led_pitch = np.nan
        if not np.isfinite(led_pitch) or led_pitch <= 0:
            raise ValueError(f"led_pitch of config.ini holds '{raw}', while it takes the distance [m] between "
                             f"adjacent LEDs on the strips as a positive number, e.g. 0.016667 for 60 LEDs per "
                             f"metre, or None.")
        return led_pitch

    def get_led_placement(self) -> Optional[str]:
        """
        How the coordinates step places the LEDs between the edge LEDs of an array.

        :return: One of LED_PLACEMENTS, or None if the configuration does not say, as one written before the
            option existed.
        :rtype: Optional[str]
        :raises ValueError: If the option holds anything else.
        """
        raw = self.get('analyse_positions', 'led_placement').strip()
        if raw.lower() == 'none' or raw == '':
            return None
        if raw.lower() not in LED_PLACEMENTS:
            raise ValueError(f"led_placement of config.ini holds '{raw}', while it takes {EQUAL_SPACING} or "
                             f"{PIXEL_INTERPOLATION}, without a comment on the same line.")
        return raw.lower()

    def get2dnparray(self, section, option, num_col=2, dtype=int) -> np.ndarray:
        """
        Extracts a 2D NumPy array from multi-line/ multi-column inputs the configuration.

        :param section: Section name in the configuration.
        :type section: str
        :param option: Option name within the section.
        :type option: str
        :param num_col: Number of columns expected in the array. Defaults to 2.
        :type num_col: int or 'var'
        :param dtype: Data type of the elements in the output array. Defaults to int.
        :type dtype: type
        :return: 2D array from the configuration.
        :rtype: :class:`numpy.ndarray` or None
        """
        if self[section][option] == 'None':
            return None
        if num_col == 'var':
            indices_array = [i for i in self[section][option].split('\n')]
            indices_array = [i for i in indices_array if i]  # Remove empty strings
            indices = []
            for i in indices_array:
                indices.append([dtype(j) for j in i.split()])
            return indices

        indices_tmp = [dtype(i) for i in self[section][option].split()]
        indices = np.zeros((len(indices_tmp) // num_col, num_col), dtype=dtype)
        for i in range(len(indices_tmp) // num_col):
            indices[i][:] = indices_tmp[num_col * i:num_col * i + num_col]
            # indices[i][1] = indices_tmp[2 * i + 1]
        return indices

    def get_datetime(self, option='start_time') -> None:
        """
        Retrieves a datetime object from the configuration based on a provided option.

        :param option: The option name for which the datetime is required. Defaults to 'start_time'.
        :type option: str
        :return: Datetime object corresponding to the option.
        :rtype: datetime.datetime
        """
        time = self['DEFAULT'][option]
        date = self['DEFAULT']['date']
        try:
            date_time = _get_datetime_from_str(date, time)
        except Exception as e:
            print(e)
            exit(1)
        else:
            return date_time

    def in_img_dir(self) -> None:
        """
        Prompts the user for the image directory path and updates the configuration.
        """
        self['DEFAULT']['img_directory'] = input('Please give the path where the images are stored: ')

    def in_first_img_experiment_id(self) -> None:
        """
        Prompts the user for the ID of the first image of the experiment and updates the configuration.
        """
        self['DEFAULT']['first_img_experiment_id'] = input('Please give the ID of the first image of the experiment: ')

    def in_last_img_experiment_id(self) -> None:
        """
        Prompts the user for the ID of the last image of the experiment and updates the configuration.
        """
        self['DEFAULT']['last_img_experiment_id'] = input('Please give the ID of the last image image of the experiment: ')

    def in_ref_img_id(self) -> None:
        """
        Prompts the user for the ID of the reference image and updates the configuration.
        """
        self['find_search_areas']['ref_img_id'] = input('Please give the ID of the reference image, from where the'
                                                           ' led positions are calculated: ')

    def in_max_num_leds(self) -> None:
        """
        Prompts the user for the maximum number of LEDs to be detected on the reference image.
        """
        self['find_search_areas']['max_num_leds'] = input('Please give the maximum number of LEDs to be detected on the reference '
                                            'image: ')

    def in_time_ref_img_id(self) -> None: #
        """
        Prompts the user for the time reference image name and updates the configuration.
        """
        self['DEFAULT']['time_ref_img_id'] = input('Please give the ID of the time reference image, the image where a clock '
                                            'is visible, to synchronise multiple cameras in one experiment. Type "None" if you want to set the file path of the time reference image in the next step: ')

    def in_time_ref_img_file(self) -> None:  #
        """
        Prompts the user for the file path of the time reference image and updates the configuration.
        """
        self['DEFAULT']['time_ref_img_file'] = input(
            'Please provide the file path of the time reference image, the image where a clock '
            'is visible, to synchronise multiple cameras in one experiment: ')

    def in_num_arrays(self) -> None:
        """
        Prompts the user for the number of LED arrays and updates the configuration.
        """
        self['analyse_positions']['num_arrays'] = input('Please give the number of LED arrays: ')

    def in_time_diff_to_img_time(self) -> None:
        """
        Update the configuration with the time difference between the reference image's timestamp and the real time.
        If the 'time_ref_img_time' is not set, prompts the user to provide the time shown on the clock in the time reference image.
        """
        import warnings

        # A config that names the time reference image one way does not carry the option of the other,
        # so both are read through get, whose fallback stands for an option that is not set.
        time_ref_img_id = self.get('DEFAULT', 'time_ref_img_id')
        time_ref_img_file = self.get('DEFAULT', 'time_ref_img_file')
        has_id = time_ref_img_id != 'None'
        has_file = time_ref_img_file != 'None'

        if not has_id and not has_file:
            raise ValueError(
                "Neither 'time_ref_img_id' nor 'time_ref_img_file' is set. "
                "Please provide at least one to identify the time reference image."
            )

        if has_id:
            generated_path = os.path.abspath(os.path.join(
                self['DEFAULT']['img_directory'],
                # the ID is read as a string, a format spec like {:04d} needs it as a number
                self['DEFAULT']['img_name_string'].format(int(time_ref_img_id))
            ))

        if has_file:
            direct_path = os.path.abspath(time_ref_img_file)

        if has_id and has_file:
            if generated_path != direct_path:
                warnings.warn(
                    f"The path generated from 'time_ref_img_id' ({generated_path}) differs from "
                    f"'time_ref_img_file' ({direct_path}). Using 'time_ref_img_file'.",
                    UserWarning
                )
            time_ref_img_file_path = direct_path
        elif has_file:
            time_ref_img_file_path = direct_path
        else:
            time_ref_img_file_path = generated_path

        print("Time reference image file path: ", time_ref_img_file_path)

        if self['DEFAULT']['time_ref_img_time'] == 'None':
            time = input('Please give the time shown on the clock in the time reference image in hh:mm:ss: ')
            self['DEFAULT']['time_ref_img_time'] = str(time)
        time = self['DEFAULT']['time_ref_img_time']

        tag = 'DateTimeOriginal'
        img_time = get_exif_datetime(time_ref_img_file_path, tag)
        date = img_time.strftime('%Y:%m:%d')
        self['DEFAULT']['date'] = date
        real_time = _get_datetime_from_str(date, time)
        time_diff = img_time - real_time
        # Keeping the sub-second part of the image time preserves the resolution of every image time
        # that is later measured against this offset.
        self['DEFAULT']['exif_time_infront_real_time'] = str(time_diff.total_seconds())

    def in_img_name_string(self) -> None:
        """
        Prompts the user for the image naming convention and updates the configuration.
        """
        self['DEFAULT']['img_name_string'] = input(
            'Please give the name structure of the images in the form img{}.extension where '
            '{} denotes the increasing ID of the image files. Use a format spec to pad the ID '
            'with zeros, so img{:04d}.extension matches img0001.extension: ')

    def in_num_img_overflow(self) -> None:
        """
        Prompts the user for the maximal image file ID and updates the configuration.
        """
        self['DEFAULT']['num_img_overflow'] = input(
            'Please give the maximal number an image file can have (typically 9999): ')

    def in_first_img_analysis_id(self) -> None:
        """
        Prompts the user for the ID of the first image for analysis and updates the configuration.
        """
        ...
        self['analyse_photo']['first_img_analysis_id'] = input('Please give the ID of the first image file to be analysed: ')

    def in_last_img_analysis_id(self) -> None:
        """
        Prompts the user for the ID of the last image for analysis and updates the configuration.
        """
        self['analyse_photo']['last_img_analysis_id'] = input('Please give the ID of the last image file to be analysed: ')

    def in_led_array_edge_indices(self) -> None:
        """
        Prompt the user to input the labels of the topmost and bottommost LED of each array.

        Note:
            The edges of the LED arrays are required. Labels for each array are separated by whitespace.
        """
        print('The edges of the LED arrays are needed. Please enter the labels of the top most and bottom most LED of '
              'each array. Separate the two labels with a whitespace.')
        labels = str()
        for i in range(int(self['analyse_positions']['num_arrays'])):
            led_array = input(str(i) + '. array: ')
            labels += '\t    ' + led_array + '\n'
        self['analyse_positions']['led_array_edge_indices'] = '\n' + labels

    def in_led_array_edge_coordinates(self) -> None:
        """
        Prompt the user to input the physical coordinates of the topmost and bottommost LED of each array.

        Note:
            The coordinates should correspond to the order of the led_array edge indices.
            Coordinates are given in form X Y Z X Y Z and are separated by whitespace.
        :raises ValueError: If any of the inputs are not formatted correctly.
        """
        print('Please enter the coordinates of the top most and bottom most LED of each array corresponding to the '
              'order of the led array edge indices. Separate the two coordinates with a whitespace.')
        coordinates = str()
        for i in range(int(self['analyse_positions']['num_arrays'])):
            led_array = input(str(i) + '. array: ')
            coordinates += '\t    ' + led_array + '\n'
        self['analyse_positions']['led_array_edge_coordinates'] = '\n' + coordinates

    # get the start time from the first experiment image
    def get_start_time(self) -> None:
        """
        Retrieve and set the start time from the first experiment image.

        Extracts the EXIF DateTimeOriginal from the image and then computes the start time.
        Updates the 'DEFAULT' key with the 'start_time' computed.

        """
        time_img = get_exif_datetime(os.path.join(self['DEFAULT']['img_directory'],
                                                  self['DEFAULT']['img_name_string'].format(
                                                      int(self['DEFAULT']['first_img_experiment_id']))),
                                     'DateTimeOriginal')
        start_time = time_img - timedelta(seconds=self['DEFAULT'].getfloat('exif_time_infront_real_time'))
        time_format = '%H:%M:%S' if start_time.microsecond == 0 else '%H:%M:%S.%f'
        self['DEFAULT']['start_time'] = start_time.strftime(time_format)


def _get_datetime_from_str(date: str, time: str) -> datetime:
    """
    Convert a date and time string into a datetime object.

    The function can handle two date formats:
    1. '%Y:%m:%d' - standard format with colons in the date.
    2. '%d.%m.%Y' - format with periods in the date.

    The time is given as '%H:%M:%S' and may carry a fraction of a second, which the times read from the
    image metadata have whenever the camera recorded one.

    :param date: The date string.
    :type date: str
    :param time: The time string.
    :type time: str
    :return: The corresponding datetime object.
    :rtype: datetime.datetime
    :raises ValueError: If date and time are not in one of the known formats.
    """
    date_format = '%Y:%m:%d' if date.find(":") != -1 else '%d.%m.%Y'
    for time_format in ('%H:%M:%S.%f', '%H:%M:%S'):
        try:
            return datetime.strptime(date + ' ' + time, date_format + ' ' + time_format)
        except ValueError:
            continue
    raise ValueError(f"time data '{date} {time}' does not match the format '{date_format} %H:%M:%S'")


if __name__ == '__main__':
    ConfigData()
