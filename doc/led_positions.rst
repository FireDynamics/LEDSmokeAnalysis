LED Positions
=============

``-coord`` calculates the 3D coordinates of the LEDs from the measured coordinates of the two edge
LEDs of every LED array, ``led_array_edge_coordinates`` in ``config.ini``. They have to be measured
at the centres of the LEDs named in ``led_array_edge_indices``. These are not the ends of the strip
if LEDs are hidden or were not found there.

By default, the LEDs in between are placed at equal spacings. Neither the perspective nor the distortion of the
lens affects their positions, but the strip has to be straight and its LEDs have to have the same
distance from each other. Split a bent strip into straight LED arrays.

LEDs that are missing between the edge LEDs, because they are dead, were not found or are ignored,
are counted by the gaps they leave in the image, and every gap is printed. A warning names the
distances between LEDs in the image that

- deviate by more than 0.3 from a whole number of spacings, for example because of a reflection that
  was taken for an LED, or
- are longer than 10 spacings, as the number of missing LEDs is uncertain in a long gap.

A wrong number shifts the LEDs of the array, so check the LEDs named in a warning in
``plots/led_search_areas.plot_reordered.pdf``.

Legacy placement
----------------

LEDSA up to 0.13.0 interpolated the pixel positions of the LEDs between those of the edge LEDs. This
takes neither the perspective nor the distortion of the lens into account. In the simulated geometry
of the demo, it places the LEDs of the diagonal strips up to 10 cm off. The method is kept to
reproduce earlier results:

.. code-block:: ini

   [analyse_positions]
   led_placement = pixel_interpolation

The default is ``led_placement = equal_spacing``. Comments have to be on a line of their own. The
legacy placement follows the LEDs in the image, so it also places LEDs with different distances from
each other, but only roughly. It does not count the LEDs, so missing LEDs are neither printed nor
warned about, unless ``led_pitch`` is given to check the edge coordinates.

A ``config.ini`` of an earlier version does not name the placement. ``-coord`` then uses equal
spacings, says so and adds ``led_placement = equal_spacing`` to the file. Coordinates calculated
before stay as they are until ``-coord`` is run again.

Checking the edge coordinates
-----------------------------

``-coord`` prints the LED spacing that results from the edge coordinates of every array. Arrays of
the same type of strip should have the same one. If the distance between adjacent LEDs is known, it
can be given in metres, here for 60 LEDs per metre:

.. code-block:: ini

   [analyse_positions]
   led_pitch = 0.016667

``-coord`` then warns about every array whose edge coordinates are more than 2 cm closer together or
farther apart than its spacings are long. This also finds LEDs that are missing at the ends of the
strip, which leave no gap in the image. The LEDs are still placed by the edge coordinates, because
it is not known which of them is wrong.

Reference
---------

.. autofunction:: ledsa.ledpositions.coordinates.calculate_coordinates
