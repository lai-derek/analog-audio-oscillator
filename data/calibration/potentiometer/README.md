# Potentiometer Calibration Data

Five-point resistance calibration for the `3386P-1-103T` (nominal 10 kΩ) timing potentiometer used on the breadboard oscillator.

## Measurement setup

- **Board state:** unpowered; the potentiometer was pulled off the board for each multimeter measurement.
- **Measured terminals:** between the **top** pin (power-module side, wired to +5 V) and the **middle** wiper pin (wired to node `T`, shared by the two 10 kΩ timing resistors `R1` and `R3`).
- **Unused terminal:** the bottom pin is unused.
- **Total outer-pin resistance:** `9.45 kΩ` (within the datasheet ±10% tolerance for a 10 kΩ part).
- **Direction:** resistance increases as the dial turns counterclockwise.
- **Photos:** after each reading, the potentiometer was re-inserted in the same orientation and photographed (`IMG_3784.JPG`–`IMG_3788.JPG`, 4032×3024 full resolution, published in the release dataset archive rather than committed to git).
- **Framing note:** these calibration photos are closer and taken at a steeper angle than the CNN training photos (`s01`/`s02`/`s03`).

## Data file

[`resistance.csv`](resistance.csv) lists `photo,resistance_ohm,notes` for `IMG_3784.JPG` through `IMG_3788.JPG` (1 Ω to 9450 Ω).

The [provisional angle calibration](angle-calibration.json) pairs these readings with hand-measured angles. The [tone predictor](../../../docs/tone-prediction.md) includes a 3° allowance for the difference between the manual and CNN angle conventions.
