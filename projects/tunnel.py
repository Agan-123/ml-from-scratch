"""Lost in a tunnel: where is the car, if there are no readings for a while?

A made-up car drives at about 20 m/s, and its speed changes a little every second. Once per
second it reads its position, typically 5 m off. In a tunnel there are no readings at all.
Where is the car in there? Five ways to guess:

    stay at the last reading      as if the car had stopped
    speed of the last second      go on at the speed between the last two readings
    speed of the last 10 seconds  the same, from two readings that are 10 seconds apart
    Kalman filter                 go on from its belief about place and speed
    Kalman, looking back later    the same model, asked again when the car is out

What came out:

- The speed decides everything. Two readings one second apart give a poor one, because the
  errors of both go into it: after 30 seconds that guess is 217 m off. Readings 10 seconds
  apart bring this down to 39 m, and the Kalman filter to 35 m.
- So the simple rule comes close to the filter here. But the filter also says how unsure it
  is, and that is right: its 95 % ranges hold the car in 95 % to 97 % of the cases. And
  nobody had to find out that 10 seconds is a good choice.
- Looking back is much better. When the car is out again, the readings from behind the tunnel
  fix the other end. In a tunnel of 60 seconds it is 3 m off at the end, where the filter was
  93 m off, and 13 m halfway, where the filter was 36 m off.
- The ranges are only as good as the rules. If there is a traffic jam in the tunnel and every
  car brakes hard, the filter is 278 m off at the end, and its 95 % range holds the car
  for only 7.6 % of the seconds inside. It cannot know. A model that is sure of itself is not always right.

Run from the main folder: python -m projects.tunnel
"""

import numpy as np

from mlscratch.kalman import constant_speed

DRIVES = 300
BEFORE, AFTER = 60, 20  # seconds with readings on both sides of the tunnel
PUSH, SEE_NOISE = 0.3, 5.0  # spread of the speed changes (m/s in a second) and of the readings (m)


def make_drives(tunnel, jam, seed=0):
    """The true places of all drives, a row for each, and the readings with a gap."""
    rng = np.random.default_rng(seed)
    steps = BEFORE + tunnel + AFTER
    pushes = rng.normal(0, PUSH, (DRIVES, steps))
    if jam:
        # In the first 5 seconds of the tunnel every car brakes by 10 m/s.
        pushes[:, BEFORE : BEFORE + 5] -= 2
    speed = 20 + np.cumsum(pushes, axis=1)
    place = np.cumsum(speed - pushes / 2, axis=1)
    readings = place + rng.normal(0, SEE_NOISE, place.shape)
    readings[:, BEFORE : BEFORE + tunnel] = np.nan
    return place, readings


def go_on(readings, tunnel, seconds):
    """Go on from the last reading, at the mean speed of the last few seconds."""
    last = readings[BEFORE - 1]
    speed = (last - readings[BEFORE - 1 - seconds]) / seconds
    return last + speed * np.arange(1, tunnel + 1)


def one_table(tunnel, jam=False):
    places, all_readings = make_drives(tunnel, jam)
    inside = slice(BEFORE, BEFORE + tunnel)
    model = constant_speed(PUSH, SEE_NOISE)
    errors, held = {}, {}
    for place, readings in zip(places, all_readings):
        guesses = {
            "stay at the last reading": np.full(tunnel, readings[BEFORE - 1]),
            "speed of the last second": go_on(readings, tunnel, 1),
            "speed of the last 10 seconds": go_on(readings, tunnel, 10),
        }
        for name, (means, covs) in {"Kalman filter": model.filter(readings),
                                    "Kalman, looking back later": model.smooth(readings)}.items():
            guesses[name] = means[inside, 0]
            spread = np.sqrt(covs[inside, 0, 0])
            held.setdefault(name, []).append(np.abs(means[inside, 0] - place[inside]) < 1.96 * spread)
        for name, guess in guesses.items():
            errors.setdefault(name, []).append(guess - place[inside])
    print(f"\nTunnel of {tunnel} seconds" + (", with a traffic jam inside" if jam else ""))
    print(f"  {'':30}{'error halfway':>14}{'error at the end':>18}{'95 % range holds':>18}")
    for name, rows in errors.items():
        size = np.sqrt(np.mean(np.square(rows), axis=0))
        share = f"{np.mean(held[name]):18.1%}" if name in held else ""
        print(f"  {name:30}{size[tunnel // 2 - 1]:12.0f} m{size[-1]:16.0f} m{share}")


def main():
    print(f"{DRIVES} made-up drives at about 20 m/s, with readings that are typically {SEE_NOISE:.0f} m off")
    for tunnel in (10, 30, 60):
        one_table(tunnel)
    one_table(30, jam=True)


if __name__ == "__main__":
    main()
