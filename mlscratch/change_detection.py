"""Change detection with CUSUM: add up small surprises, and notice early that something changed.

A machine fills bottles. Some day it starts to put in a little too much. The simple alarm rings
when a single bottle is more than 3 spreads off. But if the machine is off by only one spread,
such a bottle is rare, and about 44 bottles go by before the alarm.

Each of these bottles is only slightly strange. What is strange is that so many are on the same
side. So keep a running sum (Page, 1954):

    surprise = (value - mean) / spread
    up       = max(0, up + surprise - slack)

and ring when up is above a limit. As long as all is well, surprises cancel, and slack pulls
the sum back to 0. After a change, every value adds a bit, and the sum climbs. A second sum
watches for values that are too low. Now the alarm comes after about 10 bottles.

slack is half the change that you want to find, in spreads: 0.5 is best for a change of 1.
limit is a trade. A high one rings late, and a low one rings when nothing is wrong. With slack
0.5 and limit 5 there is a false alarm about every 465 values, if they follow a bell curve and
do not depend on each other.

The sum also says when it began: the change most likely came just after the sum was last 0.

For large sudden jumps the simple alarm is just as good. And mean and spread must come from a
time when all was well. If they are a bit wrong, CUSUM adds up that mistake too.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Alarm:
    at: int  # the value at which the alarm rings
    since: int  # the first value after the change, as a guess
    direction: int  # 1 for too high, -1 for too low


class CUSUM:
    """Give it values one at a time with update, or a whole list with first_alarm."""

    def __init__(self, mean, spread, slack=0.5, limit=5.0):
        if spread <= 0 or limit <= 0 or slack < 0:
            raise ValueError("spread and limit must be above 0, and slack not below 0")
        self.mean, self.spread, self.slack, self.limit = float(mean), float(spread), slack, limit
        self.reset()

    def reset(self):
        """Start again, for example after the machine was repaired."""
        self.up = self.down = 0.0
        self.seen = 0
        self._up_since = self._down_since = 0
        return self

    def update(self, value):
        """Take one value. Returns an Alarm if a sum is now above the limit, and None if not."""
        surprise = (float(value) - self.mean) / self.spread
        self.up = max(0.0, self.up + surprise - self.slack)
        self.down = max(0.0, self.down - surprise - self.slack)
        now = self.seen
        self.seen += 1
        if self.up == 0:
            self._up_since = self.seen
        if self.down == 0:
            self._down_since = self.seen
        if self.up > self.limit:
            return Alarm(now, self._up_since, 1)
        if self.down > self.limit:
            return Alarm(now, self._down_since, -1)
        return None

    def first_alarm(self, values):
        """Start again and go through the values. Returns the first Alarm, or None."""
        self.reset()
        for value in np.asarray(values, dtype=float):
            alarm = self.update(value)
            if alarm:
                return alarm
        return None
