"""Learn the pandas Series.dt accessor in Y minutes.

Module: pandas 3.1.1
Part:   Series.dt (datetimelike properties)

Series.dt gives the parts and the methods of datetime, timedelta, and
period values in a Series. Use it to get the year or the hour, round
times, convert timezones, and format dates as text.

Install:
    pip install pandas==3.1.1
"""

import pandas as pd

times = pd.Series(
    pd.to_datetime(["2024-02-28 09:30:15.250", "2024-12-31 23:59:59.000"]),
)

####################################################
## 1. Datetime properties
####################################################

# year, quarter, month, day, hour, minute, second, microsecond, and
# nanosecond give the parts of each value.
times.dt.year.tolist(), times.dt.quarter.tolist(), times.dt.month.tolist()  # =>
# ([2024, 2024], [1, 4], [2, 12])
times.dt.day.tolist(), times.dt.hour.tolist(), times.dt.minute.tolist()  # =>
# ([28, 31], [9, 23], [30, 59])
times.dt.second.tolist(), times.dt.microsecond.tolist()  # => ([15, 59], [250000, 0])
times.dt.nanosecond.tolist()  # => [0, 0]

# date gives datetime.date objects. time and timetz give datetime.time objects.
times.dt.date.tolist()  # => [datetime.date(2024, 2, 28), datetime.date(2024, 12, 31)]
times.dt.time[0], times.dt.timetz[0]  # =>
# (datetime.time(9, 30, 15, 250000), datetime.time(9, 30, 15, 250000))

# day_of_week (Monday=0), day_of_year, and days_in_month.
times.dt.day_of_week.tolist(), times.dt.day_of_year.tolist()  # => ([2, 1], [59, 366])
times.dt.days_in_month.tolist()  # => [29, 31]

# dayofweek, weekday, dayofyear, and daysinmonth are deprecated in 3.1.
# They warn. Use day_of_week, day_of_year, and days_in_month.
times.dt.dayofweek.tolist(), times.dt.weekday.tolist()  # => ([2, 1], [2, 1])
times.dt.dayofyear.tolist(), times.dt.daysinmonth.tolist()  # => ([59, 366], [29, 31])

# The is_* properties test the position in the month, quarter, and year.
times.dt.is_month_start.tolist(), times.dt.is_month_end.tolist()  # =>
# ([False, False], [False, True])
times.dt.is_quarter_start.tolist(), times.dt.is_quarter_end.tolist()  # =>
# ([False, False], [False, True])
times.dt.is_year_start.tolist(), times.dt.is_year_end.tolist()  # =>
# ([False, False], [False, True])
times.dt.is_leap_year.tolist()  # => [True, True]

# tz is the timezone. freq is the frequency, if the values have one.
# unit is the resolution ("s", "ms", "us", or "ns").
times.dt.tz, times.dt.freq, times.dt.unit  # => (None, None, 'us')

####################################################
## 2. Datetime methods
####################################################

# isocalendar() gives the ISO year, week, and day as a DataFrame.
print(times.dt.isocalendar())
# prints:
#    year  week  day
# 0  2024     9    3
# 1  2025     1    2

# to_period() converts to periods. to_pydatetime() gives Python datetimes.
times.dt.to_period("M").tolist()  # => [Period('2024-02', 'M'), Period('2024-12', 'M')]
times.dt.to_pydatetime()[0]  # => datetime.datetime(2024, 2, 28, 9, 30, 15, 250000)

# tz_localize() sets a timezone. tz_convert() converts to another timezone.
utc = times.dt.tz_localize("UTC")
utc.dt.tz_convert("America/New_York").tolist()[0]  # =>
# Timestamp('2024-02-28 04:30:15.250000-0500', tz='America/New_York')

# tz_localize(None) removes the timezone and keeps the local time.
utc.dt.tz_localize(None).dt.tz  # => None

# normalize() sets the time to midnight.
times.dt.normalize().tolist()  # =>
# [Timestamp('2024-02-28 00:00:00'), Timestamp('2024-12-31 00:00:00')]

# strftime() formats the values as text. %N gives the nanoseconds with 9
# digits. New in 3.1.
times.dt.strftime("%Y-%m-%d %H:%M").tolist()  # =>
# ['2024-02-28 09:30', '2024-12-31 23:59']
times.dt.strftime("%S.%N").tolist()  # => ['15.250000000', '59.000000000']

# round(), floor(), and ceil() round to a frequency.
times.dt.round("h").tolist()  # =>
# [Timestamp('2024-02-28 10:00:00'), Timestamp('2025-01-01 00:00:00')]
times.dt.floor("D").tolist()  # =>
# [Timestamp('2024-02-28 00:00:00'), Timestamp('2024-12-31 00:00:00')]
times.dt.ceil("15min").tolist()  # =>
# [Timestamp('2024-02-28 09:45:00'), Timestamp('2025-01-01 00:00:00')]

# month_name() and day_name() give names. locale selects the language.
times.dt.month_name().tolist(), times.dt.day_name().tolist()  # =>
# (['February', 'December'], ['Wednesday', 'Tuesday'])

# as_unit() changes the resolution.
times.dt.as_unit("s").dtype  # => dtype('<M8[s]')

####################################################
## 3. Period properties
####################################################

periods = pd.Series(pd.period_range("2024-01", periods=2, freq="Q-MAR"))

# qyear is the fiscal year of a quarterly period. start_time and end_time
# give the first and the last moment of each period.
periods.tolist()  # => [Period('2024Q4', 'Q-MAR'), Period('2025Q1', 'Q-MAR')]
periods.dt.qyear.tolist()  # => [2024, 2025]
periods.dt.start_time.tolist()  # =>
# [Timestamp('2024-01-01 00:00:00'), Timestamp('2024-04-01 00:00:00')]
periods.dt.end_time[0]  # => Timestamp('2024-03-31 23:59:59.999999')

####################################################
## 4. Timedelta properties and methods
####################################################

durations = pd.Series(pd.to_timedelta(["1 days 02:03:04.000005", "90s"]))

# days, seconds, microseconds, and nanoseconds give the parts. seconds is
# less than one day.
durations.dt.days.tolist(), durations.dt.seconds.tolist()  # => ([1, 0], [7384, 90])
durations.dt.microseconds.tolist(), durations.dt.nanoseconds.tolist()  # =>
# ([5, 0], [0, 0])

# components gives all the parts as a DataFrame.
print(durations.dt.components)
# prints:
#    days  hours  minutes  seconds  milliseconds  microseconds  nanoseconds
# 0     1      2        3        4             0             5            0
# 1     0      0        1       30             0             0            0

# total_seconds() gives the full duration in seconds.
durations.dt.total_seconds().tolist()  # => [93784.000005, 90.0]

# to_pytimedelta() gives datetime.timedelta objects in a NumPy array. It
# warns, because a future version returns a Series. as_unit() changes the
# resolution. unit is the resolution.
durations.dt.to_pytimedelta()[1]  # => datetime.timedelta(seconds=90)
durations.dt.as_unit("s").dt.unit  # => 's'

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html#datetimelike-properties
# - User guide (time series): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html
# - User guide (time deltas): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timedeltas.html
