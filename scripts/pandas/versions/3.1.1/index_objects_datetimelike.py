"""Learn the pandas DatetimeIndex, TimedeltaIndex, and PeriodIndex in Y minutes.

Module: pandas 3.1.1
Part:   Index objects (DatetimeIndex, TimedeltaIndex, PeriodIndex)

DatetimeIndex, TimedeltaIndex, and PeriodIndex hold time labels. They give
the parts of the times, select times of day, round, convert timezones, and
change the frequency. Use them as the index of time series data.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd

####################################################
## 1. DatetimeIndex: make one and read the parts
####################################################

# pd.DatetimeIndex() parses labels. freq sets or checks the frequency.
stamps = pd.DatetimeIndex(["2024-02-28 09:30", "2024-02-29 13:45", "2024-03-01 18:00"])
stamps  # => DatetimeIndex(['2024-02-28 09:30:00', '2024-02-29 13:45:00',
#                           '2024-03-01 18:00:00'],
#                          dtype='datetime64[us]', freq=None)

# year, month, day, hour, minute, second, microsecond, nanosecond, quarter.
stamps.year.tolist(), stamps.month.tolist(), stamps.day.tolist()  # =>
# ([2024, 2024, 2024], [2, 2, 3], [28, 29, 1])
stamps.hour.tolist(), stamps.minute.tolist(), stamps.second.tolist()  # =>
# ([9, 13, 18], [30, 45, 0], [0, 0, 0])
stamps.microsecond.tolist(), stamps.nanosecond.tolist(), stamps.quarter.tolist()  # =>
# ([0, 0, 0], [0, 0, 0], [1, 1, 1])

# date, time, and timetz give arrays of Python objects.
stamps.date[0], stamps.time[0], stamps.timetz[0]  # =>
# (datetime.date(2024, 2, 28), datetime.time(9, 30), datetime.time(9, 30))

# day_of_week (Monday=0) and day_of_year. dayofweek, weekday, and
# dayofyear are deprecated in 3.1. They warn.
stamps.day_of_week.tolist(), stamps.day_of_year.tolist()  # => ([2, 3, 4], [59, 60, 61])
stamps.dayofweek.tolist(), stamps.weekday.tolist(), stamps.dayofyear.tolist()  # =>
# ([2, 3, 4], [2, 3, 4], [59, 60, 61])

# The is_* properties test the position in the month, quarter, and year.
stamps.is_month_start.tolist(), stamps.is_month_end.tolist()  # =>
# ([False, False, True], [False, True, False])
stamps.is_leap_year.tolist()  # => [True, True, True]
stamps.is_quarter_start.tolist(), stamps.is_quarter_end.tolist()  # =>
# ([False, False, False], [False, False, False])
stamps.is_year_start.tolist(), stamps.is_year_end.tolist()  # =>
# ([False, False, False], [False, False, False])

# tz is the timezone. unit is the resolution. asi8 gives the int64 values.
stamps.tz, stamps.unit, stamps.asi8[:1]  # => (None, 'us', array([1709112600000000]))

# freq is the set frequency. freqstr is its name. inferred_freq finds a
# frequency from the labels. It warns, because a future version returns a
# DateOffset, not a string (see infer_freq() in general_functions_conversions.py).
regular = pd.date_range("2024-01-01", periods=3, freq="D")
regular.freq, regular.freqstr, stamps.freq  # => (<Day>, 'D', None)
(
    regular.inferred_freq  # type: ignore[attr-defined]
)  # => 'D'

####################################################
## 2. DatetimeIndex: select times of day
####################################################

hours = pd.date_range("2024-01-01 06:00", periods=6, freq="3h")

# indexer_at_time() gives the positions of a time. indexer_between_time()
# gives the positions of a range of times.
hours.indexer_at_time("09:00")  # => array([1])
hours.indexer_between_time("08:00", "16:00")  # => array([1, 2, 3])

####################################################
## 3. DatetimeIndex: time operations
####################################################

# normalize() sets the times to midnight. snap() moves to the nearest
# frequency. round(), floor(), and ceil() round to a frequency.
stamps.normalize()  # => DatetimeIndex(['2024-02-28', '2024-02-29', '2024-03-01'],
#                                      dtype='datetime64[us]', freq='D')
stamps.snap("MS")  # => DatetimeIndex(['2024-03-01 09:30:00', '2024-03-01 13:45:00',
#                                      '2024-03-01 18:00:00'],
#                                     dtype='datetime64[us]', freq=None)
stamps.round("h").strftime("%H:%M").tolist()  # => ['10:00', '14:00', '18:00']
stamps.floor("D").day.tolist()  # => [28, 29, 1]
stamps.ceil("D").day.tolist()  # => [29, 1, 2]

# strftime() formats the labels. month_name() and day_name() give names.
stamps.strftime("%d/%m %H:%M")  # =>
# Index(['28/02 09:30', '29/02 13:45', '01/03 18:00'], dtype='str')
stamps.month_name().tolist(), stamps.day_name().tolist()  # =>
# (['February', 'February', 'March'], ['Wednesday', 'Thursday', 'Friday'])

# tz_localize() sets a timezone. tz_convert() converts it.
# nonexistent and ambiguous handle the DST changes.
local = stamps.tz_localize("Europe/Berlin")
local.tz_convert("UTC")  # =>
# DatetimeIndex(['2024-02-28 08:30:00+00:00', '2024-02-29 12:45:00+00:00',
#                '2024-03-01 17:00:00+00:00'],
#               dtype='datetime64[us, UTC]', freq=None)

####################################################
## 4. DatetimeIndex: conversion and statistics
####################################################

# as_unit() changes the resolution. to_period() gives a PeriodIndex.
stamps.as_unit("s").dtype  # => dtype('<M8[s]')
stamps.to_period("M")  # =>
# PeriodIndex(['2024-02', '2024-02', '2024-03'], dtype='period[M]')

# to_pydatetime() gives datetime objects. to_julian_date() gives Julian dates.
stamps.to_pydatetime()[0]  # => datetime.datetime(2024, 2, 28, 9, 30)
(
    stamps.to_julian_date().round(2).tolist()  # type: ignore[attr-defined]
)  # => [2460368.9, 2460370.07, 2460371.25]

# to_series() and to_frame() give a Series or a DataFrame of the labels.
stamps.to_series().iloc[0], stamps.to_frame(name="when").columns.tolist()  # =>
# (Timestamp('2024-02-28 09:30:00'), ['when'])

# mean() and std() give the mean time and the spread.
stamps.mean(), stamps.std()  # =>
# (Timestamp('2024-02-29 13:45:00'), Timedelta('1 days 04:15:00'))

####################################################
## 5. TimedeltaIndex
####################################################

waits = pd.TimedeltaIndex(["1 days 02:00:00", "0 days 00:30:15.5", "3h"])
waits  # => TimedeltaIndex(['1 days 02:00:00.000000', '0 days 00:30:15.500000',
#                           '0 days 03:00:00.000000'],
#                          dtype='timedelta64[us]', freq=None)

# days, seconds, microseconds, nanoseconds, and components give the parts.
waits.days.tolist(), waits.seconds.tolist()  # => ([1, 0, 0], [7200, 1815, 10800])
waits.microseconds.tolist(), waits.nanoseconds.tolist()  # =>
# ([0, 500000, 0], [0, 0, 0])
print(waits.components)
# prints:
#    days  hours  minutes  seconds  milliseconds  microseconds  nanoseconds
# 0     1      2        0        0             0             0            0
# 1     0      0       30       15           500             0            0
# 2     0      3        0        0             0             0            0

# unit is the resolution. asi8 gives the int64 values. inferred_freq finds
# a frequency. It warns, as DatetimeIndex.inferred_freq does.
waits.unit, waits.asi8  # => ('us', array([93600000000,  1815500000, 10800000000]))
(
    pd.timedelta_range("0s", periods=3, freq="h").inferred_freq  # type: ignore[attr-defined]
)  # => 'h'

# as_unit(), round(), floor(), and ceil() change the values.
waits.as_unit("s").dtype  # => dtype('<m8[s]')
waits.round("h").tolist()  # =>
# [Timedelta('1 days 02:00:00'), Timedelta('0 days 01:00:00'), Timedelta('0 days
# 03:00:00')]
waits.floor("h").tolist()  # =>
# [Timedelta('1 days 02:00:00'), Timedelta('0 days 00:00:00'), Timedelta('0 days
# 03:00:00')]
waits.ceil("D").tolist()  # =>
# [Timedelta('2 days 00:00:00'), Timedelta('1 days 00:00:00'), Timedelta('1 days
# 00:00:00')]

# to_pytimedelta(), to_series(), and to_frame() convert the labels.
waits.to_pytimedelta()[1]  # => datetime.timedelta(seconds=1815, microseconds=500000)
waits.to_series().iloc[2], waits.to_frame().shape  # =>
# (Timedelta('0 days 03:00:00'), (3, 1))

# mean() gives the mean duration.
waits.mean()  # => Timedelta('0 days 09:50:05.166666')

####################################################
## 6. PeriodIndex
####################################################

months = pd.period_range("2024-01", periods=3, freq="M")
months  # => PeriodIndex(['2024-01', '2024-02', '2024-03'], dtype='period[M]')

# The properties work as for Period: year, quarter, month, day, qyear,
# start_time, end_time, freq, freqstr, and more.
months.year.tolist(), months.quarter.tolist()  # => ([2024, 2024, 2024], [1, 1, 1])
months.month.tolist(), months.qyear.tolist()  # => ([1, 2, 3], [2024, 2024, 2024])
months.day.tolist(), months.hour.tolist()  # => ([31, 29, 31], [0, 0, 0])
months.minute.tolist(), months.second.tolist()  # => ([0, 0, 0], [0, 0, 0])
months.day_of_week.tolist(), months.day_of_year.tolist()  # => ([2, 3, 6], [31, 60, 91])
(
    months.days_in_month.tolist(),
    months.is_leap_year.tolist(),  # type: ignore[attr-defined]
)  # => ([31, 29, 31], [True, True, True])
(
    months.week.tolist(),  # type: ignore[attr-defined]
    months.weekofyear.tolist(),  # type: ignore[attr-defined]
)  # => ([5, 9, 13], [5, 9, 13])
months.start_time[0], months.end_time[0]  # =>
# (Timestamp('2024-01-01 00:00:00'), Timestamp('2024-01-31 23:59:59.999999'))
months.freq, months.freqstr  # => (<MonthEnd>, 'M')
months.asi8  # => array([648, 649, 650])

# dayofweek, weekday, dayofyear, and daysinmonth are deprecated in 3.1. They warn.
months.dayofweek.tolist(), months.weekday.tolist()  # => ([2, 3, 6], [2, 3, 6])
months.dayofyear.tolist(), months.daysinmonth.tolist()  # =>
# ([31, 60, 91], [31, 29, 31])

# asfreq() changes the frequency. to_timestamp() gives a DatetimeIndex.
# strftime() formats the periods.
months.asfreq(
    "D",
    how="end",  # type: ignore[arg-type]
)  # => PeriodIndex(['2024-01-31', '2024-02-29', '2024-03-31'], dtype='period[D]')
months.to_timestamp(how="start")  # =>
# DatetimeIndex(['2024-01-01', '2024-02-01', '2024-03-01'],
#               dtype='datetime64[us]', freq='MS')
months.strftime("%b %Y")  # => Index(['Jan 2024', 'Feb 2024', 'Mar 2024'], dtype='str')

# from_fields() makes a PeriodIndex from parts. from_ordinals() makes one
# from period numbers. Use them, not integers in PeriodIndex().
pd.PeriodIndex.from_fields(  # type: ignore[attr-defined]
    year=[2024, 2025],
    quarter=[1, 2],
    freq="Q",
)  # => PeriodIndex(['2024Q1', '2025Q2'], dtype='period[Q-DEC]')
pd.PeriodIndex.from_ordinals(  # type: ignore[attr-defined]
    [648, 649],
    freq="M",
)  # => PeriodIndex(['2024-01', '2024-02'], dtype='period[M]')

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/indexing.html#datetimeindex
# - User guide (time series): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html
