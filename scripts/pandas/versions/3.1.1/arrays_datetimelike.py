"""Learn the pandas datetime, timedelta, and period scalars in Y minutes.

Module: pandas 3.1.1
Part:   pandas arrays, scalars, and data types (datetimes, timedeltas, periods)

Timestamp is one point in time, Timedelta is a duration, and Period is a
span of time such as a month. Arrays of these values use DatetimeArray,
TimedeltaArray, and PeriodArray, with the dtypes datetime64,
DatetimeTZDtype, timedelta64, and PeriodDtype.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import datetime

import pandas as pd

####################################################
## 1. Timestamp: make one
####################################################

# Timestamp parses a string, a datetime, or parts. tz sets a timezone.
# The unit is the smallest unit that the input needs ("s" to "ns").
stamp = pd.Timestamp("2024-03-10 14:05:30.123456789")
stamp, stamp.unit  # => (Timestamp('2024-03-10 14:05:30.123456789'), 'ns')
pd.Timestamp(year=2024, month=3, day=10, hour=8, tz="Europe/Paris")  # =>
# Timestamp('2024-03-10 08:00:00+0100', tz='Europe/Paris')

# Numbers with unit give a time since 1970-01-01. The result unit is
# microseconds in pandas 3.1, not the input unit.
pd.Timestamp(1_700_000_000, unit="s")  # => Timestamp('2023-11-14 22:13:20')
pd.Timestamp(1_700_000_000, unit="s").unit  # => 'us'

# Class methods make a Timestamp from other forms.
pd.Timestamp.fromisoformat("2024-03-10T08:00:00")  # => Timestamp('2024-03-10 08:00:00')
pd.Timestamp.fromisocalendar(2024, 10, 7)  # => Timestamp('2024-03-10 00:00:00')
pd.Timestamp.fromordinal(738955)  # => Timestamp('2024-03-10 00:00:00')
pd.Timestamp.fromtimestamp(0, tz="UTC")  # =>
# Timestamp('1970-01-01 00:00:00+0000', tz='UTC')
pd.Timestamp.combine(datetime.date(2024, 3, 10), datetime.time(9, 30))  # =>
# Timestamp('2024-03-10 09:30:00')

# now() and today() give the current time. They change on each run.
isinstance(pd.Timestamp.now(tz="UTC"), pd.Timestamp)  # => True
pd.Timestamp.today() > stamp  # => True

# utcnow() and utcfromtimestamp() are deprecated. They warn. Use
# Timestamp.now("UTC") and Timestamp.fromtimestamp(ts, "UTC").
pd.Timestamp.utcfromtimestamp(0)  # => Timestamp('1970-01-01 00:00:00+0000', tz='UTC')
pd.Timestamp.utcnow() > stamp.tz_localize("UTC")  # => True

# strptime() is not implemented. Use pd.to_datetime(text, format=...).
# pd.Timestamp.strptime("2024", "%Y")  # Raises NotImplementedError

# min and max are the limits of the nanosecond unit. NaT is "not a time".
pd.Timestamp.min  # => Timestamp('1677-09-21 00:12:43.145224193')
pd.Timestamp.max  # => Timestamp('2262-04-11 23:47:16.854775807')
pd.NaT, pd.isna(pd.NaT)  # => (NaT, True)

####################################################
## 2. Timestamp: properties
####################################################

# year, month, day, hour, minute, second, microsecond, nanosecond, quarter.
stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second  # =>
# (2024, 3, 10, 14, 5, 30)
stamp.microsecond, stamp.nanosecond, stamp.quarter  # => (123456, 789, 1)

# day_of_week (Monday=0), day_of_year, days_in_month, week (weekofyear).
stamp.day_of_week, stamp.day_of_year, stamp.days_in_month  # => (6, 70, 31)
stamp.week, stamp.weekofyear  # => (10, 10)

# dayofweek, dayofyear, and daysinmonth are deprecated in 3.1. They warn.
stamp.dayofweek, stamp.dayofyear, stamp.daysinmonth  # => (6, 70, 31)

# The is_* properties test the position in the month, quarter, and year.
stamp.is_month_start, stamp.is_month_end, stamp.is_leap_year  # => (False, False, True)
stamp.is_quarter_start, stamp.is_quarter_end  # => (False, False)
stamp.is_year_start, stamp.is_year_end  # => (False, False)

# value is the number of units since 1970. asm8 is a numpy.datetime64.
# resolution is the smallest step. fold handles repeated DST times.
stamp.value, stamp.asm8  # =>
# (1710079530123456789, np.datetime64('2024-03-10T14:05:30.123456789'))
stamp.resolution, stamp.fold  # => (Timedelta('0 days 00:00:00.000000001'), 0)

# tz and tzinfo give the timezone.
paris = pd.Timestamp("2024-07-01 12:00", tz="Europe/Paris")
paris.tz, paris.tzinfo  # =>
# (zoneinfo.ZoneInfo(key='Europe/Paris'), zoneinfo.ZoneInfo(key='Europe/Paris'))

####################################################
## 3. Timestamp: methods
####################################################

# tz_localize() sets a timezone. tz_convert() and astimezone() convert it.
stamp.tz_localize("UTC").tz_convert("Asia/Tokyo")  # =>
# Timestamp('2024-03-10 23:05:30.123456789+0900', tz='Asia/Tokyo')
(
    paris.astimezone("UTC")  # type: ignore[arg-type]
)  # => Timestamp('2024-07-01 10:00:00+0000', tz='UTC')

# utcoffset(), dst(), and tzname() describe the timezone at this time.
paris.utcoffset(), paris.dst(), paris.tzname()  # =>
# (datetime.timedelta(seconds=7200), datetime.timedelta(seconds=3600), 'CEST')

# round(), floor(), and ceil() round to a frequency or a Timedelta.
stamp.round("h"), stamp.floor("D"), stamp.ceil(pd.Timedelta(minutes=15))  # =>
# (Timestamp('2024-03-10 14:00:00'), Timestamp('2024-03-10 00:00:00'),
# Timestamp('2024-03-10 14:15:00'))

# normalize() sets the time to midnight. replace() changes some parts.
stamp.normalize(), stamp.replace(year=2000, nanosecond=0)  # =>
# (Timestamp('2024-03-10 00:00:00'), Timestamp('2000-03-10 14:05:30.123456'))

# as_unit() changes the resolution.
stamp.as_unit("s")  # => Timestamp('2024-03-10 14:05:30')

# day_name() and month_name() give names. locale selects the language.
stamp.day_name(), stamp.month_name()  # => ('Sunday', 'March')

# isoformat(), strftime(), and ctime() give text. f-strings work too.
stamp.isoformat(timespec="seconds"), stamp.strftime("%d %b %Y"), stamp.ctime()  # =>
# ('2024-03-10T14:05:30', '10 Mar 2024', 'Sun Mar 10 14:05:30 2024')
f"{stamp:%Y-%m-%d}"  # => '2024-03-10'

# weekday() (Monday=0), isoweekday() (Monday=1), and isocalendar().
stamp.weekday(), stamp.isoweekday(), stamp.isocalendar()  # =>
# (6, 7, datetime.IsoCalendarDate(year=2024, week=10, weekday=7))

# date(), time(), and timetz() give the datetime parts.
stamp.date(), stamp.time(), paris.timetz()  # =>
# (datetime.date(2024, 3, 10), datetime.time(14, 5, 30, 123456), datetime.time(12, 0,
# tzinfo=zoneinfo.ZoneInfo(key='Europe/Paris')))

# timestamp() gives POSIX seconds. toordinal() gives the day number.
# to_julian_date() gives the Julian date.
stamp.timestamp(), stamp.toordinal(), round(stamp.to_julian_date(), 3)  # =>
# (1710079530.123457, 738955, np.float64(2460380.087))

# timetuple() and utctimetuple() give time.struct_time objects.
stamp.timetuple().tm_yday, paris.utctimetuple().tm_hour  # => (70, 10)

# to_pydatetime() gives a datetime.datetime (it drops the nanoseconds and warns).
# to_datetime64() and to_numpy() give a numpy.datetime64.
stamp.floor("us").to_pydatetime()  # =>
# datetime.datetime(2024, 3, 10, 14, 5, 30, 123456)
stamp.to_datetime64(), stamp.to_numpy()  # =>
# (np.datetime64('2024-03-10T14:05:30.123456789'),
# np.datetime64('2024-03-10T14:05:30.123456789'))

# to_period() gives the Period that contains the Timestamp.
stamp.to_period("Q")  # => Period('2024Q1', 'Q-DEC')

####################################################
## 4. Datetime arrays and dtypes
####################################################

# A datetime column has the dtype datetime64[unit]. With a timezone, the
# dtype is DatetimeTZDtype. The array is a DatetimeArray.
naive = pd.array(pd.to_datetime(["2024-01-01", None]))  # type: ignore[arg-type]
naive  # => <DatetimeArray>
#           ['2024-01-01 00:00:00', 'NaT']
#           Length: 2, dtype: datetime64[us]
aware = pd.array(pd.date_range("2024-01-01", periods=2, tz="UTC"))
aware.dtype, isinstance(aware, pd.arrays.DatetimeArray)  # =>
# (datetime64[us, UTC], True)
pd.DatetimeTZDtype(unit="ns", tz="Asia/Tokyo")  # => datetime64[ns, Asia/Tokyo]

####################################################
## 5. Timedelta
####################################################

# Timedelta parses a string, a number with unit, or keyword parts.
duration = pd.Timedelta("1 days 2 hours 3.5 seconds")
duration  # => Timedelta('1 days 02:00:03.500000')
pd.Timedelta(90, unit="min"), pd.Timedelta(days=2, hours=3)  # =>
# (Timedelta('0 days 01:30:00'), Timedelta('2 days 03:00:00'))

# days, seconds, microseconds, and nanoseconds give the parts. components
# gives all the parts. total_seconds() gives the full duration.
duration.days, duration.seconds, duration.microseconds, duration.nanoseconds  # =>
# (1, 7203, 500000, 0)
duration.components  # =>
# Components(days=1, hours=2, minutes=0, seconds=3, milliseconds=500, microseconds=0,
# nanoseconds=0)
duration.total_seconds()  # => 93603.5

# total_seconds() counts the nanoseconds too. Changed in 3.1.
pd.Timedelta(nanoseconds=999).total_seconds()  # => 9.99e-07

# unit, value, asm8, resolution_string, and view() describe the storage.
duration.unit, duration.value, duration.asm8  # =>
# ('us', 93603500000000, np.timedelta64(93603500000,'us'))
duration.resolution_string, duration.view("int64")  # => ('ms', np.int64(93603500000))

# min, max, and resolution are class limits.
pd.Timedelta.min  # => Timedelta('-106752 days +00:12:43.145224193')
pd.Timedelta.max  # => Timedelta('106751 days 23:47:16.854775807')
pd.Timedelta.resolution  # => Timedelta('0 days 00:00:00.000000001')

# round(), floor(), and ceil() round to a frequency. as_unit() changes the unit.
duration.round("h")  # => Timedelta('1 days 02:00:00')
duration.floor("D")  # => Timedelta('1 days 00:00:00')
duration.ceil("min")  # => Timedelta('1 days 02:01:00')
duration.as_unit("s")  # => Timedelta('1 days 02:00:03')

# isoformat() gives ISO 8601 text. to_pytimedelta() gives a
# datetime.timedelta. to_timedelta64() and to_numpy() give numpy.timedelta64.
duration.isoformat()  # => 'P1DT2H0M3.5S'
duration.to_pytimedelta(), duration.to_timedelta64(), duration.to_numpy()  # =>
# (datetime.timedelta(days=1, seconds=7203, microseconds=500000),
# np.timedelta64(93603500000,'us'), np.timedelta64(93603500000,'us'))

# Arithmetic between Timestamp and Timedelta values works as expected.
stamp.floor("D") + duration  # => Timestamp('2024-03-11 02:00:03.500000')
pd.Timestamp("2024-03-11") - pd.Timestamp("2024-03-01")  # =>
# Timedelta('10 days 00:00:00')

# A timedelta column has the dtype timedelta64[unit]. The array is a
# TimedeltaArray.
pd.array(pd.to_timedelta(["1h", "2h"]))  # => <TimedeltaArray>
#                                             ['0 days 01:00:00', '0 days 02:00:00']
#                                             Length: 2, dtype: timedelta64[us]

####################################################
## 6. Period
####################################################

# Period is a span of time with a frequency, for example one month.
month = pd.Period("2024-03", freq="M")
month, month.freq, month.freqstr  # => (Period('2024-03', 'M'), <MonthEnd>, 'M')

# start_time and end_time give the bounds. ordinal is the number of
# periods since 1970.
month.start_time, month.end_time, month.ordinal  # =>
# (Timestamp('2024-03-01 00:00:00'), Timestamp('2024-03-31 23:59:59.999999'), 650)

# The parts work as for Timestamp. qyear is the fiscal year of a quarter.
month.year, month.quarter, month.month, month.day, month.qyear  # =>
# (2024, 1, 3, 31, 2024)
month.hour, month.minute, month.second  # => (0, 0, 0)
month.day_of_week, month.day_of_year, month.days_in_month, month.is_leap_year  # =>
# (6, 91, 31, True)
month.week, month.weekofyear  # => (13, 13)

# dayofweek, weekday, dayofyear, and daysinmonth are deprecated in 3.1.
month.dayofweek, month.weekday, month.dayofyear, month.daysinmonth  # => (6, 6, 91, 31)

# asfreq() changes the frequency. how="start" or "end" selects the side.
month.asfreq("D", how="start"), month.asfreq("D", how="end")  # =>
# (Period('2024-03-01', 'D'), Period('2024-03-31', 'D'))

# to_timestamp() gives a Timestamp. strftime() formats the period. %N gives
# nanoseconds; %n is deprecated in 3.1.
month.to_timestamp(), month.strftime("%b %Y")  # =>
# (Timestamp('2024-03-01 00:00:00'), 'Mar 2024')

# now() gives the current period. It changes on each run.
isinstance(pd.Period.now("D"), pd.Period)  # => True

# Arithmetic adds whole periods.
month + 2, pd.Period("2024-06", "M") - month  # =>
# (Period('2024-05', 'M'), <3 * MonthEnds>)

# A period column has PeriodDtype. The array is a PeriodArray.
periods = pd.array(pd.period_range("2024-01", periods=2, freq="M"))
periods  # => <PeriodArray>
#             ['2024-01', '2024-02']
#             Length: 2, dtype: period[M]
pd.PeriodDtype("Q-DEC")  # => period[Q-DEC]

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/arrays.html
# - User guide (time series): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html
# - User guide (time deltas): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timedeltas.html
