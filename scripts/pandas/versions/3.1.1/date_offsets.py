"""Learn the pandas date offsets in Y minutes.

Module: pandas 3.1.1
Part:   Date offsets (pandas.tseries.offsets and frequencies)

A date offset is a calendar step, such as one business day, one month end,
or the third Friday of a month. Add it to a Timestamp, or give it as freq to
date_range() and resample(). Frequency strings such as "ME" and "2h" are
short names for offsets.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import datetime

import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset

day = pd.Timestamp("2024-01-31 10:00")

####################################################
## 1. DateOffset and BaseOffset
####################################################

# DateOffset adds calendar parts. Plural names (months=1) add an amount.
# Singular names (month=3) replace the part.
day + pd.DateOffset(months=1), day + pd.DateOffset(month=3, day=1)  # =>
# (Timestamp('2024-02-29 10:00:00'), Timestamp('2024-03-01 10:00:00'))

# Each offset class is a BaseOffset. n is the multiple. Use isinstance(obj,
# offsets.BaseOffset); isinstance(obj, DateOffset) is deprecated for other offsets.
two_months = offsets.MonthEnd(2)
isinstance(two_months, offsets.BaseOffset), two_months.n  # => (True, 2)

# freqstr and rule_code give the names. kwds gives the parameters.
# name is deprecated in 3.1; use rule_code.
two_months.freqstr, two_months.rule_code, offsets.Week(weekday=0).kwds  # =>
# ('2ME', 'ME', {'weekday': 0})
two_months.name  # => 'ME'

# normalize=True sets the result time to midnight. copy() copies the offset.
day + offsets.MonthEnd(normalize=True), two_months.copy() == two_months  # =>
# (Timestamp('2024-02-29 00:00:00'), True)

# is_on_offset() tests if a date is on the offset. The is_*_start and
# is_*_end methods test the position in the month, quarter, and year.
(
    two_months.is_on_offset(day),
    offsets.MonthEnd().is_month_end(day),  # type: ignore[attr-defined]
)  # => (True, True)
(
    two_months.is_month_start(day),  # type: ignore[attr-defined]
    two_months.is_quarter_start(day),  # type: ignore[attr-defined]
)  # => (False, False)
(
    two_months.is_quarter_end(day)  # type: ignore[attr-defined]
)  # => False
(
    two_months.is_year_start(day),  # type: ignore[attr-defined]
    two_months.is_year_end(day),  # type: ignore[attr-defined]
)  # => (False, False)

# rollforward() and rollback() move a date to the offset only if it is not
# on the offset.
offsets.MonthBegin().rollforward(day), offsets.MonthBegin().rollback(day)  # =>
# (Timestamp('2024-02-01 10:00:00'), Timestamp('2024-01-01 10:00:00'))

####################################################
## 2. Business days and hours
####################################################

# BusinessDay (BDay) skips Saturdays and Sundays. offset adds a timedelta.
friday = pd.Timestamp("2024-02-02")
friday + offsets.BDay(1)  # => Timestamp('2024-02-05 00:00:00')
friday + offsets.BusinessDay(2, offset=datetime.timedelta(hours=1))  # =>
# Timestamp('2024-02-06 01:00:00')

# CustomBusinessDay (CDay) uses weekmask, holidays, or a calendar.
custom = offsets.CDay(weekmask="Mon Tue Wed Thu", holidays=["2024-02-05"])
friday + custom, custom.weekmask, custom.holidays  # =>
# (Timestamp('2024-02-06 00:00:00'), 'Mon Tue Wed Thu', (np.datetime64('2024-02-05'),))
(
    offsets.BDay().weekmask,  # type: ignore[attr-defined]
    offsets.BDay().holidays,  # type: ignore[attr-defined]
)  # => (None, None)
(
    offsets.BDay().calendar,  # type: ignore[attr-defined]
    offsets.BDay().offset,  # type: ignore[attr-defined]
)  # => (None, datetime.timedelta(0))

# BusinessHour counts working hours between start and end.
# CustomBusinessHour adds weekmask and holidays.
hours = offsets.BusinessHour(start="09:00", end="17:00")
(
    pd.Timestamp("2024-02-02 16:00") + hours,
    hours.start,  # type: ignore[attr-defined]
    hours.end,  # type: ignore[attr-defined]
)  # =>
# (Timestamp('2024-02-05 09:00:00'), (datetime.time(9, 0),), (datetime.time(17, 0),))
(
    hours.weekmask,  # type: ignore[attr-defined]
    hours.holidays,  # type: ignore[attr-defined]
    hours.calendar,  # type: ignore[attr-defined]
    hours.offset,  # type: ignore[attr-defined]
)  # => (None, None, None, datetime.timedelta(0))
custom_hours = offsets.CustomBusinessHour(  # type: ignore[call-arg]
    start="10:00",
    end="12:00",
    weekmask="Mon Wed",
)
pd.Timestamp("2024-02-05 11:30") + custom_hours  # => Timestamp('2024-02-07 10:30:00')
(
    custom_hours.weekmask,  # type: ignore[attr-defined]
    custom_hours.start,  # type: ignore[attr-defined]
)  # => ('Mon Wed', (datetime.time(10, 0),))
(
    custom_hours.end,  # type: ignore[attr-defined]
    custom_hours.holidays,  # type: ignore[attr-defined]
)  # => ((datetime.time(12, 0),), ())
(
    custom_hours.calendar is not None,  # type: ignore[attr-defined]
    custom_hours.offset,  # type: ignore[attr-defined]
)  # => (True, datetime.timedelta(0))

####################################################
## 3. Month offsets
####################################################

# MonthEnd ("ME") and MonthBegin ("MS") move to the month end or start.
day + offsets.MonthEnd(), day + offsets.MonthBegin()  # =>
# (Timestamp('2024-02-29 10:00:00'), Timestamp('2024-02-01 10:00:00'))

# BusinessMonthEnd (BMonthEnd, "BME") and BusinessMonthBegin (BMonthBegin,
# "BMS") use business days.
pd.Timestamp("2024-03-15") + offsets.BMonthEnd()  # => Timestamp('2024-03-29 00:00:00')
pd.Timestamp("2024-06-15") + offsets.BusinessMonthBegin()  # =>
# Timestamp('2024-07-01 00:00:00')
offsets.BusinessMonthEnd is offsets.BMonthEnd  # => True
offsets.BMonthBegin is offsets.BusinessMonthBegin  # => True

# CustomBusinessMonthEnd (CBMonthEnd) and CustomBusinessMonthBegin
# (CBMonthBegin) use weekmask and holidays. m_offset is the month offset.
month_end = offsets.CBMonthEnd(holidays=["2024-03-29"])
(
    pd.Timestamp("2024-03-01") + month_end,
    month_end.m_offset,  # type: ignore[attr-defined]
)  # => (Timestamp('2024-03-28 00:00:00'), <MonthEnd>)
(
    month_end.weekmask,  # type: ignore[attr-defined]
    month_end.holidays[:1],  # type: ignore[attr-defined]
)  # => ('Mon Tue Wed Thu Fri', (np.datetime64('2024-03-29'),))
(
    month_end.calendar is not None,  # type: ignore[attr-defined]
    month_end.offset,  # type: ignore[attr-defined]
)  # => (True, datetime.timedelta(0))
month_begin = offsets.CustomBusinessMonthBegin(weekmask="Tue Wed Thu Fri")
(
    pd.Timestamp("2024-03-15") + month_begin,
    month_begin.m_offset,  # type: ignore[attr-defined]
)  # => (Timestamp('2024-04-02 00:00:00'), <MonthBegin>)
(
    month_begin.weekmask,  # type: ignore[attr-defined]
    month_begin.holidays,  # type: ignore[attr-defined]
)  # => ('Tue Wed Thu Fri', ())
(
    month_begin.calendar is not None,  # type: ignore[attr-defined]
    month_begin.offset,  # type: ignore[attr-defined]
)  # => (True, datetime.timedelta(0))

# SemiMonthEnd ("SME") and SemiMonthBegin ("SMS") move twice a month.
# day_of_month sets the middle day.
day + offsets.SemiMonthEnd()  # => Timestamp('2024-02-15 10:00:00')
pd.Timestamp("2024-01-10") + offsets.SemiMonthBegin(day_of_month=20)  # =>
# Timestamp('2024-01-20 00:00:00')
(
    offsets.SemiMonthEnd().day_of_month,  # type: ignore[attr-defined]
    offsets.SemiMonthBegin().day_of_month,  # type: ignore[attr-defined]
)  # => (15, 15)

####################################################
## 4. Week offsets
####################################################

# Week moves by weeks. weekday (Monday=0) anchors it to a day.
day + offsets.Week(), day + offsets.Week(weekday=4)  # =>
# (Timestamp('2024-02-07 10:00:00'), Timestamp('2024-02-02 10:00:00'))
(
    offsets.Week(weekday=4).weekday  # type: ignore[attr-defined]
)  # => 4

# WeekOfMonth is the weekday of week number "week" (0-based) in each month.
# LastWeekOfMonth is the weekday of the last week.
third_friday = offsets.WeekOfMonth(week=2, weekday=4)
(
    day + third_friday,
    third_friday.week,  # type: ignore[attr-defined]
    third_friday.weekday,  # type: ignore[attr-defined]
)  # => (Timestamp('2024-02-16 10:00:00'), 2, 4)
last_monday = offsets.LastWeekOfMonth(weekday=0)
(
    day + last_monday,
    last_monday.week,  # type: ignore[attr-defined]
    last_monday.weekday,  # type: ignore[attr-defined]
)  # => (Timestamp('2024-02-26 10:00:00'), -1, 0)

####################################################
## 5. Quarter, half-year, and year offsets
####################################################

# QuarterEnd ("QE"), QuarterBegin ("QS"), BQuarterEnd ("BQE"), and
# BQuarterBegin ("BQS"). startingMonth sets the month of the first quarter.
day + offsets.QuarterEnd(), day + offsets.QuarterBegin(startingMonth=1)  # =>
# (Timestamp('2024-03-31 10:00:00'), Timestamp('2024-04-01 10:00:00'))
day + offsets.BQuarterEnd(), day + offsets.BQuarterBegin()  # =>
# (Timestamp('2024-03-29 10:00:00'), Timestamp('2024-03-01 10:00:00'))
(
    offsets.QuarterEnd().startingMonth,  # type: ignore[attr-defined]
    offsets.QuarterBegin().startingMonth,  # type: ignore[attr-defined]
)  # => (3, 3)
(
    offsets.BQuarterEnd().startingMonth,  # type: ignore[attr-defined]
    offsets.BQuarterBegin().startingMonth,  # type: ignore[attr-defined]
)  # => (3, 3)

# HalfYearEnd, HalfYearBegin, BHalfYearEnd, and BHalfYearBegin move by half
# years.
day + offsets.HalfYearEnd(), day + offsets.HalfYearBegin()  # =>
# (Timestamp('2024-06-30 10:00:00'), Timestamp('2024-07-01 10:00:00'))
day + offsets.BHalfYearEnd(), day + offsets.BHalfYearBegin()  # =>
# (Timestamp('2024-06-28 10:00:00'), Timestamp('2024-07-01 10:00:00'))
(
    offsets.HalfYearEnd().startingMonth,  # type: ignore[attr-defined]
    offsets.HalfYearBegin().startingMonth,  # type: ignore[attr-defined]
)  # => (6, 1)
(
    offsets.BHalfYearEnd().startingMonth,  # type: ignore[attr-defined]
    offsets.BHalfYearBegin().startingMonth,  # type: ignore[attr-defined]
)  # => (6, 1)

# YearEnd ("YE"), YearBegin ("YS"), BYearEnd ("BYE"), and BYearBegin
# ("BYS"). month sets the month of the year end or start.
day + offsets.YearEnd(), day + offsets.YearBegin()  # =>
# (Timestamp('2024-12-31 10:00:00'), Timestamp('2025-01-01 10:00:00'))
day + offsets.YearEnd(month=6)  # => Timestamp('2024-06-30 10:00:00')
day + offsets.BYearEnd(), day + offsets.BYearBegin()  # =>
# (Timestamp('2024-12-31 10:00:00'), Timestamp('2025-01-01 10:00:00'))
(
    offsets.YearEnd().month,  # type: ignore[attr-defined]
    offsets.YearBegin().month,  # type: ignore[attr-defined]
)  # => (12, 1)
(
    offsets.BYearEnd().month,  # type: ignore[attr-defined]
    offsets.BYearBegin().month,  # type: ignore[attr-defined]
)  # => (12, 1)

####################################################
## 6. Fiscal years and Easter
####################################################

# FY5253 is a 52-53 week fiscal year. It ends on weekday near the end of
# startingMonth. variation is "nearest" or "last".
fiscal = offsets.FY5253(weekday=4, startingMonth=12, variation="nearest")
(
    day + fiscal,
    fiscal.startingMonth,  # type: ignore[attr-defined]
    fiscal.variation,  # type: ignore[attr-defined]
    fiscal.weekday,  # type: ignore[attr-defined]
)  # => (Timestamp('2025-01-03 10:00:00'), 12, 'nearest', 4)
(
    fiscal.get_rule_code_suffix(),  # type: ignore[attr-defined]
    fiscal.get_year_end(pd.Timestamp("2024-06-01")),  # type: ignore[attr-defined]
)  # => ('N-DEC-FRI', datetime.datetime(2025, 1, 3, 0, 0))

# FY5253Quarter gives the quarters of that year. qtr_with_extra_week is
# the quarter that gets the 53rd week.
quarter_rule = {"weekday": 4, "startingMonth": 12, "variation": "nearest"}
fiscal_quarter = offsets.FY5253Quarter(qtr_with_extra_week=1, **quarter_rule)  # type: ignore[arg-type,call-arg]
(
    day + fiscal_quarter,
    fiscal_quarter.qtr_with_extra_week,  # type: ignore[attr-defined]
)  # => (Timestamp('2024-04-05 10:00:00'), 1)
(
    fiscal_quarter.startingMonth,  # type: ignore[attr-defined]
    fiscal_quarter.variation,  # type: ignore[attr-defined]
    fiscal_quarter.weekday,  # type: ignore[attr-defined]
)  # => (12, 'nearest', 4)
(
    fiscal_quarter.get_rule_code_suffix(),  # type: ignore[attr-defined]
    fiscal_quarter.get_weeks(day),  # type: ignore[attr-defined]
)  # => ('N-DEC-FRI', [14, 13, 13, 13])
(
    fiscal_quarter.year_has_extra_week(pd.Timestamp("2024-01-01"))  # type: ignore[attr-defined]
)  # => True

# Easter moves to the next Western Easter Sunday.
day + offsets.Easter()  # => Timestamp('2024-03-31 10:00:00')

####################################################
## 7. Ticks: fixed durations
####################################################

# Tick offsets are fixed durations: Hour ("h"), Minute ("min"), Second
# ("s"), Milli ("ms"), Micro ("us"), and Nano ("ns"). nanos gives the length.
day + offsets.Hour(3), day + offsets.Minute(90), day + offsets.Second(5)  # =>
# (Timestamp('2024-01-31 13:00:00'), Timestamp('2024-01-31 11:30:00'),
# Timestamp('2024-01-31 10:00:05'))
day + offsets.Milli(1), day + offsets.Micro(1), day + offsets.Nano(1)  # =>
# (Timestamp('2024-01-31 10:00:00.001000'), Timestamp('2024-01-31 10:00:00.000001'),
# Timestamp('2024-01-31 10:00:00.000000001'))
isinstance(offsets.Hour(), offsets.Tick), offsets.Hour(3).nanos  # =>
# (True, 10800000000000)

# Day ("D") is a calendar day. It is not a Tick, so it follows DST changes.
offsets.Day(2), isinstance(offsets.Day(), offsets.Tick)  # => (<2 * Days>, False)

####################################################
## 8. Frequencies
####################################################

# to_offset() converts a frequency string or a Timedelta to an offset.
to_offset("2D"), to_offset("90min")  # => (<2 * Days>, <90 * Minutes>)
to_offset("ME"), to_offset(pd.Timedelta(hours=6))  # => (<MonthEnd>, <6 * Hours>)

# Offsets work with arrays of dates too.
pd.DatetimeIndex(["2024-01-15", "2024-02-10"]) + offsets.MonthEnd()  # =>
# DatetimeIndex(['2024-01-31', '2024-02-29'], dtype='datetime64[us]', freq=None)
np.datetime64("2024-01-15") + offsets.Day(1)  # => Timestamp('2024-01-16 00:00:00')

####################################################
## 9. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/offset_frequency.html
# - User guide (DateOffset objects): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html#dateoffset-objects
