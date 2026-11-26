"""Learn the pandas holiday calendars in Y minutes.

Module: pandas 3.1.1
Part:   Date offsets (Holiday calendars, pandas.tseries.holiday)

pandas.tseries.holiday defines holidays and calendars of holidays. A
calendar gives the holiday dates in a range. Use a calendar with
CustomBusinessDay to skip the holidays in business day arithmetic.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

from typing import ClassVar

import pandas as pd
from pandas.tseries import holiday, offsets

####################################################
## 1. Holiday
####################################################

# Holiday(name, month=..., day=...) is a fixed date each year.
# start_date and end_date limit the years.
new_year = holiday.Holiday("New Year", month=1, day=1)
new_year  # => Holiday: New Year (month=1, day=1, )

# dates() gives the dates in a range. return_name=True gives a Series of names.
new_year.dates("2023-01-01", "2025-12-31")  # =>
# DatetimeIndex(['2023-01-01', '2024-01-01', '2025-01-01'],
#               dtype='datetime64[us]', freq='<DateOffset: years=1>')
new_year.dates("2024-01-01", "2024-12-31", return_name=True)  # =>
# 2024-01-01    New Year
# Freq: <DateOffset: years=1>, dtype: str

# offset makes a floating holiday. holiday.MO(3) is the third Monday.
# MO, TU, WE, TH, FR, SA, and SU are the weekday objects.
third = pd.DateOffset(weekday=holiday.MO(3))  # type: ignore[attr-defined]
third_monday = holiday.Holiday("Third Monday", month=1, day=1, offset=third)
third_monday.dates("2024-01-01", "2024-12-31")  # =>
# DatetimeIndex(['2024-01-15'], dtype='datetime64[us]', freq=None)
(
    holiday.TU(1),  # type: ignore[attr-defined]
    holiday.WE,  # type: ignore[attr-defined]
    holiday.TH,  # type: ignore[attr-defined]
    holiday.FR,  # type: ignore[attr-defined]
    holiday.SA,  # type: ignore[attr-defined]
    holiday.SU,  # type: ignore[attr-defined]
)  # => (TU(+1), WE, TH, FR, SA, SU)

####################################################
## 2. Observance rules
####################################################

saturday = pd.Timestamp("2024-06-01")
sunday = pd.Timestamp("2024-06-02")

# An observance moves a holiday that falls on a weekend.
# nearest_workday: Saturday to Friday, Sunday to Monday.
holiday.nearest_workday(saturday), holiday.nearest_workday(sunday)  # =>
# (Timestamp('2024-05-31 00:00:00'), Timestamp('2024-06-03 00:00:00'))

# sunday_to_monday, weekend_to_monday, next_monday, and next_monday_or_tuesday.
holiday.sunday_to_monday(sunday), holiday.weekend_to_monday(saturday)  # =>
# (Timestamp('2024-06-03 00:00:00'), Timestamp('2024-06-03 00:00:00'))
holiday.next_monday(saturday), holiday.next_monday_or_tuesday(saturday)  # =>
# (Timestamp('2024-06-03 00:00:00'), Timestamp('2024-06-03 00:00:00'))

# previous_friday, next_workday, previous_workday, before_nearest_workday,
# and after_nearest_workday.
holiday.previous_friday(sunday), holiday.next_workday(saturday)  # =>
# (Timestamp('2024-05-31 00:00:00'), Timestamp('2024-06-03 00:00:00'))
holiday.previous_workday(sunday)  # => Timestamp('2024-05-31 00:00:00')
holiday.before_nearest_workday(sunday), holiday.after_nearest_workday(saturday)  # =>
# (Timestamp('2024-05-31 00:00:00'), Timestamp('2024-06-03 00:00:00'))

# observance= applies the rule in a Holiday.
observed = holiday.Holiday(
    "Observed",
    month=6,
    day=1,
    observance=holiday.nearest_workday,
)
observed.dates("2024-01-01", "2024-12-31")  # =>
# DatetimeIndex(['2024-05-31'], dtype='datetime64[us]', freq=None)

####################################################
## 3. Calendars
####################################################

# USFederalHolidayCalendar is a built-in calendar. holidays() gives the dates.
us_calendar = holiday.USFederalHolidayCalendar()
us_calendar.holidays("2024-01-01", "2024-03-01")  # =>
# DatetimeIndex(['2024-01-01', '2024-01-15', '2024-02-19'],
#               dtype='datetime64[us]', freq=None)
us_calendar.holidays("2024-01-01", "2024-03-01", return_name=True)  # =>
# 2024-01-01                         New Year's Day
# 2024-01-15    Birthday of Martin Luther King, Jr.
# 2024-02-19                  Washington's Birthday
# dtype: str

# rule_from_name() gives the Holiday rule with a name.
us_calendar.rule_from_name("Labor Day")  # =>
# Holiday: Labor Day (month=9, day=1, offset=<DateOffset: weekday=MO(+1)>)


# A subclass of AbstractHolidayCalendar defines a calendar with rules.
class ShopCalendar(holiday.AbstractHolidayCalendar):
    rules: ClassVar[list[holiday.Holiday]] = [  # type: ignore[misc]
        new_year,
        holiday.Holiday(
            "Shop Day",
            month=5,
            day=10,
            observance=holiday.nearest_workday,
        ),
    ]


# holidays() of the new calendar gives the dates of its rules.
ShopCalendar().holidays("2024-01-01", "2024-12-31")  # =>
# DatetimeIndex(['2024-01-01', '2024-05-10'], dtype='datetime64[us]', freq=None)

# merge() combines the rules of two calendars. inplace=True changes the first.
# merge_class() combines two calendars or rule lists into a list of rules.
len(ShopCalendar().merge(us_calendar))  # => 13
len(holiday.AbstractHolidayCalendar.merge_class(ShopCalendar, us_calendar))  # => 13

####################################################
## 4. Calendar utilities
####################################################

# HolidayCalendarFactory() makes a new calendar class from two calendars.
Combined = holiday.HolidayCalendarFactory("Combined", ShopCalendar, us_calendar)  # type: ignore[arg-type]
Combined().holidays("2024-05-01", "2024-05-31")  # =>
# DatetimeIndex(['2024-05-10', '2024-05-27'], dtype='datetime64[us]', freq=None)

# register() adds a calendar class by name. get_calendar() gets an
# instance by name. Calendar classes register by their name.
holiday.register(ShopCalendar)
holiday.get_calendar("ShopCalendar").holidays("2024-05-01", "2024-05-31")  # =>
# DatetimeIndex(['2024-05-10'], dtype='datetime64[us]', freq=None)

# A calendar in CustomBusinessDay skips the holidays.
business = offsets.CustomBusinessDay(calendar=us_calendar)
pd.Timestamp("2024-01-12") + business  # => Timestamp('2024-01-16 00:00:00')

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/offset_frequency.html#holiday-calendars
# - User guide (holidays): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html#holidays-holiday-calendars
