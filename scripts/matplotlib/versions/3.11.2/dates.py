"""Learn matplotlib.dates in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.dates

matplotlib.dates converts dates to numbers (days since the epoch) and gives
the tick locators and formatters for date axes. matplotlib uses them when
you plot datetime or datetime64 values. Use them to set the date ticks and
the date format of an axis.

Install:
    pip install matplotlib==3.11.2
"""

import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import dates as mdates

####################################################
## 1. Convert dates to numbers
####################################################

# matplotlib stores a date as a float: the number of days since the epoch.
# get_epoch() returns the epoch (default 1970-01-01). The dates module has
# no type hints, so mypy needs the "type: ignore" comments.
epoch = mdates.get_epoch()  # type: ignore[no-untyped-call]
epoch  # => '1970-01-01T00:00:00'

# date2num() converts datetime, date, or datetime64 values. num2date()
# converts back to datetime objects in UTC.
noon = datetime.datetime(2026, 1, 2, 12, 0, tzinfo=datetime.UTC)
noon_number = mdates.date2num(noon)  # type: ignore[no-untyped-call]
noon_number  # => np.float64(20455.5)
day_number = mdates.date2num(np.datetime64("2026-01-02"))  # type: ignore[no-untyped-call]
day_number  # => np.float64(20455.0)
back = mdates.num2date(20455.5)  # type: ignore[no-untyped-call]
back  # => datetime.datetime(2026, 1, 2, 12, 0, tzinfo=datetime.timezone.utc)

# datestr2num() parses date strings with dateutil.
parsed = mdates.datestr2num(["2026-01-02", "2026-01-03 06:00"])  # type: ignore[no-untyped-call]
parsed  # => array([20455. , 20456.25])

# num2timedelta() converts a number of days to a timedelta.
duration = mdates.num2timedelta(1.5)  # type: ignore[no-untyped-call]
duration  # => datetime.timedelta(days=1, seconds=43200)

# drange() returns numbers from start to end (end not included) with a
# timedelta step.
start = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
one_day = datetime.timedelta(days=1)
steps = mdates.drange(start, start + 3 * one_day, one_day)  # type: ignore[no-untyped-call]
steps  # => array([20454., 20455., 20456.])

# set_epoch() changes the epoch. Call it before the first date conversion,
# or it raises RuntimeError.
# mdates.set_epoch("2000-01-01T00:00:00")

####################################################
## 2. Plot dates
####################################################

# Plot datetime values directly. The axis gets an AutoDateLocator and an
# AutoDateFormatter.
days = np.arange("2026-01-01", "2026-03-01", dtype="datetime64[D]")
fig, ax = plt.subplots()
ax.plot(days, np.arange(days.size))
type(ax.xaxis.get_major_locator()).__name__  # => 'AutoDateLocator'
type(ax.xaxis.get_major_formatter()).__name__  # => 'AutoDateFormatter'
fig.canvas.draw()
[label.get_text() for label in ax.get_xticklabels()][:3]  # => ['2026-01-01',
#     '2026-01-08', '2026-01-15']

# fig.autofmt_xdate() rotates the date labels so that they do not overlap.
fig.autofmt_xdate(rotation=30)
plt.close(fig)

####################################################
## 3. Date formatters
####################################################

# DateFormatter uses a strftime format. tz sets the time zone.
fig, ax = plt.subplots()
ax.plot(days, np.arange(days.size))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))  # type: ignore[no-untyped-call]
fig.canvas.draw()
[label.get_text() for label in ax.get_xticklabels()][:2]  # => ['01 Jan', '08 Jan']

# ConciseDateFormatter writes short labels and puts the year or the month
# in the offset text. formats and offset_formats change them.
locator = mdates.AutoDateLocator()  # type: ignore[no-untyped-call]
ax.xaxis.set_major_locator(locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))  # type: ignore[no-untyped-call]
fig.canvas.draw()
[label.get_text() for label in ax.get_xticklabels()][:3]  # => ['Jan', '08', '15']
ax.xaxis.get_offset_text().get_text()  # => '2026-Mar'

# AutoDateFormatter selects a format for the tick spacing. scaled maps the
# spacing (in days) to the format.
auto = mdates.AutoDateFormatter(locator, defaultfmt="%Y-%m-%d")  # type: ignore[no-untyped-call]
auto.scaled[1.0]  # => '%Y-%m-%d'
plt.close(fig)

####################################################
## 4. Date locators
####################################################

# AutoDateLocator selects the tick spacing. minticks and maxticks limit the
# number of ticks.
fig, ax = plt.subplots()
ax.plot(days, np.arange(days.size))
few_ticks = mdates.AutoDateLocator(minticks=3, maxticks=6)  # type: ignore[no-untyped-call]
ax.xaxis.set_major_locator(few_ticks)
fig.canvas.draw()
len(ax.get_xticks()) <= 7  # => True

# MonthLocator, WeekdayLocator, DayLocator, and YearLocator put ticks on
# some months, weekdays, days, or years. interval keeps every n-th tick.
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))  # type: ignore[no-untyped-call]
ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))  # type: ignore[no-untyped-call]
fig.canvas.draw()
tick_dates = mdates.num2date(ax.get_xticks())  # type: ignore[no-untyped-call]
[day.date().isoformat() for day in tick_dates]  # => ['2026-01-01', '2026-02-01',
#                                                    '2026-03-01']
first_minor = mdates.num2date(ax.xaxis.get_minorticklocs()[0])  # type: ignore[no-untyped-call]
first_minor.strftime("%a")  # => 'Mon'
mdates.DayLocator(interval=7)  # type: ignore[no-untyped-call]
mdates.YearLocator(base=5, month=1, day=1)  # type: ignore[no-untyped-call]

# HourLocator, MinuteLocator, SecondLocator, and MicrosecondLocator are for
# short times.
hours = mdates.HourLocator(byhour=range(0, 24, 6))  # type: ignore[no-untyped-call]
hour_ticks = hours.tick_values(start, start + datetime.timedelta(days=1))  # type: ignore[no-untyped-call]
hour_ticks  # => array([20454. , 20454.25, 20454.5 , 20454.75, 20455. ])
mdates.MinuteLocator(byminute=[0, 30])  # type: ignore[no-untyped-call]
mdates.SecondLocator(interval=10)  # type: ignore[no-untyped-call]
mdates.MicrosecondLocator(interval=500)  # type: ignore[no-untyped-call]
plt.close(fig)

# RRuleLocator uses a recurrence rule. rrulewrapper wraps dateutil.rrule.
# The frequencies are YEARLY, MONTHLY, WEEKLY, DAILY, HOURLY, MINUTELY, and
# SECONDLY.
rule = mdates.rrulewrapper(mdates.MONTHLY, bymonthday=15, interval=2)  # type: ignore[no-untyped-call]
rule_locator = mdates.RRuleLocator(rule)  # type: ignore[no-untyped-call]
january = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
rule_ticks = rule_locator.tick_values(january, january + datetime.timedelta(days=120))  # type: ignore[no-untyped-call]
rule_dates = mdates.num2date(rule_ticks)  # type: ignore[no-untyped-call]
[day.date() for day in rule_dates]  # => [datetime.date(2026, 1, 15),
#                                        datetime.date(2026, 3, 15)]

# DateLocator is the base class of the date locators.
issubclass(mdates.RRuleLocator, mdates.DateLocator)  # => True

# relativedelta (from dateutil) adds months or years to a date.
(january + mdates.relativedelta(months=1, days=2)).date()  # => datetime.date(2026, 2,
#     3)

####################################################
## 5. Date converters
####################################################

# rcParams["date.converter"] is "auto" (default) or "concise". "concise"
# uses the ConciseDateFormatter. rc_context() changes it for one figure.
with matplotlib.rc_context({"date.converter": "concise"}):
    fig, ax = plt.subplots()
    ax.plot(days[:10], np.arange(10))
    type(ax.xaxis.get_major_formatter()).__name__  # => 'ConciseDateFormatter'

# DateConverter converts dates for an axis. ConciseDateConverter uses the
# ConciseDateFormatter. Register one for a type in matplotlib.units.registry.
matplotlib.units.registry[np.datetime64] = mdates.ConciseDateConverter()  # type: ignore[no-untyped-call]
fig2, ax2 = plt.subplots()
ax2.plot(days[:10], np.arange(10))
type(ax2.xaxis.get_major_formatter()).__name__  # => 'ConciseDateFormatter'
issubclass(mdates.ConciseDateConverter, mdates.DateConverter)  # => True
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/dates_api.html
# - Date tick labels: https://matplotlib.org/3.11.2/gallery/text_labels_and_annotations/date.html
# - Concise date formatter: https://matplotlib.org/3.11.2/gallery/ticks/date_concise_formatter.html
