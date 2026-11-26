"""Learn matplotlib.units in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.units

matplotlib.units lets you plot your own data types, such as quantities
with units. A ConversionInterface converts the values to numbers and gives
the default ticks and the axis label. Register the converter for your type
in matplotlib.units.registry. Dates and categories use this mechanism.

Install:
    pip install matplotlib==3.11.2
"""

import datetime
from decimal import Decimal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker, units
from matplotlib.axis import Axis

####################################################
## 1. The registry
####################################################

# registry maps a type to a converter. get_converter() finds the converter
# for some data. The units module has no type hints for these functions.
type(units.registry).__name__  # => 'Registry'
date_converter = units.registry.get_converter([datetime.date(2026, 1, 1)])  # type: ignore[no-untyped-call]
text_converter = units.registry.get_converter(["a", "b"])  # type: ignore[no-untyped-call]
number_converter = units.registry.get_converter([1.0, 2.0])  # type: ignore[no-untyped-call]
type(date_converter).__name__, type(text_converter).__name__  # =>
#     ('_SwitchableDateConverter', 'StrCategoryConverter')
number_converter is None  # => True

# DecimalConverter converts decimal.Decimal values to floats.
type(units.registry[Decimal]).__name__  # => 'DecimalConverter'
converted = units.DecimalConverter.convert(Decimal("1.5"), None, None)  # type: ignore[no-untyped-call]
converted  # => 1.5

####################################################
## 2. Write a converter
####################################################


# A unit type: a length in meters.
class Meters:
    def __init__(self, value: float) -> None:
        self.value = value


# A ConversionInterface has three static methods. convert() returns
# numbers. axisinfo() returns an AxisInfo with the ticks and the label.
# default_units() returns the unit of the data.
class MetersConverter(units.ConversionInterface):
    @staticmethod
    def convert(obj: object, _unit: object, _axis: Axis | None) -> object:
        items = obj if isinstance(obj, list | tuple | np.ndarray) else [obj]
        return [item.value if isinstance(item, Meters) else item for item in items]

    @staticmethod
    def axisinfo(_unit: object, _axis: Axis) -> units.AxisInfo:
        meters_format = ticker.FormatStrFormatter("%g m")
        return units.AxisInfo(majfmt=meters_format, label="length")  # type: ignore[no-untyped-call]

    @staticmethod
    def default_units(_x: object, _axis: Axis) -> str:
        return "meters"


# Register the converter for the type. Then plot the values directly.
units.registry[Meters] = MetersConverter()
fig, ax = plt.subplots()
ax.plot([Meters(1), Meters(2), Meters(4)], [1, 2, 3])  # type: ignore[arg-type]
axis_units = ax.xaxis.get_units()  # type: ignore[no-untyped-call]
ax.get_xlabel(), axis_units  # => ('length', 'meters')
fig.canvas.draw()
ax.get_xticklabels()[1].get_text()  # => '1 m'
plt.close(fig)

####################################################
## 3. AxisInfo and errors
####################################################

# AxisInfo holds majloc, minloc, majfmt, minfmt, label, and default_limits.
step = ticker.MultipleLocator(1)
info = units.AxisInfo(majloc=step, label="x", default_limits=(0, 10))  # type: ignore[no-untyped-call]
type(info.majloc).__name__, info.label, info.default_limits  # => ('MultipleLocator',
#     'x', (0, 10))

# ConversionError means that a converter cannot convert a value.
issubclass(units.ConversionError, TypeError)  # => True

# Registry is a dict subclass. Remove a converter with del.
del units.registry[Meters]
Meters in units.registry, issubclass(units.Registry, dict)  # => (False, True)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/units_api.html
# - Units example: https://matplotlib.org/3.11.2/gallery/units/basic_units.html
