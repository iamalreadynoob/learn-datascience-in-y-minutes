"""Learn ydata_profiling.report in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.report

ydata_profiling.report changes a description into the sections of a report.
The structure is a tree of Renderable objects (Root, Container, Table, HTML,
and more). A flavour (HTML or widgets) renders the tree. Use it to add your
own section to a report, or to format numbers as the report does.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import copy
import os
import warnings

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.report import formatters, get_report_structure
from ydata_profiling.report.presentation import core
from ydata_profiling.report.presentation.core import HTML, Container, Root, Table
from ydata_profiling.report.presentation.core.renderable import Renderable
from ydata_profiling.report.presentation.flavours import HTMLReport
from ydata_profiling.report.presentation.flavours.flavours import get_flavour_mapping

df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 35, 28, 61],
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", None],
    },
)
profile = ProfileReport(df, title="Customers", progress_bar=False)

####################################################
## 1. The report structure
####################################################

# profile.report is the Root of the tree. It has a body, a footer, and the
# HTML style.
root = profile.report
type(root).__name__  # => 'Root'
list(root.content)  # => ['body', 'footer', 'style', 'name']

# The body is a Container. Each item is one section of the report.
body = root.content["body"]
body.sequence_type  # => 'sections'
section_names = [section.name for section in body.content["items"]]
section_names  # => ['Overview', 'Variables', 'Interactions', 'Correlations',
#                    'Missing values', 'Sample', 'Duplicate rows']

# anchor_id is the HTML id of the section. Use it in a link: report.html#sample.
anchor_ids = [section.anchor_id for section in body.content["items"]]
anchor_ids[-2:]  # => ['sample', 'duplicate']

# get_report_structure(config, description) builds a new Root.
new_root = get_report_structure(profile.config, profile.description_set)
isinstance(new_root, Root)  # => True

####################################################
## 2. Presentation classes
####################################################

# ydata_profiling.report.presentation.core has one class for each item.
sorted(core.__all__)  # => ['Alerts', 'Collapse', 'Container', 'CorrelationTable',
#   'Dropdown', 'Duplicate', 'FrequencyTable', 'FrequencyTableSmall', 'HTML',
#   'Image', 'Root', 'Sample', 'Scores', 'Table', 'ToggleButton', 'Variable',
#   'VariableInfo']

# Each class is a Renderable with content, name, and anchor_id.
note = HTML("<p>Checked by the data team.</p>", name="Note", anchor_id="note")
isinstance(note, Renderable)  # => True
note.content  # => {'html': '<p>Checked by the data team.</p>', 'name': 'Note',
#                   'anchor_id': 'note'}

# Table(rows, style, name=None, caption=None) shows name/value rows.
size_table = Table(
    [{"name": "Rows", "value": "8"}, {"name": "Columns", "value": "2"}],
    style=profile.config.html.style,
    name="Size",
)

# Container(items, sequence_type, nested=False, name=None, anchor_id=None)
# groups items. sequence_type selects the layout, for example "list",
# "grid", "tabs", "sections", or "named_list".
notes = Container(
    [note, size_table],
    sequence_type="list",
    name="Notes",
    anchor_id="notes",
)
notes  # => Container(name=Notes)

####################################################
## 3. Add a section to a report
####################################################

# Change the tree before the first to_html(). If the report has HTML in the
# cache, call profile.invalidate_cache("rendering") first.
body.content["items"].append(notes)
html = profile.to_html()
"Checked by the data team." in html  # => True
'id="notes"' in html or "id=notes" in html  # => True

####################################################
## 4. Flavours: render the tree
####################################################

# HTMLReport(structure) changes each item to its HTML class. Then render()
# returns the HTML text. The function changes the object in place, thus
# give it a copy.
html_table = HTMLReport(copy.deepcopy(size_table))
table_html = " ".join(html_table.render().split())
table_html[:30]  # => '<div class="table-responsive">'
HTMLReport(copy.deepcopy(note)).render()  # => '<p>Checked by the data team.</p>'

# WidgetReport(structure) does the same for Jupyter widgets.
# It needs ipywidgets. profile.to_widgets() uses it.

# get_flavour_mapping(name) returns the classes of a flavour.
len(get_flavour_mapping("html"))  # => 17
# get_flavour_mapping("pdf")  # Raises ValueError: Flavour 'pdf' is not registered.

####################################################
## 5. Formatters
####################################################

# ydata_profiling.report.formatters formats the values in the report.
formatters.fmt_percent(0.125)  # => '12.5%'
formatters.fmt_percent(0.0004)  # => '< 0.1%'
formatters.fmt_bytesize(1536)  # => '1.5 KiB'
formatters.fmt_bytesize(5 * 1024**2)  # => '5.0 MiB'

# fmt_numeric(value, precision=10) uses significant digits.
formatters.fmt_numeric(3.14159265, precision=3)  # => '3.14'
# Very small and very large numbers use an HTML exponent (<sup>).
formatters.fmt_numeric(123456789.0)  # => '123456789'
formatters.fmt_number(1234567)  # => '1234567'

# Times.
formatters.fmt_timespan(3725)  # => '1 hour, 2 minutes and 5 seconds'
ninety_seconds = pd.Timedelta(seconds=90)
formatters.fmt_timespan_timedelta(ninety_seconds)  # => '1 minute and 30 seconds'

# fmt_monotonic(value): 2 and -2 are strict, 1 and -1 are not, 0 is neither.
formatters.fmt_monotonic(2)  # => 'Strictly increasing'
formatters.fmt_monotonic(-1)  # => 'Decreasing'
formatters.fmt_monotonic(0)  # => 'Not monotonic'

# HTML helpers.
formatters.fmt_color("high", "red")  # => '<span style="color:red">high</span>'
formatters.fmt_class("high", "bad")  # => '<span class="bad">high</span>'
formatters.fmt_array(np.array([1, 2]))  # => '[1 2]'
formatters.fmt(0.5)  # => '0.5'
formatters.help("A short help text")[:8]  # => '<span cl'
# fmt_badge(value) changes a count in brackets into a badge.
badge = formatters.fmt_badge("Alerts (3)")
badge  # => 'Alerts <span class="badge text-bg-secondary align-text-top">3</span>'

# list_args lets a formatter take a list. Most formatters use it.
formatters.fmt_percent([0.1, 0.25])  # => ['10.0%', '25.0%']

####################################################
## 6. References
####################################################

# - Customize reports: https://docs.profiling.ydata.ai/4.18/features/custom_reports/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/tree/4.18.4/src/ydata_profiling/report
