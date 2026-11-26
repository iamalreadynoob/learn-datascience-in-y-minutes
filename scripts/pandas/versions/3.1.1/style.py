"""Learn the pandas Styler in Y minutes.

Module: pandas 3.1.1
Part:   Style (pandas.io.formats.style.Styler)

DataFrame.style gives a Styler. A Styler formats the values and adds CSS
styles for display in Jupyter or for export to HTML, LaTeX, Typst, Excel,
or text. The data does not change. Styler needs jinja2.

Install:
    pip install pandas==3.1.1
    pip install jinja2==3.1.6 matplotlib==3.11.2 openpyxl==3.1.5
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import tempfile
from pathlib import Path

import pandas as pd
from pandas.io.formats.style import Styler

folder = tempfile.TemporaryDirectory()
work = Path(folder.name)
df = pd.DataFrame(
    {"price": [1.5, 22.25, 3.0], "stock": [10, None, 4]},
    index=pd.Index(["pen", "ink", "pad"], name="item"),
)

####################################################
## 1. Make a Styler
####################################################

# DataFrame.style returns a Styler. Styler(df, ...) does the same with
# options: precision, na_rep, uuid, caption, and more.
styler = df.style
type(styler).__name__  # => 'Styler'
(
    Styler(df, precision=1, uuid="prices").uuid  # type: ignore[attr-defined]
)  # => 'prices'

# to_string() shows the formatted table as text.
print(styler.to_string())
# prints:
#  price stock
# item
# pen 1.500000 10.000000
# ink 22.250000 nan
# pad 3.000000 4.000000

####################################################
## 2. Format the values
####################################################

# format() sets the display of the values: precision, na_rep, thousands,
# decimal, a format string, or a function. subset selects the columns.
print(df.style.format(precision=1, na_rep="-").to_string())
# prints:
#  price stock
# item
# pen 1.5 10.0
# ink 22.2 -
# pad 3.0 4.0
print(df.style.format({"price": "${:.2f}"}, subset=["price"]).to_string())
# prints:
#  price stock
# item
# pen $1.50 10.000000
# ink $22.25 nan
# pad $3.00 4.000000

# format_index() formats the index labels. format_index_names() formats
# the index names. relabel_index() replaces the labels.
upper_labels = df.style.format_index(str.upper, axis=0).format_index_names(str.title)  # type: ignore[arg-type]
print(upper_labels.to_string())  # type: ignore[attr-defined]
# prints:
#  price stock
# Item
# PEN 1.500000 10.000000
# INK 22.250000 nan
# PAD 3.000000 4.000000
print(df.style.relabel_index(["A", "B", "C"], axis=0).to_string(delimiter=","))
# prints:
# ,price,stock
# item,,
# A,1.500000,10.000000
# B,22.250000,nan
# C,3.000000,4.000000

# hide() hides the index, the columns, or some rows and columns.
hidden = df.style.hide(axis="index").hide(subset=["stock"], axis="columns")
print(hidden.to_string())
# prints:
# price
# 1.500000
# 22.250000
# 3.000000

####################################################
## 3. Add CSS styles
####################################################

# map() calls a function on each value. It returns a CSS string or None.
# apply() calls a function on each column (axis=0), row (axis=1), or the
# whole table (axis=None). It returns one CSS string for each value.
red = df.style.map(lambda value: "color: red;" if value > 5 else None, subset="price")  # type: ignore[arg-type]
red.to_html().count("color: red;")  # => 1
bold = {True: "font-weight: bold;", False: ""}
bold_max = df.style.apply(lambda column: (column == column.max()).map(bold))
bold_max.to_html().count("font-weight: bold;")  # => 1

# map_index() and apply_index() style the labels.
blue_label = df.style.map_index(lambda label: "color: blue;" if label == "ink" else "")
blue_label.to_html().count("color: blue;")  # => 1
italic = df.style.apply_index(
    lambda labels: ["font-style: italic;"] * len(labels),
    axis=1,
)
italic.to_html().count("italic")  # => 1

# set_properties() sets the same CSS on all the values (or a subset).
right = df.style.set_properties(subset=["price"], **{"text-align": "right"})
right.to_html().count("text-align: right;")  # => 1

# set_td_classes() adds CSS classes to the cells from a DataFrame of names.
classes = pd.DataFrame("cheap", index=df.index, columns=df.columns)
'class="data row0 col0 cheap"' in df.style.set_td_classes(classes).to_html()  # => True

# set_table_styles() adds CSS rules with selectors. set_table_attributes()
# adds HTML attributes to <table>.
gray_header = [{"selector": "th", "props": "background: #eee;"}]
table_styled = df.style.set_table_styles(gray_header)  # type: ignore[arg-type]
"background: #eee;" in table_styled.to_html()  # => True
'class="prices"' in df.style.set_table_attributes('class="prices"').to_html()  # => True

# set_caption() adds a caption. set_sticky() keeps the index or the header
# visible on scroll. set_uuid() sets the id of the table.
"<caption>Prices</caption>" in df.style.set_caption("Prices").to_html()  # => True
"position: sticky;" in df.style.set_sticky(axis="index").to_html()  # => True
'id="T_shop"' in df.style.set_uuid("shop").to_html()  # => True

# set_tooltips() adds hover text from a DataFrame of strings.
tips = pd.DataFrame({"price": ["low", None, None], "stock": None}, index=df.index)
"low" in df.style.set_tooltips(tips).to_html()  # => True

# clear() removes all the styles. pipe() calls a function with the Styler.
# clear() changes the Styler in place and returns None.
cleared = df.style.map(lambda _: "color: red;")
cleared.clear()
cleared.to_html().count("color: red;")  # => 0
(
    df.style.pipe(lambda styler: styler.set_caption("From pipe")).caption  # type: ignore[attr-defined]
)  # => 'From pipe'

# concat() adds the rows of another Styler, for example a summary row.
summary = df.agg(["sum"]).style.format(precision=0)
print(df.style.format(precision=2).concat(summary).to_string())
# prints:
#  price stock
# item
# pen 1.50 10.00
# ink 22.25 nan
# pad 3.00 4.00
# sum 27 14

####################################################
## 4. Built-in styles
####################################################

# highlight_max(), highlight_min(), and highlight_null() style one value in
# each column. color sets the background color. props sets other CSS.
# to_latex(convert_css=True) converts some CSS, so it shows the styled cells.
bold_top = df.style.highlight_max(props="font-weight: bold;").format(precision=1)
print(bold_top.to_latex(convert_css=True))
# prints:
# \begin{tabular}{lrr}
#  & price & stock \\
# item &  &  \\
# pen & 1.5 & \bfseries 10.0 \\
# ink & \bfseries 22.2 & nan \\
# pad & 3.0 & 4.0 \\
# \end{tabular}

# to_html() writes one CSS rule for all the cells with the same style.
yellow_top = df.style.highlight_max(color="yellow").set_uuid("h").to_html()
"#T_h_row0_col1, #T_h_row1_col0 {" in yellow_top  # => True
df.style.highlight_min(axis=0, props="color: green;").to_html().count("green;")  # => 1
df.style.highlight_null(color="pink").to_html().count("pink;")  # => 1

# highlight_between() colors the values in a range. highlight_quantile()
# colors the values in a quantile range.
in_range = df.style.highlight_between(left=2, right=12, color="orange")
in_range.to_html().count("orange")  # => 1
top_half = df.style.highlight_quantile(q_left=0.5, subset=["price"], color="cyan")
top_half.to_html().count("cyan")  # => 1

# background_gradient() and text_gradient() color by value with a
# matplotlib colormap. bar() draws bars in the cells.
"background-color: #" in df.style.background_gradient(cmap="Blues").to_html()  # => True
"color: #" in df.style.text_gradient(cmap="Reds").to_html()  # => True
"linear-gradient" in df.style.bar(subset=["price"], color="lightblue").to_html()  # =>
# True

####################################################
## 5. Export
####################################################

# to_html() gives HTML with a <style> block. to_latex() gives LaTeX.
# to_typst() gives a Typst table. to_string() gives text.
html = df.style.format(precision=1).set_uuid("x").to_html()
html.splitlines()[0]  # => '<style type="text/css">'
print(df.style.format(precision=1, na_rep="-").to_latex())
# prints:
# \begin{tabular}{lrr}
#  & price & stock \\
# item &  &  \\
# pen & 1.5 & 10.0 \\
# ink & 22.2 & - \\
# pad & 3.0 & 4.0 \\
# \end{tabular}
print(df.style.format(precision=1, na_rep="-").to_typst())
# prints:
# #table(
#   columns: 3,
#   [], [price], [stock],
#   [item], [], [],
#
#   [pen], [1.5], [10.0],
#   [ink], [22.2], [-],
#   [pad], [3.0], [4.0],
# )

# to_excel() writes the styles to an Excel file. It needs openpyxl.
df.style.highlight_max(color="yellow").to_excel(work / "styled.xlsx")
pd.read_excel(work / "styled.xlsx", index_col=0).shape  # => (3, 2)

# export() gives the styles that use() can apply to another DataFrame.
saved = df.style.highlight_max(color="yellow").export()
other = df * 2
other.style.use(saved).to_html().count("yellow;")  # => 1

####################################################
## 6. Templates
####################################################

# env is the jinja2 Environment. loader is its loader. The template_*
# attributes are the jinja2 templates for each output.
type(Styler.env).__name__, type(Styler.loader).__name__  # =>
# ('Environment', 'FileSystemLoader')
Styler.template_html.name, Styler.template_html_style.name  # =>
# ('html.tpl', 'html_style.tpl')
Styler.template_html_table.name  # => 'html_table.tpl'
(
    Styler.template_latex.name,
    Styler.template_typst.name,  # type: ignore[attr-defined]
)  # => ('latex.tpl', 'typst.tpl')
(
    Styler.template_string.name  # type: ignore[attr-defined]
)  # => 'string.tpl'

# from_custom_template() makes a Styler subclass with your own template.
template_dir = work / "templates"
template_dir.mkdir()
(template_dir / "framed.tpl").write_text(
    '{% extends "html_table.tpl" %}\n'
    '{% block table %}<div class="frame">{{ super() }}</div>{% endblock table %}\n',
)
Framed = Styler.from_custom_template(str(template_dir), html_table="framed.tpl")
'<div class="frame">' in Framed(df).to_html()  # => True

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/style.html
# - User guide (table visualization): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/style.html
