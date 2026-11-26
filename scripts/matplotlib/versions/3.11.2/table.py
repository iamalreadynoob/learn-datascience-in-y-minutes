"""Learn matplotlib.table in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.table

matplotlib.table draws a table of text cells on an Axes. Axes.table() and
table() make a Table from a 2D list of strings, with row and column labels
and colors. Use the Table and Cell methods to change the size, the font,
and the edges of the cells.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import table
from matplotlib.colors import to_hex

####################################################
## 1. Make a table
####################################################

# ax.table() (or table(ax, ...)) adds a Table. cellText is a 2D list of
# strings. loc places the table: "bottom", "top", "center", "upper left",
# and more.
fig, ax = plt.subplots()
ax.axis("off")
sales = table.table(
    ax,
    cellText=[["10", "20"], ["30", "40"]],
    rowLabels=["north", "south"],
    colLabels=["Q1", "Q2"],
    loc="center",
)
type(sales).__name__, len(sales.get_celld())  # => ('Table', 8)

# The cells are a dict of (row, column) to Cell. Row 0 has the column
# labels. Column -1 has the row labels.
sales[0, 0].get_text().get_text(), sales[1, -1].get_text().get_text()  # => ('Q1',
#     'north')
sales[2, 1].get_text().get_text()  # => '40'

# cellColours, rowColours, and colColours color the cells. cellLoc,
# rowLoc, and colLoc align the text. colWidths sets the widths.
colored = ax.table(
    cellText=[["a", "b"]],
    cellColours=[["lightblue", "white"]],
    colColours=["gray", "gray"],
    colLabels=["x", "y"],
    cellLoc="center",
    colWidths=[0.2, 0.3],
    loc="bottom",
)
to_hex(colored[1, 0].get_facecolor())  # => '#add8e6'
colored[1, 1].get_width()  # => 0.3

# edges selects the visible edges: "closed", "open", "horizontal",
# "vertical", or letters of "BRTL".
ax.table(cellText=[["1"]], edges="horizontal", loc="top")[0, 0].visible_edges  # => 'BT'
plt.close(fig)

####################################################
## 2. Change the table
####################################################

# auto_set_font_size(False) stops the automatic font size. set_fontsize()
# sets it. scale() makes the cells wider and taller.
fig, ax = plt.subplots()
grid = ax.table(cellText=[["1", "2"], ["3", "4"]], loc="center")
grid.auto_set_font_size(False)
grid.set_fontsize(12)
grid.scale(1.5, 2)
grid[0, 0].get_fontsize()  # => 12.0

# auto_set_column_width() fits the columns to the text.
grid.auto_set_column_width([0, 1])

# add_cell() adds a cell. edges sets the default edges of new cells.
new_cell = grid.add_cell(2, 0, width=0.2, height=0.1, text="5", loc="left")
type(new_cell).__name__, new_cell.get_text().get_text()  # => ('Cell', '5')
grid.edges  # => 'closed'

# codes maps the loc names to numbers. FONTSIZE and AXESPAD are defaults.
table.Table.codes["center"], table.Table.FONTSIZE, table.Table.AXESPAD  # => (9, 10,
#     0.02)

# contains(), get_children(), and get_window_extent() work as for other
# artists.
fig.canvas.draw()
len(grid.get_children()), grid.get_window_extent().width > 0  # => (5, np.True_)
plt.close(fig)

####################################################
## 3. Cell and CustomCell
####################################################

# A Cell is a Rectangle with a Text. PAD is the padding as a fraction of
# the width. set_text_props() styles the text.
cell = table.Cell((0, 0), width=0.2, height=0.1, text="value", loc="right")
cell.set_text_props(color="red", fontweight="bold")
cell.get_text().get_color(), table.Cell.PAD  # => ('red', 0.1)

# visible_edges sets the edges to draw. CustomCell is an alias of Cell.
cell.visible_edges = "BT"
cell.visible_edges, table.CustomCell is table.Cell  # => ('BT', True)

# get_path() returns the path of the visible edges. get_required_width()
# and get_text_bounds() need a renderer.
cell.get_path().codes  # => array([1, 2, 1, 2, 1], dtype=uint8)
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/table_api.html
# - Table demo: https://matplotlib.org/3.11.2/gallery/misc/table_demo.html
