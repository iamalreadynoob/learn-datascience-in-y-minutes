"""Learn matplotlib.sankey in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.sankey

matplotlib.sankey draws Sankey diagrams: flows with widths that show the
amounts. Each flow goes into or out of a node. Positive flows go in and
negative flows go out. Use it to show how a quantity splits or joins, for
example an energy balance.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.sankey import Sankey

####################################################
## 1. One diagram
####################################################

# add() adds a diagram. flows are the amounts (positive in, negative out).
# orientations: 0 is horizontal, 1 is up, -1 is down. finish() draws the
# diagrams and returns a list of named tuples.
fig, ax = plt.subplots()
sankey = Sankey(ax=ax, unit=" kWh", scale=0.01)
sankey.add(
    flows=[100, -60, -30, -10],
    labels=["input", "used", "lost", "stored"],
    orientations=[0, 0, 1, -1],
)
diagrams = sankey.finish()
len(diagrams), type(diagrams[0].patch).__name__  # => (1, 'PathPatch')

# Each diagram has the flows, the angles, the tips, and the texts.
diagrams[0].flows  # => array([100, -60, -30, -10])
[text.get_text() for text in diagrams[0].texts]  # => ['input\n100 kWh', 'used\n60 kWh',
#                                                     'lost\n30 kWh', 'stored\n10 kWh']
diagrams[0].tips.shape  # => (4, 2)
plt.close(fig)

####################################################
## 2. Options
####################################################

# scale sets the width for each unit of flow. format formats the numbers.
# gap, radius, shoulder, offset, head_angle, and margin set the shape.
fig, ax = plt.subplots()
sankey = Sankey(
    ax=ax,
    scale=0.1,
    unit="%",
    format="%.0f",
    gap=0.3,
    head_angle=120,
    margin=0.5,
)
sankey.add(
    flows=[5, -3, -2],
    labels=["in", "a", "b"],
    orientations=[0, 1, -1],
    pathlengths=[0.5, 0.25, 0.25],
)
diagrams = sankey.finish()
[text.get_text() for text in diagrams[0].texts]  # => ['in\n5%', 'a\n3%', 'b\n2%']

# trunklength sets the length of the main part. facecolor and other patch
# properties style the diagram.
sankey2 = Sankey(ax=ax, scale=0.1)
sankey2.add(flows=[4, -4], trunklength=2.0, facecolor="tab:green")
to_hex(sankey2.finish()[0].patch.get_facecolor())  # => '#2ca02c'
plt.close(fig)

####################################################
## 3. Connect diagrams
####################################################

# prior is the index of an earlier diagram. connect=(i, j) joins output i of
# the prior diagram to input j of this diagram.
fig, ax = plt.subplots()
chain = Sankey(ax=ax, scale=0.1)
chain.add(flows=[3, -3], labels=["source", ""], orientations=[0, 0])
chain.add(
    flows=[3, -2, -1],
    labels=["", "end", "side"],
    orientations=[0, 0, 1],
    prior=0,
    connect=(1, 0),
)
chained = chain.finish()
len(chained), chained[1].flows  # => (2, array([ 3, -2, -1]))
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/sankey_api.html
# - Sankey examples: https://matplotlib.org/3.11.2/gallery/specialty_plots/sankey_basics.html
