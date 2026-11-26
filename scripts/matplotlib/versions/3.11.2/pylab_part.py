"""Learn pylab in Y minutes.

Module: matplotlib 3.11.2
Part:   pylab

pylab is an old module that puts pyplot and NumPy in one namespace, like
MATLAB. The documentation discourages it: it hides where the names come
from, and it overwrites Python built-ins such as sum(). Use
"import matplotlib.pyplot as plt" and "import numpy as np" instead.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np

####################################################
## 1. What pylab has
####################################################

# pylab (also matplotlib.pylab) has the pyplot functions and the NumPy
# functions in one module.
pylab.plot is plt.plot, pylab.linspace is np.linspace  # => (True, True)
pylab.figure is plt.figure, pylab.sin is np.sin  # => (True, True)

# It also has the functions of numpy.random and numpy.linalg.
pylab.randn is np.random.randn, pylab.inv is np.linalg.inv  # => (True, True)

# It replaces some Python built-ins with the NumPy versions. Thus
# "from pylab import *" changes sum(), round(), and others.
pylab.sum is np.sum, pylab.sum(range(4)), sum(range(4))  # => (True, np.int64(6), 6)

####################################################
## 2. Old code with pylab
####################################################

# Old scripts often look like this. It works, but use pyplot and NumPy in
# new code.
x = pylab.linspace(0, 2 * pylab.pi, 20)
lines = pylab.plot(x, pylab.sin(x))
pylab.title("sin")
len(lines), plt.gca().get_title()  # => (1, 'sin')
pylab.close("all")

# The same code with pyplot and NumPy.
x = np.linspace(0, 2 * np.pi, 20)
fig, ax = plt.subplots()
ax.plot(x, np.sin(x))
ax.set_title("sin")
ax.get_title()  # => 'sin'
plt.close(fig)

####################################################
## 3. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/pylab.html
# - Matplotlib application interfaces: https://matplotlib.org/3.11.2/users/explain/figure/api_interfaces.html
