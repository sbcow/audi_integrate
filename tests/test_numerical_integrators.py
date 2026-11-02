import numpy as np
from audi_integrate import *
import matplotlib.pyplot as plt

test_sin = lambda t, y: np.cos(t)


th = np.linspace(0, 2 * np.pi, 30)
y0 = np.array([0.0])

y1 = euler(test_sin, 0.0, y0, th)
y2 = rk4_t(test_sin, 0.0, y0, th)
y3 = rk78_t(test_sin, 0.0, y0, th)

y_exact = np.sin(th).reshape(-1, 1)

fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.plot(th, y_exact - y_exact, label='exact', c='k')
ax.plot(th, y_exact - y1, label='euler', c='b')
ax.plot(th, y_exact - y2, label='rk4_t', c='g')
ax.plot(th, y_exact - y3, label='rk78_t', c='y')
ax.legend()
ax.set_yscale('log')
plt.show()
