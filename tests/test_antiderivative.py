from pyaudi import gdual_double as gdual
from pyaudi import exp, log, cbrt
from pyaudi import taylor_model, int_d
import numpy as np
import copy
import math

order = 2

exp_point_x = {"x": 0}
rem_bound = int_d(0.0, 0.0)
domain_x = {"x": int_d(0, 1)}

x = gdual(exp_point_x["x"], "x", order)  # Centered at 0.0, called "x1", to order 5
T_x = taylor_model(x, rem_bound, exp_point_x, domain_x)

f_Tx = T_x + T_x**2
print(f_Tx.integral("x"))

