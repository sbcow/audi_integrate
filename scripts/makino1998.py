'''
So far this example is failing cause the definition of the problem is quite chaotic and unclear
'''
import sympy as sp


s = sp.Symbol('s')
x = sp.Function('x')(t)
y = sp.Function('y')(t)
a = sp.Function('a')(t)
b = sp.Function('b')(t)

dx_ds = (1 + h * x) * a / (p_s / p_0)
dy_ds = (1 + h * x) * b / (p_s / p_0)
da_ds = h * p_s / p_0 + (e / p_0) * (1 / ds_dt * E_x + dy_ds * B_s - (1 + h * x) * B_y)
db_ds = e / p_0 * (1 / ds_dt) * E_y + (1 + h * x) * B_x - dx_ds * B_s)

# p_s / p_0 = sp.sqrt((p ** 2 - p_x ** 2 - p_y ** 2) / p_o ** 2) = sp.sqrt((p / p_0) ** 2 - a**2 - b**2)
# p = p_0 # on p. 163
p_s / p_0 = sp.sqrt(1 - a**2 - b**2)

dx_ds = (1 + h * x) * a / sp.sqrt(1 - a**2 - b**2)
dy_ds = (1 + h * x) * b / sp.sqrt(1 - a**2 - b**2)
da_ds = h * sp.sqrt(1 - a**2 - b**2) + (e / p_0) * (1 / ds_dt * E_x + dy_ds * B_s - (1 + h * x) * B_y)
db_ds = e / p_0 * (1 / ds_dt) * E_y + (1 + h * x) * B_x - dx_ds * B_s)

a = p_x / p_0
b = p_b / p_0

R = 2.67 #m
h = 1 / R
B_y = p_0 / (e * R)
