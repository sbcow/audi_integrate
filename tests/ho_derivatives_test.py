from audi_integrate import *
import sympy as sp

t = sp.Symbol("t")
x = sp.Function("x")(t)
# y = sp.Function("y")(t)
variables = [x]

# Define the function f(x(t), y(t), z(t))
# f = x**2 + y * z + sp.sin(x)
# f = [1+y, -x**2]
f = [sp.sin(x)]

# Generate all partial derivatives up to order 2
max_order = 4
derivatives, lambdified_derivatives = generate_time_derivatives_recursive(f, variables, t, max_order)

# Print the results
# order_sorted_derivatives = dict(sorted(derivatives.items(), key=lambda item: item[0][1]))
# var_sorted_derivatives = dict(sorted(derivatives.items(), key=lambda item: item[0][0]))
for it, row in enumerate(derivatives):
    for it2, derivative in enumerate(row):
        var = variables[it]
        order = it2
        print(f"d^{order}f_{var}/dt^{order} = {derivative}")

