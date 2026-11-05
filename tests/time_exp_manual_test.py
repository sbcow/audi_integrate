from pyaudi import int_d
"""
This file tests the propagate_validated_step function with interval arithmetic only
"""

x10 = int_d(0.975, 1.025)
x20 = int_d(2.975, 3.025)
dt = 0.01

x_11 = (
    x10
    + (2 * x10 * (1 - x20)) * dt
    + (2 * (1 - x20) * (2 * x10 * (1 - x20)) - 2 * x10 * (-x20 * (1 - x10))) * dt**2 / 2
)

x_21 = (
    x20
    + (-x20 * (1 - x10)) * dt
    + (-(1 - x10) * (-x20 * (1 - x10)) + x20 * (2 * x10 * (1 - x20))) * dt**2 / 2
)

print(f"x_11: {x_11}")
print(f"x_21: {x_21}")

B_0_x1 = x10 + int_d(0, dt) * (2 * x10 * (1 - x20))
print(f"B_0_x1: {B_0_x1}")
eps = 0.01
B_0_x1 = int_d(B_0_x1.lower * (1-eps), B_0_x1.upper * (1+eps))
print(f"inflated B_0_x1: {B_0_x1}")

B_0_x2 = x20 + int_d(0, dt) * (-x20 * (1 - x10))
print(f"B_0_x2: {B_0_x2}")
eps = 0.01
B_0_x2 = int_d(B_0_x2.lower * (1-eps), B_0_x2.upper * (1+eps))
print(f"inflated B_0_x2: {B_0_x2}")

B_1_x1 = x10 + int_d(0, dt) *  (2 * B_0_x1 * (1 - B_0_x2))
B_1_x2 = x20 + int_d(0, dt) *  (-B_0_x2 * (1 - B_0_x1))

print(f"B_1_x1: {B_1_x1}")
print(f"B_1_x2: {B_1_x2}")

B_2_x1 = x10 + int_d(0, dt) *  (2 * B_1_x1 * (1 - B_1_x2))
B_2_x2 = x20 + int_d(0, dt) *  (-B_1_x2 * (1 - B_1_x1))

print(f"B_2_x1: {B_2_x1}")
print(f"B_2_x2: {B_2_x2}")

