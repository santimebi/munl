import numpy as np
from numpy import pi
import matplotlib.pyplot as plt

N = 400
theta = np.sqrt(np.random.rand(N)) * 2 * pi

r_a = 2 * theta + pi
data_a = np.array([np.cos(theta) * r_a, np.sin(theta) * r_a]).T
x_a = data_a + np.random.randn(N, 2)

r_b = -2 * theta - pi
data_b = np.array([np.cos(theta) * r_b, np.sin(theta) * r_b]).T
x_b = data_b + np.random.randn(N, 2)

# Concatenar para normalizar en conjunto
all_points = np.vstack([x_a, x_b])

# Escalado a [-1, 1] en ambos ejes
min_vals = all_points.min(axis=0)
max_vals = all_points.max(axis=0)
scaled_points = 2 * (all_points - min_vals) / (max_vals - min_vals) - 1

# Separar de nuevo
x_a_scaled = scaled_points[:N]
x_b_scaled = scaled_points[N:]

# Añadir etiquetas
res_a = np.append(x_a_scaled, np.zeros((N, 1)), axis=1)
res_b = np.append(x_b_scaled, np.ones((N, 1)), axis=1)
res = np.append(res_a, res_b, axis=0)
np.random.shuffle(res)

np.savetxt("result.csv", res, delimiter=",", header="x,y,label", comments="", fmt='%.5f')

# Plot
plt.figure(figsize=(6, 6))
plt.scatter(x_a_scaled[:, 0], x_a_scaled[:, 1], label="Clase 0", alpha=0.8)
plt.scatter(x_b_scaled[:, 0], x_b_scaled[:, 1], label="Clase 1", alpha=0.8)
plt.title("Datos normalizados entre [-1, 1]")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.axis("equal")
plt.show()
