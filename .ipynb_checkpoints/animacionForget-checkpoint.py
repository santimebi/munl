import imageio.v2 as imageio
import os
import sys

# Ruta al directorio donde están las imágenes
carpeta = "ruta/a/tu/carpeta"  # por ejemplo, "./" si es el actual
numero_img = int(sys.argv[1])
duracion = int(sys.argv[2])
# Ordenar y cargar imágenes con nombre "epoch i.png"
imagenes = []
for i in range(numero_img):  # ajusta al número total de imágenes que tengas
    path = f"img/epoch_{i}.png"
    imagen = imageio.imread(path)
    imagenes.append(imagen)

# Crear el GIF
duracion_total_segundos = duracion  # duración total de la animación
fps = len(imagenes) / duracion_total_segundos
imageio.mimsave("animacion.gif", imagenes, fps=fps)