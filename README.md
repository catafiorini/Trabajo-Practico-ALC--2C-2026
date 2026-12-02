# Calibración y Pose de la Cámara

Trabajo Práctico de **Álgebra Lineal Computacional**
Licenciatura en Ciencia de Datos — FCEN, UBA (2do cuatrimestre 2026)

## ¿De qué se trata?

A partir de fotos 2D, recuperar información del mundo real: distancias, posiciones y velocidades. Para eso se usa el modelo de cámara *pinhole*, la calibración de la cámara y la estimación de su posición (pose).

Todas las operaciones de álgebra lineal (productos de matrices, factorizaciones QR, SVD y Cholesky, inversas, normas) están implementadas desde cero, sin usar las funciones ya hechas de NumPy ni OpenCV.

## Resultados

- **Fútbol:** a partir de una sola foto, ubicamos a Enzo a 22,6 m de la línea de gol al momento del remate y determinamos qué jugadores estaban en fuera de juego en una jugada dudosa.
- **Tránsito:** con capturas de una cámara en una esquina de Buenos Aires, estimamos la velocidad real de una peatona (≈ 4,8 km/h), un taxi (≈ 50 km/h) y una camioneta (≈ 55 km/h).
- **Drones:** con el método POSIT, calculamos que la cámara de un drone está a 4,26 m de altura respecto de una marca "H" y el movimiento necesario para aterrizar sobre ella.

## Contenido

- `alc.py`: biblioteca con todas las funciones del laboratorio y del TP.
- `test_labo.py`: tests de las funciones del laboratorio.
- `grupo_alfajorverde_TP.ipynb`: notebook con el desarrollo, los resultados y las conclusiones.
- `template-alumnos-20261020/`: imágenes y datos de cada ejercicio.

## Integrantes

- Chicolino de Luca Juan Pablo
- D'Angelo Genaro
- Fiorini Catalina
- Flores Garcia Emanuel
