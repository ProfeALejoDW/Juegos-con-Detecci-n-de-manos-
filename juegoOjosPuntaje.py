import cv2
import random
import numpy as np
import time
import os

# Función para guardar puntaje
def guardar_puntaje(nombre, puntos):
    with open("ranking.txt", "a") as archivo:
        archivo.write(f"{nombre},{puntos}\n")

# Función para mostrar los 5 mejores puntajes
def mostrar_ranking():
    if not os.path.exists("ranking.txt"):
        print("No hay puntajes aún.")
        return
    with open("ranking.txt", "r") as archivo:
        lineas = archivo.readlines()

    datos = []
    for linea in lineas:
        nombre, puntos = linea.strip().split(",")
        datos.append((nombre, int(puntos)))

    datos.sort(key=lambda x: x[1], reverse=True)

    print("\n🏆 RANKING TOP 5 🏆")
    for i, (nombre, puntos) in enumerate(datos[:5]):
        print(f"{i+1}. {nombre} - {puntos} puntos")
    print("----------------------")

# Cargar detector
detector_cara = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Cámara HD
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Ventana grande
cv2.namedWindow('Juego con Ranking', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Juego con Ranking', 1280, 720)

# Posición y objetivo
pos_x, pos_y = 640, 360
objetivo_x = random.randint(100, 1180)
objetivo_y = random.randint(100, 620)
radio_objetivo = 40
puntos = 0

# Suavizar movimiento
def suavizar(actual, destino, factor=0.2):
    return int(actual + (destino - actual) * factor)

# Temporizador (ej. 30 segundos de juego)
tiempo_inicio = time.time()
duracion = 30  # segundos

# Pedir nombre antes de jugar
nombre = input("👤 Ingresa tu nombre para el ranking: ")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    caras = detector_cara.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    if len(caras) > 0:
        (x, y, w, h) = caras[0]
        centro_cara_x = x + w // 2
        centro_cara_y = y + h // 2
        pos_x = suavizar(pos_x, centro_cara_x)
        pos_y = suavizar(pos_y, centro_cara_y)

    # Dibujar objetivo
    cv2.circle(frame, (objetivo_x, objetivo_y), radio_objetivo, (0, 255, 0), -1)
    # Dibujar puntero
    cv2.circle(frame, (pos_x, pos_y), 20, (0, 0, 255), -1)

    # Colisión
    distancia = np.sqrt((pos_x - objetivo_x)**2 + (pos_y - objetivo_y)**2)
    if distancia < radio_objetivo + 20:
        puntos += 1
        objetivo_x = random.randint(100, 1180)
        objetivo_y = random.randint(100, 620)

    # Tiempo restante
    tiempo_restante = int(duracion - (time.time() - tiempo_inicio))
    cv2.putText(frame, f'Puntos: {puntos}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.putText(frame, f'Tiempo: {tiempo_restante}', (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow('Juego con Ranking', frame)

    if tiempo_restante <= 0 or cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

# Guardar y mostrar ranking
guardar_puntaje(nombre, puntos)
mostrar_ranking()
