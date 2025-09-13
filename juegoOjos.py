import cv2
import random
import numpy as np

# Cargar detector de rostro
detector_cara = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Iniciar cámara en HD
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Crear ventana grande
cv2.namedWindow('Juego: Toca con la cabeza', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Juego: Toca con la cabeza', 1280, 720)

# Posición inicial del puntero (cabeza)
pos_x = 640
pos_y = 360

# Posición del objetivo
objetivo_x = random.randint(100, 1180)
objetivo_y = random.randint(100, 620)
radio_objetivo = 40
puntos = 0

# Suavizado del movimiento
def suavizar(actual, destino, factor=0.2):
    return int(actual + (destino - actual) * factor)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    caras = detector_cara.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    if len(caras) > 0:
        (x, y, w, h) = caras[0]  # Solo seguimos la primera cara
        centro_cara_x = x + w // 2
        centro_cara_y = y + h // 2

        # Suavizar el movimiento del puntero
        pos_x = suavizar(pos_x, centro_cara_x)
        pos_y = suavizar(pos_y, centro_cara_y)

    # Dibujar objetivo
    cv2.circle(frame, (objetivo_x, objetivo_y), radio_objetivo, (0, 255, 0), -1)

    # Dibujar puntero (tu cabeza)
    cv2.circle(frame, (pos_x, pos_y), 20, (0, 0, 255), -1)

    # Verificar colisión
    distancia = np.sqrt((pos_x - objetivo_x)**2 + (pos_y - objetivo_y)**2)
    if distancia < radio_objetivo + 20:
        puntos += 1
        objetivo_x = random.randint(100, 1180)
        objetivo_y = random.randint(100, 620)

    # Mostrar puntaje
    cv2.putText(frame, f'Puntos: {puntos}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    cv2.imshow('Juego: Toca con la cabeza', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
