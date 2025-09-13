import cv2
import numpy as np

# Cargar detector de rostro
detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Iniciar cámara
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('Juego Personaje', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Juego Personaje', 1280, 720)

# Posición inicial del personaje
personaje_x = 640
personaje_y = 600
vel_salto = 0
en_suelo = True

# Parámetros
gravedad = 2
fuerza_salto = -30
limites_x = (50, 1230)

# Posición anterior de la cabeza para detectar salto
prev_y_cara = None

# Suavizado
def suavizar(actual, destino, factor=0.3):
    return int(actual + (destino - actual) * factor)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectar cara
    caras = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    if len(caras) > 0:
        (x, y, w, h) = caras[0]
        centro_x = x + w // 2
        centro_y = y + h // 2

        # Mover personaje en X con la cabeza
        personaje_x = suavizar(personaje_x, centro_x, 0.2)
        personaje_x = np.clip(personaje_x, *limites_x)

        # Detectar salto por movimiento vertical rápido
        if prev_y_cara is not None:
            desplazamiento_y = prev_y_cara - centro_y
            if desplazamiento_y > 40 and en_suelo:
                vel_salto = fuerza_salto
                en_suelo = False

        prev_y_cara = centro_y

        # Dibujar rectángulo del rostro
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Física del salto
    personaje_y += vel_salto
    vel_salto += gravedad

    if personaje_y >= 600:
        personaje_y = 600
        vel_salto = 0
        en_suelo = True

    # Dibujar personaje
    cv2.circle(frame, (personaje_x, personaje_y), 40, (255, 0, 0), -1)
    cv2.putText(frame, "Mueve la cabeza para jugar", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow('Juego Personaje', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
