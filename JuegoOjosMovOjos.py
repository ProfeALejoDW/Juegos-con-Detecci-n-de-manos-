import cv2

# Cargar clasificadores Haar
detector_cara = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
detector_ojos = cv2.CascadeClassifier('haarcascade_eye.xml')

# Iniciar cámara HD
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Ventana grande
cv2.namedWindow('Control con Ojos', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Control con Ojos', 1280, 720)

# Posición inicial del puntero
puntero_x, puntero_y = 640, 360

# Suavizar movimiento
def suavizar(actual, destino, factor=0.25):
    return int(actual + (destino - actual) * factor)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectar cara
    caras = detector_cara.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    if len(caras) > 0:
        (x, y, w, h) = caras[0]
        roi_gris = gris[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detectar ojos en la región del rostro
        ojos = detector_ojos.detectMultiScale(roi_gris)

        if len(ojos) > 0:
            (ox, oy, ow, oh) = ojos[0]  # Usamos solo el primer ojo detectado
            centro_ojox = x + ox + ow // 2
            centro_ojoy = y + oy + oh // 2

            # Suavizar puntero
            puntero_x = suavizar(puntero_x, centro_ojox)
            puntero_y = suavizar(puntero_y, centro_ojoy)

            # Dibujar el ojo
            cv2.circle(frame, (centro_ojox, centro_ojoy), 10, (0, 255, 0), 2)

    # Dibujar el puntero controlado por el ojo
    cv2.circle(frame, (puntero_x, puntero_y), 20, (0, 0, 255), -1)
    cv2.putText(frame, "Mueve este punto con tus ojos", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow('Control con Ojos', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
