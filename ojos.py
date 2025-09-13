import cv2

# Cargar clasificadores
detector_cara = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
detector_ojos = cv2.CascadeClassifier('haarcascade_eye.xml')

# Iniciar cámara en HD
camara = cv2.VideoCapture(0)
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Crear ventana grande
cv2.namedWindow('Seguimiento de Ojos', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Seguimiento de Ojos', 1280, 720)

while True:
    ret, frame = camara.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detección de caras
    caras = detector_cara.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in caras:
        roi_gris = gris[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detección de ojos dentro del rostro
        ojos = detector_ojos.detectMultiScale(roi_gris)

        for (ox, oy, ow, oh) in ojos:
            cx = x + ox + ow // 2
            cy = y + oy + oh // 2

            # Dibujar láser o puntero sobre el ojo
            cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

    # Mostrar número de ojos detectados (opcional)
    texto = f"Caras: {len(caras)}"
    cv2.putText(frame, texto, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow('Seguimiento de Ojos', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camara.release()
cv2.destroyAllWindows()
