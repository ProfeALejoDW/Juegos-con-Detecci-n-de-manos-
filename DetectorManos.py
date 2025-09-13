import cv2
import numpy as np

# Iniciar cámara
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('Detección de Manos', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Detección de Manos', 1280, 720)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_blur = cv2.GaussianBlur(frame, (15, 15), 0)

    # Convertir a HSV
    hsv = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2HSV)

    # Rango de color piel en HSV (puedes ajustar según iluminación)
    piel_baja = np.array([0, 20, 70], dtype=np.uint8)
    piel_alta = np.array([20, 255, 255], dtype=np.uint8)

    # Crear máscara
    mascara = cv2.inRange(hsv, piel_baja, piel_alta)

    # Aplicar morfología para limpiar
    kernel = np.ones((5, 5), np.uint8)
    mascara = cv2.dilate(mascara, kernel, iterations=2)
    mascara = cv2.GaussianBlur(mascara, (5, 5), 0)

    # Encontrar contornos
    contornos, _ = cv2.findContours(mascara, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contornos:
        # Tomar el contorno más grande (la mano)
        contorno_max = max(contornos, key=cv2.contourArea)

        if cv2.contourArea(contorno_max) > 10000:
            # Dibujar contorno
            cv2.drawContours(frame, [contorno_max], -1, (0, 255, 0), 2)

            # Calcular centro de la mano
            M = cv2.moments(contorno_max)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                cv2.circle(frame, (cx, cy), 10, (255, 0, 0), -1)
                cv2.putText(frame, "Mano detectada", (cx-50, cy-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow('Detección de Manos', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
