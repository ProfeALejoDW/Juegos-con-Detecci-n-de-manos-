import cv2
import numpy as np
import math

# Iniciar cámara
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('Abierta o Cerrada', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Abierta o Cerrada', 1280, 720)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_blur = cv2.GaussianBlur(frame, (15, 15), 0)
    hsv = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2HSV)

    # Rango piel (ajustable)
    piel_baja = np.array([0, 20, 70], np.uint8)
    piel_alta = np.array([20, 255, 255], np.uint8)

    mascara = cv2.inRange(hsv, piel_baja, piel_alta)
    mascara = cv2.dilate(mascara, np.ones((5, 5), np.uint8), iterations=2)
    mascara = cv2.GaussianBlur(mascara, (5, 5), 0)

    # Contornos
    contornos, _ = cv2.findContours(mascara, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contornos:
        contorno_max = max(contornos, key=cv2.contourArea)

        if cv2.contourArea(contorno_max) > 10000:
            # Convex Hull
            hull = cv2.convexHull(contorno_max, returnPoints=False)
            defects = cv2.convexityDefects(contorno_max, hull)

            dedos = 0

            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(contorno_max[s][0])
                    end = tuple(contorno_max[e][0])
                    far = tuple(contorno_max[f][0])

                    # Calcular ángulo entre dedos
                    a = math.dist(start, end)
                    b = math.dist(start, far)
                    c = math.dist(end, far)
                    angulo = math.acos((b**2 + c**2 - a**2)/(2*b*c + 1e-5))  # evitar división por 0

                    if angulo <= math.pi / 2:  # Menor a 90 grados
                        dedos += 1
                        cv2.circle(frame, far, 8, (255, 0, 0), -1)

            # Mostrar resultado
            if dedos >= 3:
                texto = "Mano Abierta"
            else:
                texto = "Mano Cerrada"

            # Dibujar contorno
            cv2.drawContours(frame, [contorno_max], -1, (0, 255, 0), 2)
            cv2.putText(frame, texto, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

    cv2.imshow('Abierta o Cerrada', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
