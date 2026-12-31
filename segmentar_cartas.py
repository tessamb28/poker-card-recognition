
# segmentar_cartas.py
import cv2
import numpy as np
from pathlib import Path
import os
from clases_cartas import Card, Motif

VISUALIZAR = False

window_original = 'Original_image'
window_threshold = 'Thresholded_image'
window_roi = 'ROI image'


def segmentar_objetos_carta(Carta):
    # umbraliza la carta
    _, thresh_roi = cv2.threshold(
        Carta.grayImage, 185, 255, cv2.THRESH_BINARY_INV)

    total, labels, values, _ = cv2.connectedComponentsWithStats(
        thresh_roi, connectivity=4, ltype=cv2.CV_32S)

    imagen = Carta.colorImage.copy()
    mascara = np.zeros(Carta.grayImage.shape, dtype=np.uint8)
    Carta.motifs = []

    for k in range(1, total):
        area = values[k, cv2.CC_STAT_AREA]

        if not 1000 < area < 40000:
            continue

        componentMask = (labels == k).astype('uint8') * 255

        contours, _ = cv2.findContours(
            componentMask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        if not contours:
            continue

        cnt = max(contours, key=len)
        mu = cv2.moments(cnt)

        if mu['m00'] == 0:
            continue

        # guarda las características geométricas
        motif = Motif()
        motif.motifId = len(Carta.motifs)
        motif.contour = cnt

        x0, y0, w0, h0 = cv2.boundingRect(cnt)
        motif.boundingBox = (x0, y0, w0, h0)

        motif.area = cv2.contourArea(cnt)
        motif.perimeter = cv2.arcLength(cnt, True)
        motif.moments = mu
        motif.huMoments = cv2.HuMoments(mu).flatten()

        motif.centroid = np.array([
            mu['m10'] / mu['m00'],
            mu['m01'] / mu['m00']
        ], dtype=np.intc)

        center, radius = cv2.minEnclosingCircle(cnt)
        motif.circleCenter = np.array(center, dtype=np.intc)
        motif.circleRadious = radius

        # ajusta una elipse al motivo
        eje_menor = 0.0
        eje_mayor = 0.0

        if len(cnt) >= 5:
            motif.ellipse = cv2.fitEllipse(cnt)
            eje_menor, eje_mayor = sorted(motif.ellipse[1])

        # calcula el color medio en bgr
        motif.meanColor = np.array(
            cv2.mean(Carta.colorImage, mask=componentMask)[:3])

        # añade las características a la lista
        motif.features = []

        motif.features.append(float(motif.area))
        motif.features.append(float(motif.perimeter))

        for valor in motif.huMoments:
            motif.features.append(float(valor))

        motif.features.append(float(eje_menor))
        motif.features.append(float(eje_mayor))

        for valor in motif.meanColor:
            motif.features.append(float(valor))

        # añade el motivo a la carta
        Carta.motifs.append(motif)
        mascara = cv2.bitwise_or(mascara, componentMask)

        cv2.drawContours(imagen, [cnt], -1, (0, 255, 0), 2)

        # muestra cada motivo
        if VISUALIZAR:
            img_motivo = Carta.colorImage.copy()

            cv2.rectangle(img_motivo, (x0, y0),
                          (x0+w0, y0+h0), (0, 255, 0), 2)

            cv2.drawContours(img_motivo, [cnt], -1, (255, 0, 0), 3)

            cv2.circle(img_motivo, tuple(motif.centroid),
                       4, (255, 0, 0), 2)

            cv2.circle(img_motivo, tuple(motif.circleCenter),
                       int(radius), (255, 0, 0), 2)

            cv2.imshow(window_threshold, thresh_roi)
            cv2.imshow(window_roi, img_motivo)
            cv2.waitKey(0)

    print(f'Motivos encontrados: {len(Carta.motifs)}')

    if Carta.motifs:
        print(f'Características por motivo: {len(Carta.motifs[0].features)}')

    return imagen, mascara


def main():
    low_H = 155
    Cards = []
    icard = 0

    # selecciona el conjunto de imágenes
    print('1. Training')
    print('2. Test')

    opcion = input('Seleccione 1 o 2: ').strip()

    if opcion == '1':
        conjunto = 'Training'
        nombre = 'trainCards.npz'

    elif opcion == '2':
        conjunto = 'Test'
        nombre = 'testCards.npz'

    else:
        print('Opción incorrecta')
        return

    # busca las carpetas del conjunto
    base = Path(__file__).resolve().parent / 'imagenes'

    carpetas = sorted([
        p for p in base.rglob('*')
        if p.is_dir() and p.name.lower() == conjunto.lower()
    ])

    if not carpetas:
        print(f'No se encuentra la carpeta {conjunto}')
        return

    # selecciona la carpeta si hay varias
    if len(carpetas) > 1:
        print('\nCarpetas encontradas:')

        for i, carpeta in enumerate(carpetas):
            print(f'{i+1}. {carpeta}')

        seleccion = input('Seleccione la carpeta: ').strip()

        if not seleccion.isdigit():
            print('Opción incorrecta')
            return

        seleccion = int(seleccion)

        if not 1 <= seleccion <= len(carpetas):
            print('Opción incorrecta')
            return

        path = str(carpetas[seleccion-1])

    else:
        path = str(carpetas[0])

    print(f'\nProcesando: {path}')

    if VISUALIZAR:
        cv2.namedWindow(window_original, cv2.WINDOW_NORMAL)
        cv2.namedWindow(window_threshold, cv2.WINDOW_NORMAL)
        cv2.namedWindow(window_roi, cv2.WINDOW_NORMAL)

    for root, dirs, files in os.walk(path):

        for name in sorted(files):

            if not name.lower().endswith(('.jpg', '.jpeg')):
                continue

            filename = os.path.join(root, name)

            print(f'\nImagen: {name}')

            img = cv2.imread(filename)

            if img is None:
                print('No se ha podido leer la imagen')
                continue

            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # obtiene las componentes de las cartas
            _, thresh1 = cv2.threshold(
                img_gray, low_H, 255, cv2.THRESH_BINARY_INV)

            totalLabels, label_ids, values, centroid = (
                cv2.connectedComponentsWithStats(
                    255-thresh1, connectivity=4, ltype=cv2.CV_32S)
            )

            for i in range(1, totalLabels):

                area = values[i, cv2.CC_STAT_AREA]

                if area <= 300000:
                    continue

                output = (label_ids == i).astype('uint8') * 255

                contours, _ = cv2.findContours(
                    output, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if not contours:
                    continue

                # obtiene el rectángulo de la carta
                x1 = values[i, cv2.CC_STAT_LEFT]
                y1 = values[i, cv2.CC_STAT_TOP]
                w = values[i, cv2.CC_STAT_WIDTH]
                h = values[i, cv2.CC_STAT_HEIGHT]

                # recorta la carta en gris y color
                roi = img_gray[y1:y1+h, x1:x1+w].copy()
                roi_color = img[y1:y1+h, x1:x1+w].copy()

                rows, cols = roi.shape[:2]

                # calcula el giro de la carta
                minRect = cv2.minAreaRect(contours[0])
                angle = minRect[2]

                if minRect[1][0] > minRect[1][1]:
                    angle -= 90

                M = cv2.getRotationMatrix2D(
                    (cols / 2, rows / 2), angle, 1.0)

                # amplía la imagen para evitar recortes
                coseno = abs(M[0, 0])
                seno = abs(M[0, 1])

                nuevo_ancho = int(np.ceil(
                    rows * seno + cols * coseno))

                nuevo_alto = int(np.ceil(
                    rows * coseno + cols * seno))

                M[0, 2] += nuevo_ancho / 2 - cols / 2
                M[1, 2] += nuevo_alto / 2 - rows / 2

                # aplica la rotación
                roi = cv2.warpAffine(
                    roi, M, (nuevo_ancho, nuevo_alto))

                roi_color = cv2.warpAffine(
                    roi_color, M, (nuevo_ancho, nuevo_alto))

                # crea la carta
                c = Card()
                c.cardId = icard

                c.boundingBox.x = x1
                c.boundingBox.y = y1
                c.boundingBox.width = w
                c.boundingBox.height = h

                c.angle = angle
                c.grayImage = roi
                c.colorImage = roi_color

                # obtiene los motivos
                if VISUALIZAR:
                    cv2.imshow(window_original, img)

                imagen, mascara = segmentar_objetos_carta(c)

                # añade la carta a la lista
                Cards.append(c)
                icard += 1

                print(f'Cartas en la lista: {icard}')

                if VISUALIZAR:
                    cv2.imshow(window_threshold, mascara)
                    cv2.imshow(window_roi, imagen)
                    cv2.waitKey(0)

    if VISUALIZAR:
        cv2.destroyAllWindows()

    # comprueba que se han detectado cartas
    if not Cards:
        print('No se han detectado cartas')
        return

    # guarda el conjunto de cartas
    filecard = Path(__file__).resolve().parent / nombre

    np.savez(filecard, Cartas=Cards)

    print('\n--- RESULTADOS ---')
    print(f'Conjunto: {conjunto}')
    print(f'Cartas guardadas: {len(Cards)}')
    print(f'Motivos guardados: {sum(len(c.motifs) for c in Cards)}')
    print(f'Archivo: {filecard}')
    print(f'Tamaño del archivo: {os.path.getsize(filecard)} bytes')


if __name__ == '__main__':
    main()
