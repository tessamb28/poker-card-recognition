import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from clases_cartas import Card
from segmentar_cartas import segmentar_objetos_carta

RESOLUTION = 1
UMBRAL = 155
AREA_MINIMA = 300000


def segmentar_cartas(img):

    cartas = []

    # convierte la imagen a gris y la umbraliza
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(
        img_gray, UMBRAL, 255, cv2.THRESH_BINARY_INV)

    total, etiquetas, datos, centros = (
        cv2.connectedComponentsWithStats(
            255 - thresh, connectivity=4, ltype=cv2.CV_32S)
    )

    for i in range(1, total):

        area = datos[i, cv2.CC_STAT_AREA]

        if area <= AREA_MINIMA:
            continue

        mascara = (etiquetas == i).astype('uint8') * 255

        contornos, _ = cv2.findContours(
            mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contornos:
            continue

        # obtiene el rectangulo de la carta
        x = datos[i, cv2.CC_STAT_LEFT]
        y = datos[i, cv2.CC_STAT_TOP]
        w = datos[i, cv2.CC_STAT_WIDTH]
        h = datos[i, cv2.CC_STAT_HEIGHT]

        roi = img_gray[y:y+h, x:x+w].copy()
        roi_color = img[y:y+h, x:x+w].copy()

        filas, columnas = roi.shape

        # calcula el giro de la carta
        rect = cv2.minAreaRect(contornos[0])
        angulo = rect[2]

        if rect[1][0] > rect[1][1]:
            angulo -= 90

        M = cv2.getRotationMatrix2D(
            (columnas / 2, filas / 2), angulo, 1)

        coseno = abs(M[0, 0])
        seno = abs(M[0, 1])

        ancho = int(np.ceil(filas * seno + columnas * coseno))
        alto = int(np.ceil(filas * coseno + columnas * seno))

        M[0, 2] += ancho / 2 - columnas / 2
        M[1, 2] += alto / 2 - filas / 2

        # crea la carta y guarda sus datos
        carta = Card()

        carta.cardId = len(cartas)
        carta.boundingBox.x = x
        carta.boundingBox.y = y
        carta.boundingBox.width = w
        carta.boundingBox.height = h
        carta.angle = angulo

        carta.grayImage = cv2.warpAffine(
            roi, M, (ancho, alto))

        carta.colorImage = cv2.warpAffine(
            roi_color, M, (ancho, alto))

        # obtiene los motivos de la carta
        segmentar_objetos_carta(carta)

        cartas.append(carta)

    return cartas


def main():

    # selecciona una imagen
    root = Tk()
    root.withdraw()

    ruta = filedialog.askopenfilename(
        initialdir='imagenes',
        title='Seleccione una imagen',
        filetypes=[('Imagenes', '*.jpg *.jpeg *.png')]
    )

    root.destroy()

    if not ruta:
        return

    img = cv2.imread(ruta)

    if img is None:
        print('No se ha podido abrir la imagen')
        return

    # mantiene la resolucion original
    img = cv2.resize(img, None, fx=RESOLUTION, fy=RESOLUTION)

    cartas = segmentar_cartas(img)

    resultado = img.copy()

    print('\n--- RESULTADOS ---')
    print('Cartas detectadas:', len(cartas))

    # dibuja las cartas detectadas
    for carta in cartas:

        x = int(carta.boundingBox.x[0])
        y = int(carta.boundingBox.y[0])
        w = int(carta.boundingBox.width[0])
        h = int(carta.boundingBox.height[0])

        cv2.rectangle(resultado, (x, y),
                      (x+w, y+h), (255, 0, 0), 5)

        cv2.putText(resultado,
                    f'Carta {carta.cardId + 1}',
                    (x, max(y-10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2, (255, 0, 0), 4)

        print('Carta:', carta.cardId + 1,
              '| Motivos:', len(carta.motifs))

    # muestra la segmentacion
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))

    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax[0].set_title('Imagen original')

    ax[1].imshow(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB))
    ax[1].set_title('Cartas segmentadas')

    for a in ax:
        a.axis('off')

    plt.tight_layout()
    plt.savefig('segmentacion_trabajo.png', dpi=300)
    plt.show()


if __name__ == '__main__':
    main()