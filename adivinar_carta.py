
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tkinter import Tk, filedialog
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

from segmentar_imagen_trabajo import segmentar_cartas, RESOLUTION
from predecir_CNN import obtener_imagen, LABELS
from reconocer_cartas import reconocer_carta, PALOS, FIGURAS


# selecciona una fotografia
def seleccionar_imagen():

    root = Tk()
    root.withdraw()

    ruta = filedialog.askopenfilename(
        initialdir='imagenes',
        title='Seleccione una imagen',
        filetypes=[('Imagenes', '*.jpg *.jpeg *.png')]
    )

    root.destroy()

    return ruta


# clasifica los motivos de una carta
def clasificar_motivos(carta, modelo):

    if not carta.motifs:
        return

    imagenes = []

    for mot in carta.motifs:
        imagenes.append(obtener_imagen(carta, mot))

    imagenes = np.asarray(imagenes, dtype=np.float32)
    imagenes = preprocess_input(imagenes)

    resultado = modelo.predict(imagenes, verbose=0)
    pred = resultado.argmax(axis=1)

    for i, mot in enumerate(carta.motifs):
        mot.motifPredictedLabel = LABELS[pred[i]]


# muestra las cartas sobre la imagen original
def mostrar_cartas(img, cartas, colores=None):

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    for i, carta in enumerate(cartas):

        x = int(carta.boundingBox.x[0])
        y = int(carta.boundingBox.y[0])
        w = int(carta.boundingBox.width[0])
        h = int(carta.boundingBox.height[0])

        if colores is None:

            color = 'blue'
            texto = f'Carta {i+1}'

        else:

            color = colores[i]
            figura = carta.predictedFigure
            palo = carta.predictedSuit

            if figura == '0':
                figura = '10'

            if figura == 'iii':
                figura = '?'

            if palo == 'i':
                palo = '?'

            texto = f'{figura} de {palo}'

        rect = Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor=color,
            facecolor='none'
        )

        ax.add_patch(rect)

        ax.text(x, max(y-10, 0), texto,
                fontsize=10,
                color='white',
                bbox=dict(facecolor=color,
                          edgecolor='none'))

    ax.axis('off')

    if colores is None:
        ax.set_title('Cartas detectadas')
    else:
        ax.set_title('Identificacion de cartas de poquer')

    plt.tight_layout()

    if colores is not None:
        plt.savefig('prediccion_final.png', dpi=300)

    plt.show()


# introduce las etiquetas reales para comprobar el resultado
def etiquetar_cartas(cartas):

    print('\nIntroduce la figura y el palo de cada carta')
    print('Ejemplo: 4 Treboles')
    print('Palos:', ', '.join(PALOS))

    for i, carta in enumerate(cartas):

        while True:

            datos = input(f'Carta {i+1}: ').strip().split()

            if not datos:
                break

            if len(datos) != 2:
                print('Formato incorrecto')
                continue

            figura = datos[0].upper()
            palo = datos[1].capitalize().replace('é', 'e')

            if figura == '10':
                figura = '0'

            if figura in FIGURAS and palo in PALOS:

                carta.realFigure = figura
                carta.realSuit = palo
                break

            print('Figura o palo incorrecto')


def main():

    ruta = seleccionar_imagen()

    if not ruta:
        return

    img = cv2.imread(ruta)

    if img is None:
        print('No se ha podido abrir la imagen')
        return

    img = cv2.resize(
        img, None,
        fx=RESOLUTION, fy=RESOLUTION
    )

    # segmenta las cartas de la fotografia
    cartas = segmentar_cartas(img)

    print('\nCartas detectadas:', len(cartas))

    if not cartas:
        return

    # permite comprobar las predicciones
    comprobar = input(
        '¿Introducir las etiquetas reales? (s/n): '
    ).lower()

    if comprobar == 's':

        mostrar_cartas(img, cartas)
        etiquetar_cartas(cartas)

    # carga el modelo con mejores resultados
    modelo = load_model('VGG16.keras', compile=False)

    colores = []
    aciertos = 0
    evaluadas = 0

    print('\n--- PREDICCIONES ---')

    for i, carta in enumerate(cartas):

        clasificar_motivos(carta, modelo)

        palo, figura = reconocer_carta(carta)

        print(f'Carta {i+1}: {figura} de {palo}')

        # compara la prediccion con la etiqueta real
        if carta.realSuit in PALOS and \
           carta.realFigure in FIGURAS:

            evaluadas += 1

            if palo == carta.realSuit and \
               figura == carta.realFigure:

                colores.append('green')
                aciertos += 1
                print('Acierto')

            else:
                colores.append('red')
                print('Fallo')

        else:
            colores.append('blue')

    if evaluadas > 0:

        print('\nCartas evaluadas:', evaluadas)
        print('Cartas correctas:', aciertos)
        print('Cartas incorrectas:', evaluadas-aciertos)
        print(f'Tasa de aciertos: {100*aciertos/evaluadas:.2f}%')

    mostrar_cartas(img, cartas, colores)


if __name__ == '__main__':
    main()
