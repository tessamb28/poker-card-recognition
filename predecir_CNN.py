
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model
from clases_cartas import Card, Motif
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay, matthews_corrcoef

LABELS = [
    '0', '2', '3', '4', '5', '6', '7',
    '8', '9', 'A', 'J', 'K', 'Q',
    'Corazones', 'Picas', 'Rombos',
    'Treboles', 'Others'
]

TARGET_SIZE = (120, 120)


# obtiene la imagen de cada motivo
def obtener_imagen(carta, motivo):

    x, y, w, h = cv2.boundingRect(motivo.contour)

    roi = carta.colorImage[y:y+h, x:x+w]

    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

    imagen = Image.fromarray(roi)
    imagen = imagen.resize(
        TARGET_SIZE, Image.Resampling.NEAREST)

    return np.asarray(imagen, dtype=np.float32)


def predecir(nombre, archivo_modelo, preproceso):

    # carga el modelo y las cartas de test
    modelo = load_model(archivo_modelo, compile=False)

    with np.load('testCards.npz', allow_pickle=True) as datos:
        cartas = datos['Cartas']

    imagenes = []
    motivos = []
    real = []

    # obtiene las imagenes y etiquetas reales
    for carta in cartas:

        for mot in carta.motifs:

            if mot.motifLabel not in LABELS:
                continue

            imagenes.append(obtener_imagen(carta, mot))
            motivos.append(mot)
            real.append(LABELS.index(mot.motifLabel))

    imagenes = np.asarray(imagenes, dtype=np.float32)
    imagenes = preproceso(imagenes)

    real = np.asarray(real)

    # obtiene las predicciones
    resultado = modelo.predict(imagenes, batch_size=8)
    pred = resultado.argmax(axis=1)

    for i, mot in enumerate(motivos):
        mot.motifPredictedLabel = LABELS[pred[i]]

    # calcula los resultados
    total = len(real)
    aciertos = np.sum(real == pred)
    fallos = total - aciertos
    tasa = aciertos / total

    indices = list(range(len(LABELS)))

    cm = confusion_matrix(real, pred, labels=indices)

    report = classification_report(
        real, pred,
        labels=indices,
        target_names=LABELS,
        zero_division=0
    )

    mcc = matthews_corrcoef(real, pred)

    print(f'\n--- RESULTADOS {nombre} ---')
    print('Motivos de test:', total)
    print('Aciertos:', aciertos)
    print('Fallos:', fallos)
    print(f'Tasa de aciertos: {tasa*100:.2f}%')
    print(f'MCC: {mcc:.4f}')

    print('\nClassification report:')
    print(report)

    print('\nMatriz de confusion:')
    print(cm)

    # guarda los resultados
    with open(f'resultados_{nombre}_trabajo.txt',
              'w', encoding='utf-8') as f:

        f.write(f'RESULTADOS {nombre}\n\n')
        f.write(f'Motivos de test: {total}\n')
        f.write(f'Aciertos: {aciertos}\n')
        f.write(f'Fallos: {fallos}\n')
        f.write(f'Tasa de aciertos: {tasa*100:.2f}%\n')
        f.write(f'MCC: {mcc:.4f}\n\n')
        f.write(report)
        f.write('\nMatriz de confusion:\n')
        f.write(str(cm))

    # guarda las cartas con las predicciones
    np.savez(f'testCards_{nombre}.npz', Cartas=cartas)

    # representa la matriz de confusion
    fig, ax = plt.subplots(figsize=(12, 10))

    display = ConfusionMatrixDisplay(
        cm, display_labels=LABELS)

    display.plot(ax=ax, cmap='Blues', values_format='d')

    plt.setp(ax.get_xticklabels(), rotation=90)

    ax.set_title(f'Matriz de confusion {nombre}')
    ax.set_xlabel('Clase predicha')
    ax.set_ylabel('Clase real')
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(f'matriz_{nombre}_trabajo.png', dpi=300)
    plt.show()


if __name__ == '__main__':

    predecir('CNN', 'myCNN.h5', lambda img: img / 255.0)
