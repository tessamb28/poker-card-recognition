
import cv2
import numpy as np
import matplotlib.pyplot as plt
from clases_cartas import Card, Motif
from entrenar_kNN import MOTIF_LABELS
from entrenar_kNN import obtener_caracteristicas, normalizar
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay, matthews_corrcoef


def main():

    # carga el modelo entrenado
    modelo = cv2.ml.KNearest_load('kNN.xml')

    with np.load('parametros_kNN.npz') as datos:
        minimo = datos['minimo']
        rango = datos['rango']
        k = int(datos['k'].item())
        modo = str(datos['modo'].item())

    # carga las cartas de test
    with np.load('testCards.npz', allow_pickle=True) as datos:
        cartas = datos['Cartas']

    real = []
    pred = []

    for carta in cartas:

        for mot in carta.motifs:

            if mot.motifLabel not in MOTIF_LABELS:
                continue

            # obtiene y normaliza las caracteristicas
            muestra = np.array(
                [obtener_caracteristicas(mot, modo)]
            )

            muestra = normalizar(muestra, minimo, rango)

            # predice la clase del motivo
            _, resultado, _, _ = modelo.findNearest(muestra, k)

            indice = int(resultado[0, 0])

            mot.motifPredictedLabel = MOTIF_LABELS[indice]

            real.append(MOTIF_LABELS.index(mot.motifLabel))
            pred.append(indice)

    real = np.array(real)
    pred = np.array(pred)

    # calcula los resultados
    aciertos = np.sum(real == pred)
    total = len(real)
    fallos = total - aciertos
    tasa = aciertos / total

    indices = list(range(len(MOTIF_LABELS)))

    cm = confusion_matrix(real, pred, labels=indices)

    report = classification_report(
        real, pred,
        labels=indices,
        target_names=MOTIF_LABELS,
        zero_division=0
    )

    mcc = matthews_corrcoef(real, pred)

    print('\n--- RESULTADOS kNN ---')
    print('Características:', modo)
    print('Valor de k:', k)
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
    with open('resultados_kNN_trabajo.txt', 'w',
              encoding='utf-8') as f:

        f.write('RESULTADOS kNN\n\n')
        f.write(f'Características: {modo}\n')
        f.write(f'Valor de k: {k}\n')
        f.write(f'Motivos de test: {total}\n')
        f.write(f'Aciertos: {aciertos}\n')
        f.write(f'Fallos: {fallos}\n')
        f.write(f'Tasa de aciertos: {tasa*100:.2f}%\n')
        f.write(f'MCC: {mcc:.4f}\n\n')
        f.write(report)
        f.write('\nMatriz de confusion:\n')
        f.write(str(cm))

    # guarda las cartas con los motivos predichos
    np.savez('testCards_kNN.npz', Cartas=cartas)

    # representa la matriz de confusion
    fig, ax = plt.subplots(figsize=(12, 10))

    display = ConfusionMatrixDisplay(
        cm, display_labels=MOTIF_LABELS)

    display.plot(ax=ax, cmap='Blues', values_format='d')

    plt.setp(ax.get_xticklabels(), rotation=90)

    ax.set_title(f'Matriz de confusion kNN (k={k})')
    ax.set_xlabel('Clase predicha')
    ax.set_ylabel('Clase real')
    ax.grid(False)

    plt.tight_layout()
    plt.savefig('matriz_kNN_trabajo.png', dpi=300)
    plt.show()


if __name__ == '__main__':
    main()
