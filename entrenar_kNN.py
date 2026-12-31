
import cv2
import numpy as np
from clases_cartas import Card, Motif
from sklearn.model_selection import GroupKFold

MOTIF_LABELS = (
    'Rombos', 'Picas', 'Corazones', 'Treboles',
    '0', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'J', 'Q', 'K', 'Others'
)

VALORES_K = [1, 3, 5, 7]

MODOS = (
    'Original',
    'Forma y color',
    'Forma, color y Hu'
)


# obtiene las características de cada motivo
def obtener_caracteristicas(mot, modo):

    if modo == 'Original':
        return mot.features

    cnt = mot.contour
    area = cv2.contourArea(cnt)
    perimetro = cv2.arcLength(cnt, True)

    circularidad = 4 * np.pi * area / max(perimetro**2, 1e-10)

    hull = cv2.convexHull(cnt)
    area_hull = cv2.contourArea(hull)
    solidez = area / max(area_hull, 1e-10)

    rect = cv2.minAreaRect(cnt)
    w, h = rect[1]

    aspecto = min(w, h) / max(w, h, 1e-10)
    ocupacion = area / max(w*h, 1e-10)

    perimetro_hull = cv2.arcLength(hull, True)
    convexidad = perimetro_hull / max(perimetro, 1e-10)

    b, g, r = mot.meanColor
    rojo = (r - b) / max(r + g + b, 1e-10)

    features = [
        circularidad, solidez, aspecto,
        ocupacion, convexidad, rojo
    ]

    if modo == 'Forma, color y Hu':

        hu = cv2.HuMoments(cv2.moments(cnt)).flatten()

        for valor in hu[:4]:
            features.append(
                -np.log10(max(abs(valor), 1e-15))
            )

    return features


# obtiene las muestras y las etiquetas
def obtener_datos(cartas, modo):

    samples = []
    responses = []
    grupos = []

    for i, carta in enumerate(cartas):

        for mot in carta.motifs:

            if mot.motifLabel not in MOTIF_LABELS:
                continue

            samples.append(
                obtener_caracteristicas(mot, modo))

            responses.append(
                MOTIF_LABELS.index(mot.motifLabel))

            grupos.append(i)

    return (np.asarray(samples, dtype=np.float64),
            np.asarray(responses, dtype=np.int32),
            np.asarray(grupos))


# normaliza las características entre 0 y 1
def normalizar(samples, minimo, rango):

    return np.clip(
        (samples - minimo) / rango, 0, 1
    ).astype(np.float32)


# entrena el clasificador
def entrenar(samples, responses, k):

    minimo = np.min(samples, axis=0)
    rango = np.max(samples, axis=0) - minimo

    rango[rango == 0] = 1

    samples = normalizar(samples, minimo, rango)

    modelo = cv2.ml.KNearest_create()
    modelo.setDefaultK(k)

    modelo.train(samples, cv2.ml.ROW_SAMPLE,
                 responses.reshape(-1, 1))

    return modelo, minimo, rango


def main():

    with np.load('trainCards.npz', allow_pickle=True) as datos:
        cartas = datos['Cartas']

    mejor_tasa = -1
    mejor_k = 1
    mejor_modo = 'Original'

    experimentos = []

    validacion = GroupKFold(n_splits=5)

    print('--- EXPERIMENTOS kNN ---')

    # prueba distintas características y valores de k
    for modo in MODOS:

        samples, responses, grupos = obtener_datos(
            cartas, modo)

        for k in VALORES_K:

            aciertos = 0
            total = 0

            for ind_train, ind_val in validacion.split(
                    samples, responses, grupos):

                modelo, minimo, rango = entrenar(
                    samples[ind_train],
                    responses[ind_train], k)

                val = normalizar(
                    samples[ind_val], minimo, rango)

                _, pred, _, _ = modelo.findNearest(val, k)

                pred = pred.flatten().astype(np.int32)

                aciertos += np.sum(
                    pred == responses[ind_val])

                total += len(ind_val)

            tasa = aciertos / total

            linea = f'{modo} | k = {k} | {tasa*100:.2f}%'
            print(linea)
            experimentos.append(linea)

            if tasa > mejor_tasa:
                mejor_tasa = tasa
                mejor_k = k
                mejor_modo = modo

    # entrena el modelo definitivo
    samples, responses, _ = obtener_datos(
        cartas, mejor_modo)

    modelo, minimo, rango = entrenar(
        samples, responses, mejor_k)

    # guarda el modelo y los datos de normalización
    modelo.save('kNN.xml')

    np.savez('parametros_kNN.npz',
             minimo=minimo,
             rango=rango,
             k=mejor_k,
             modo=mejor_modo)

    print('\n--- MEJOR MODELO kNN ---')
    print('Muestras de entrenamiento:', len(samples))
    print('Características:', mejor_modo)
    print('Número de características:', samples.shape[1])
    print('Valor de k:', mejor_k)
    print(f'Aciertos en validación: {mejor_tasa*100:.2f}%')
    print('Modelo guardado en kNN.xml')

    with open('entrenamiento_kNN.txt', 'w',
              encoding='utf-8') as f:

        f.write('\n'.join(experimentos))
        f.write(f'\n\nCaracterísticas: {mejor_modo}')
        f.write(f'\nValor de k: {mejor_k}')
        f.write(f'\nValidación: {mejor_tasa*100:.2f}%')


if __name__ == '__main__':
    main()
