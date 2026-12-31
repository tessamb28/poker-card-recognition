
import cv2
import numpy as np
from clases_cartas import Card, Motif
from sklearn.model_selection import GroupKFold
from entrenar_kNN import obtener_datos, normalizar, MODOS

VALORES_C = [0.1, 1, 10, 100]
VALORES_GAMMA = [0.1, 1, 10]


# crea y entrena el modelo svm
def entrenar(samples, responses, c, gamma):

    minimo = np.min(samples, axis=0)
    rango = np.max(samples, axis=0) - minimo
    rango[rango == 0] = 1

    samples = normalizar(samples, minimo, rango)

    modelo = cv2.ml.SVM_create()

    modelo.setType(cv2.ml.SVM_C_SVC)
    modelo.setKernel(cv2.ml.SVM_RBF)
    modelo.setC(c)
    modelo.setGamma(gamma)

    modelo.train(samples, cv2.ml.ROW_SAMPLE,
                 responses.reshape(-1, 1))

    return modelo, minimo, rango


def main():

    with np.load('trainCards.npz', allow_pickle=True) as datos:
        cartas = datos['Cartas']

    mejor_tasa = -1
    mejor_c = 1
    mejor_gamma = 1
    mejor_modo = 'Original'

    experimentos = []

    validacion = GroupKFold(n_splits=5)

    print('--- EXPERIMENTOS SVM ---')

    # prueba distintas caracteristicas y parametros
    for modo in MODOS:

        samples, responses, grupos = obtener_datos(
            cartas, modo)

        for c in VALORES_C:

            for gamma in VALORES_GAMMA:

                aciertos = 0
                total = 0

                for ind_train, ind_val in validacion.split(
                        samples, responses, grupos):

                    modelo, minimo, rango = entrenar(
                        samples[ind_train],
                        responses[ind_train],
                        c, gamma)

                    val = normalizar(
                        samples[ind_val], minimo, rango)

                    _, pred = modelo.predict(val)

                    pred = pred.flatten().astype(np.int32)

                    aciertos += np.sum(
                        pred == responses[ind_val])

                    total += len(ind_val)

                tasa = aciertos / total

                linea = (
                    f'{modo} | C = {c} | '
                    f'Gamma = {gamma} | {tasa*100:.2f}%'
                )

                print(linea)
                experimentos.append(linea)

                if tasa > mejor_tasa:

                    mejor_tasa = tasa
                    mejor_c = c
                    mejor_gamma = gamma
                    mejor_modo = modo

    # entrena el modelo definitivo
    samples, responses, _ = obtener_datos(
        cartas, mejor_modo)

    modelo, minimo, rango = entrenar(
        samples, responses, mejor_c, mejor_gamma)

    # guarda el modelo y sus parametros
    modelo.save('SVM.xml')

    np.savez('parametros_SVM.npz',
             minimo=minimo,
             rango=rango,
             c=mejor_c,
             gamma=mejor_gamma,
             modo=mejor_modo)

    print('\n--- MEJOR MODELO SVM ---')
    print('Muestras de entrenamiento:', len(samples))
    print('Características:', mejor_modo)
    print('Número de características:', samples.shape[1])
    print('Valor de C:', mejor_c)
    print('Valor de gamma:', mejor_gamma)
    print(f'Aciertos en validación: {mejor_tasa*100:.2f}%')
    print('Modelo guardado en SVM.xml')

    # guarda los resultados de los experimentos
    with open('entrenamiento_SVM.txt', 'w',
              encoding='utf-8') as f:

        f.write('\n'.join(experimentos))
        f.write(f'\n\nCaracterísticas: {mejor_modo}')
        f.write(f'\nValor de C: {mejor_c}')
        f.write(f'\nValor de gamma: {mejor_gamma}')
        f.write(f'\nValidación: {mejor_tasa*100:.2f}%')


if __name__ == '__main__':
    main()
