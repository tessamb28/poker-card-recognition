
import numpy as np
from collections import Counter
from clases_cartas import Card, Motif

PALOS = ('Rombos', 'Picas', 'Corazones', 'Treboles')

FIGURAS = ('0', '2', '3', '4', '5', '6', '7',
           '8', '9', 'A', 'J', 'Q', 'K')


# cuenta los simbolos grandes del palo
def contar_simbolos(carta, palo):

    areas = []

    for mot in carta.motifs:

        if mot.motifPredictedLabel == palo:
            areas.append(mot.area)

    if not areas:
        return 0

    area_maxima = max(areas)

    # descarta los simbolos pequeños de las esquinas
    total = sum(a >= 0.5 * area_maxima for a in areas)

    return total


# obtiene el palo y la figura de la carta
def reconocer_carta(carta):

    palos = []
    figuras = []

    for mot in carta.motifs:

        etiqueta = mot.motifPredictedLabel

        if etiqueta in PALOS:
            palos.append(etiqueta)

        elif etiqueta in FIGURAS:
            figuras.append(etiqueta)

    palo = 'i'
    figura = 'iii'

    if palos:
        palo = Counter(palos).most_common(1)[0][0]

    if figuras:
        figura = Counter(figuras).most_common(1)[0][0]

    num_simbolos = contar_simbolos(carta, palo)

    # distingue entre el 6 y el 9
    if figura in ('6', '9'):

        if num_simbolos in (6, 9):
            figura = str(num_simbolos)

    # guarda la prediccion de la carta
    carta.predictedSuit = palo
    carta.predictedFigure = figura

    return palo, figura


# evalua el reconocimiento de cartas completas
def evaluar(nombre):

    archivo = f'testCards_{nombre}.npz'

    with np.load(archivo, allow_pickle=True) as datos:
        cartas = datos['Cartas']

    aciertos_palo = 0
    aciertos_figura = 0
    aciertos_carta = 0

    errores = []

    for carta in cartas:

        palo, figura = reconocer_carta(carta)

        palo_correcto = palo == carta.realSuit
        figura_correcta = figura == carta.realFigure

        if palo_correcto:
            aciertos_palo += 1

        if figura_correcta:
            aciertos_figura += 1

        if palo_correcto and figura_correcta:
            aciertos_carta += 1

        else:
            errores.append(
                f'Carta {carta.cardId} | '
                f'Real: {carta.realFigure} de {carta.realSuit} | '
                f'Prediccion: {figura} de {palo}'
            )

    total = len(cartas)

    resultado = (
        f'\n--- RESULTADOS {nombre} ---\n'
        f'Cartas de test: {total}\n'
        f'Palos correctos: {aciertos_palo}\n'
        f'Figuras correctas: {aciertos_figura}\n'
        f'Cartas correctas: {aciertos_carta}\n'
        f'Cartas incorrectas: {total - aciertos_carta}\n'
        f'Aciertos en palos: {100*aciertos_palo/total:.2f}%\n'
        f'Aciertos en figuras: {100*aciertos_figura/total:.2f}%\n'
        f'Aciertos globales: {100*aciertos_carta/total:.2f}%\n'
    )

    print(resultado)

    resultado += '\nCartas incorrectas:\n'
    resultado += '\n'.join(errores)

    return resultado


def main():

    modelos = ['kNN', 'SVM', 'CNN', 'VGG16']

    with open('resultados_cartas.txt', 'w',
              encoding='utf-8') as f:

        for modelo in modelos:
            resultado = evaluar(modelo)
            f.write(resultado + '\n')


if __name__ == '__main__':
    main()
