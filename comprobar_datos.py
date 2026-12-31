import numpy as np
from clases_cartas import Card, Motif

for archivo in ['trainCards.npz', 'testCards.npz']:

    with np.load(archivo, allow_pickle=True) as datos:
        cartas = datos['Cartas']

    print('\n---', archivo, '---')
    print('Total de cartas:', len(cartas))

    motivos = 0
    pendientes = 0
    incompletas = 0

    for carta in cartas:
        motivos += len(carta.motifs)

        for motivo in carta.motifs:
            if motivo.motifLabel == 'i':
                pendientes += 1

        # comprueba el palo y la figura real
        if carta.realSuit not in Card.SUITS or \
           carta.realFigure not in Card.FIGURES:

            incompletas += 1

            print('Carta:', carta.cardId,
                  '| Palo:', carta.realSuit,
                  '| Figura:', carta.realFigure)

    print('Total de motivos:', motivos)
    print('Motivos sin etiquetar:', pendientes)
    print('Cartas con etiquetas incompletas:', incompletas)
    print('Cartas completas:', len(cartas) - incompletas)