import numpy as np
from clases_cartas import Card, Motif

archivo = 'trainCards.npz'

with np.load(archivo, allow_pickle=True) as datos:
    cartas = datos['Cartas']

# corrige las figuras que no se detectaron
for carta in cartas:
    if carta.cardId == 33:
        carta.realFigure = '9'
        print('Carta 33 corregida: 9 de corazones')

    elif carta.cardId == 37:
        carta.realFigure = '6'
        print('Carta 37 corregida: 6 de corazones')

# guarda las cartas corregidas
np.savez(archivo, Cartas=cartas)

print('Etiquetas corregidas correctamente')