import numpy as np
import cv2
import matplotlib.pyplot as plt
from clases_cartas import Card, Motif

with np.load('trainCards.npz', allow_pickle=True) as datos:
    cartas = datos['Cartas']

# muestra las cartas con etiquetas incompletas
for carta in cartas:
    if carta.realSuit not in Card.SUITS or \
       carta.realFigure not in Card.FIGURES:

        imagen = cv2.cvtColor(carta.colorImage, cv2.COLOR_BGR2RGB)

        plt.figure()
        plt.imshow(imagen)
        plt.title(f'Carta {carta.cardId} - {carta.realSuit}')
        plt.axis('off')

plt.show()