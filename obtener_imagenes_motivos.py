
# obtener_imagenes_motivos.py
import numpy as np
from PIL import Image
import cv2
import os
from clases_cartas import Card, Motif

#las unicas lineas que modificamos
filecard = 'testCards.npz'
destino = './Motifs_test/'

carpetas = ['000', '002', '003', '004', '005', '006',
            '007', '008', '009', '00A', '00J', '00K',
            '00Q', 'corazones', 'picas', 'rombos',
            'treboles', 'variados']

etiquetas = {
    '0': '000',
    '2': '002',
    '3': '003',
    '4': '004',
    '5': '005',
    '6': '006',
    '7': '007',
    '8': '008',
    '9': '009',
    'A': '00A',
    'J': '00J',
    'K': '00K',
    'Q': '00Q',
    'Corazones': 'corazones',
    'Picas': 'picas',
    'Rombos': 'rombos',
    'Treboles': 'treboles',
    'Others': 'variados'
}

# crea las carpetas
os.makedirs('./Motifs_train/', exist_ok=True)
os.makedirs('./Motifs_test/', exist_ok=True)

for carpeta in carpetas:
    os.makedirs(destino + carpeta, exist_ok=True)

# carga las cartas
with np.load(filecard, allow_pickle=True) as datos:
    cards = datos['Cartas']

j = 1000
total = 0

for i in range(len(cards)):
    print('Carta:', i+1)

    for m in cards[i].motifs:

        if m.motifLabel not in etiquetas:
            continue

        # recorta el motivo
        cnt = m.contour
        x, y, w, h = cv2.boundingRect(cnt)

        img = cards[i].colorImage
        roi_color = img[y:y+h, x:x+w].copy()

        if roi_color.size == 0:
            continue

        img = cv2.cvtColor(roi_color, cv2.COLOR_BGR2RGB)

        label = etiquetas[m.motifLabel]

        # guarda el motivo y sus giros
        for giro in range(4):
            img_girada = np.rot90(img, giro)
            name = destino + label + '/' + label + '_' + str(j) + '.png'

            image = Image.fromarray(img_girada)
            image.save(name)

            j += 1
            total += 1

print('\nCartas procesadas:', len(cards))
print('Imágenes guardadas:', total)
print('Carpeta:', destino)
