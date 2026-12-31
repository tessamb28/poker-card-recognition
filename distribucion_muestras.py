import numpy as np
import matplotlib.pyplot as plt
from clases_cartas import Card, Motif

labels = ['0', '2', '3', '4', '5', '6', '7',
          '8', '9', 'A', 'J', 'Q', 'K',
          'Rombos', 'Picas', 'Corazones',
          'Treboles', 'Others']


def contar_motivos(archivo):

    with np.load(archivo, allow_pickle=True) as datos:
        cartas = datos['Cartas']

    cantidades = np.zeros(len(labels), dtype=int)

    # cuenta los motivos de cada clase
    for carta in cartas:
        for motivo in carta.motifs:
            if motivo.motifLabel in labels:
                indice = labels.index(motivo.motifLabel)
                cantidades[indice] += 1

    return cantidades


train = contar_motivos('trainCards.npz')
test = contar_motivos('testCards.npz')

# muestra el numero de muestras
print('Clase\t\tTraining\tTest')

for i in range(len(labels)):
    print(f'{labels[i]:12}\t{train[i]}\t\t{test[i]}')

print('\nTotal training:', sum(train))
print('Total test:', sum(test))

# representa la distribucion de las clases
x = np.arange(len(labels))
ancho = 0.4

plt.figure(figsize=(12, 6))

plt.bar(x - ancho/2, train, ancho, label='Training')
plt.bar(x + ancho/2, test, ancho, label='Test')

plt.xticks(x, labels, rotation=45)
plt.xlabel('Clase real')
plt.ylabel('Numero de motivos')
plt.title('Distribucion de motivos por clase')
plt.legend()
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('distribucion_muestras.png', dpi=300)
plt.show()
