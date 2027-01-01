import numpy as np

class Sigmoid:
    def __init__(self):
        None
    
    def forward(self, z_j_vector):
        # guarda para uso futuro
        self.z_j_vector = z_j_vector

        '''
        1. itera sobre o z_j_vector recebido
            1.1. pega o valor atual e joga na sigmoide (1 / (1 + np.e**(-z_j))
            1.2. adiciona o valor em outro vetor, na posição correspondente
        2. retorna o vetor com as sigmoides calculadas: [a1, a2, ..., a_j]
        '''
        a_j_vector = np.array([])
        
        for z_j in z_j_vector:
            a_j_vector = np.append(a_j_vector, 1 / (1 + np.e**(-z_j)))

        return a_j_vector

    def backpropagation(self, grad_acc_previously_vector):
        # retorna vetor de gradientes dL/dz = dL/da * da/dz
        grad_vector = np.array([])

        for z_j, grad_n in zip(self.z_j_vector, grad_acc_previously_vector):
            grad_vector = np.append(grad_vector, grad_n * z_j * (1 - z_j))

        return grad_vector