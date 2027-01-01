import numpy as np

class Sigmoid:
    def forward(self, z_j_vector):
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