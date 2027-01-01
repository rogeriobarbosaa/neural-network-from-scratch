import numpy as np

class MeanSquaredError:
    def forward(a_j_vector, y_vector):
        '''
        1. itera sobre os vetores
            1.1. tira a diferença entre a_j e y_i
            1.2. calcula o quadrado da diferença (**2)
            1.3. adiciona em outro vetor
        2. tira a média dos valores
        3. retorna o valor
        '''

        loss_vector = np.array([])

        for a_j, y_i in zip(a_j_vector, y_vector):
            loss_vector = np.append(loss_vector, (a_j - y_i)**2)

        return np.mean(loss_vector)