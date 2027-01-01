import numpy as np

class MeanSquaredError:
    def __init__():
        None

    def forward(self, a_j_vector, y_vector):
        # guarda para uso futuro
        self.a_j_vector, self.y_vector = a_j_vector, y_vector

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

        loss_value = np.mean(loss_vector)

        print('Loss:', loss_value)

        return loss_value

    def backpropagation(self):
        '''
        retorna vetor de gradientes dC/da_j
        com a mesma quantidade de neurônios da camada anterior
        '''
        grad_vector = np.array([])

        for a_j, y_i in zip(self.a_j_vector, self.y_vector):
            grad_vector = np.append(grad_vector, 2*(a_j - y_i))

        return grad_vector