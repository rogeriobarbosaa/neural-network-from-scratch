import numpy as np

class Layer:
    def __init__(self, input_size=1, output_size=1):
        self.input_size = input_size
        self.output_size = output_size

        '''
        n: amount of neurons of this layer (output_size)
        x: amount of inputs from previous layer (input_size)

        weights_matrix = w_nx [[w00, w01, ..., w0x], 
                               [w10, w11, ..., w1x],
                               ...
                               [w_n0, w_n1, ..., w_nx]]
        
        bias_vector = b_n [b1, b2, ..., b_n]
        '''

        self.weights_matrix = np.array([[np.random.rand() for _ in range(input_size)] for _ in range(output_size)])
        self.bias_vector = np.array([np.random.rand() for _ in range(output_size)])

    def forward(self, input_vector):
        self.input_vector = input_vector  # guarda para uso futuro

        output_vector = np.dot(self.weights_matrix, input_vector) + self.bias_vector
        return output_vector

    def backpropagation(self, grad_acc_previously_vector, lr):
        # atualização dos pesos
        grad_weights_matrix = np.array([])
        
        # 1. Derivada (dz/dw = a)
        for n in self.weights_matrix:                 # n: percorre linhas da matriz (n = [w_n0, w_n1, ..., w_nx])
            grad_weights_this_neuron = np.array([])   # linha atual (neurônio atual)

            for a_x in self.input_vector:  # x: percorre colunas das linhas (x = w_nx) | a_x: percorre input_vector
                grad_weights_this_neuron = np.append(grad_weights_this_neuron, a_x)

            grad_weights_matrix = np.append(grad_weights_matrix, grad_weights_this_neuron)
            '''
            resultado: matriz com os gradientes de cada peso
            grad_weights_matrix = [n0: [a0, a1, ..., a_x],
                                   n1: [a0, a1, ..., a_x],
                                   ... 
                                   nn: [a0, a1, ..., a_x]]
            '''