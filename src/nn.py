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
        self._update_weights(grad_acc_previously_vector, lr)
        self._update_biases(grad_acc_previously_vector, lr)
        return self._return_grad_for_previous_layer(grad_acc_previously_vector)

    def _update_weights(self, grad_acc_previously_vector, lr):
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

        # 2. multiplica dz/dw pelo input (em cada gradiente da matriz)
        ''' 
        aqui o grad_acc_previously_vector entra em jogo
        grad_acc_previously_vector = [dL/da0(L) * dL/dz0, dL/da1(L) * dL/dz1, ... dL/da_k(L) * dL/dz_k]
        '''

        grad_acc_weights_matrix = np.array([])

        for grad_this_neuron in grad_weights_matrix:  # linhas da grad_weights_matrix
            grad_acc_weights_this_neuron = np.array([])

            # colunas de grad_acc_weights_this_neuron e de grad_acc_previously_vector
            for a_x, grad_prev in zip(grad_this_neuron, grad_acc_previously_vector):
                grad_acc_weights_this_neuron = np.append(grad_acc_weights_this_neuron, a_x * grad_prev)

            grad_acc_weights_matrix = np.append(grad_acc_weights_matrix, grad_acc_weights_this_neuron)
            # resultado: matriz com os gradientes acumulados de cada peso

        # 3. atualiza os pesos (w_i+1 = w_i - lr*(dL/dw))
        new_weights_matrix = np.array([])

        for w_n, grad_this_neuron in zip(self.weights_matrix, grad_acc_weights_matrix):
            new_weights_this_neuron = np.array([])

            for w_nx, grad_acc_nx in zip(w_n, grad_this_neuron):
                # calcula fórmula para cada peso do neurônio atual
                new_weights_this_neuron = np.append(new_weights_this_neuron, w_nx - lr*grad_acc_nx)

            new_weights_matrix = np.append(new_weights_matrix, new_weights_this_neuron)

        self.weights_matrix = new_weights_matrix  # atualiza a matriz de pesos

    def _update_biases(self, grad_acc_previously_vector, lr):
        # atualização de biases
        # 1. calcula dz/db:  [1, 1, ..., 1]
        # 2. multiplica dz/db pelo input: grad_bias_vector = grad_acc_previously_vector

        # 3. atualização todos os biases
        new_bias_vector = np.array([])
        for b_n, grad_b_n in zip(self.bias_vector, grad_acc_previously_vector):
            new_bias_vector = np.append(new_biases_vector, b_n - lr*grad_b_n)

        self.bias_vector = new_bias_vector

    def _return_grad_for_previous_layer(self, grad_acc_previously_vector):
        # 1. transpor a matriz de pesos da camada
        '''
        [w]ij ---T---> [w]ji

        i: neurônio atual
        j: saídas anteriores
        '''
        weights_matrix_transpose = np.transpose(self.weights_matrix)

        # 2. produto matricial entre matriz de pesos transposta e vetor de gradientes acumulados
        '''
        [w]ji * [d]i1 = [d]j1

        resultado: antigo vetor de gradientes ([d]i1) 
        se transforma em novo vetor de gradientes ([d]j1)
        com a quantidade de neurônios da camada anterior (j)
        ''' 
        grad_vector_for_previous_layer = np.dot(weights_matrix_transpose, grad_acc_previously_vector)

        # 3. retorna novo vetor de gradientes
        return grad_vector_for_previous_layer