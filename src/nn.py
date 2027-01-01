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
        new_weights_matrix = []
        
        for n, grad_n in zip(self.weights_matrix, grad_acc_previously_vector):
            # n: percorre linhas da matriz (n = [w_n0, w_n1, ..., w_nx])
            # grad_n: percorre linhas do vetor gradiente recebido (grad_n: [dL/da * da/dz])

            new_weights_this_neuron = []   # linha atual (neurônio atual)

            for w_nx, a_x in zip(self.weights_matrix, self.input_vector):
                # w_nx: percorre colunas das linhas (colunas dos neurônios)
                # a_x: percorre input_vector

                # 1. Derivada (dz/dw = a)
                # 2. multiplica dz/dw pelo input (em cada gradiente da matriz): a_x * grad_n
                # 3. atualiza os pesos (w_i+1 = w_i - lr*(dL/dw))
                new_weights_this_neuron.append(w_nx - lr*(a_x * grad_n))

            new_weights_matrix.append(new_weights_this_neuron)
            
        self.weights_matrix = np.array(new_weights_matrix)

        '''
        grad_acc_previously_vector = [dL/da0(L) * dL/dz0, dL/da1(L) * dL/dz1, ... dL/da_k(L) * dL/dz_k]

        n: neurônio atual
        x: saídas anteriores

        resultado (passo 1): matriz com os gradientes de cada peso
        new_weights_matrix = [n0: [a0, a1, ..., a_x],
                                n1: [a0, a1, ..., a_x],
                                ... 
                                nn: [a0, a1, ..., a_x]]

        resultado (passo 2): matriz com os gradientes de cada peso (acumulados com o vetor gradiente recebido)
        new_weights_matrix = [n0: [a0 * grad_0, a1 * grad_0, ..., a_x * grad_0],
                                n1: [a0 * grad_1, a1 * grad_1, ..., a_x * grad_1],
                                ... 
                                nn: [a0 * grad_n, a1 * grad_n, ..., a_x * grad_n]]
        
        resultado (passo 3): matriz com os pesos atualizados
        new_weights_matrix = [n0: [w00 - lr*(a0 * grad_0), w01 - lr*(a1 * grad_0), ..., w0x - lr*(a_x * grad_0)],
                                n1: [w10 - lr*(a0 * grad_1), w11 - lr*(a1 * grad_1), ..., w1x - lr*(a_x * grad_1)],
                                ... 
                                nn: [wn0 - lr*(a0 * grad_n), wn1 - lr*(a1 * grad_n), ..., w_nx - lr*(a_x * grad_n)]]  
        '''

    def _update_biases(self, grad_acc_previously_vector, lr):
        # atualização de biases
        # 1. calcula dz/db:  [1, 1, ..., 1]
        # 2. multiplica dz/db pelo input: grad_bias_vector = grad_acc_previously_vector

        # 3. atualização todos os biases
        new_bias_vector = np.array([])
        for b_n, grad_b_n in zip(self.bias_vector, grad_acc_previously_vector):
            new_bias_vector = np.append(new_bias_vector, b_n - lr*grad_b_n)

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