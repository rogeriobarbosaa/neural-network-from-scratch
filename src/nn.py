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
        output_vector = np.dot(self.weights_matrix, input_vector) + self.bias_vector
        return output_vector