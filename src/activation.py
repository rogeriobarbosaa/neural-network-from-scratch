import numpy as np

def sigmoid_layer(z_j_vector):
    a_j_vector = np.array([])
    
    for z_j in z_j_vector:
        a_j_vector = np.append(a_j_vector, 1 / (1 + np.e**(-z_j)))

    return a_j_vector