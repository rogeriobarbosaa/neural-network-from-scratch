import numpy as np

def mse(a_j_vector, y_vector):
    loss_vector = np.array([])

    for a_j, y_i in zip(a_j_vector, y_vector):
        loss_vector = np.append(loss_vector, (a_j - y_i)**2)

    return np.mean(loss_vector)