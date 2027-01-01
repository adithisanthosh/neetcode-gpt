import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        x, W1, b1 = np.array(x), np.array(W1), np.array(b1)
        W2, b2, y_true = np.array(W2), np.array(b2), np.array(y_true)

        
        z1 = W1 @ x + b1
        h = np.maximum(0, z1)                  
        predictions = W2 @ h + b2
        loss = np.mean((predictions - y_true) ** 2)

        
        d_pred = 2 * (predictions - y_true) / len(y_true)
        dW2 = np.outer(d_pred, h)
        db2 = d_pred
        dh = W2.T @ d_pred
        dz1 = dh * (z1 > 0)                    
        dW1 = np.outer(dz1, x)
        db1 = dz1
        
        return {
        'loss': round(float(loss), 4),
        'dW1': np.round(dW1, 4).tolist(),
        'db1': np.round(db1, 4).tolist(),
        'dW2': np.round(dW2, 4).tolist(),
        'db2': np.round(db2, 4).tolist(),
        }
  
