import numpy as np

class Perceptron:
    """Clasificador Perceptrón Simple para clasificación binaria."""
    
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None
    
    def fit(self, X, y):
        """Entrena el modelo ajustando pesos y sesgo."""
        # Inicializa parámetros en cero
        self.weights = np.zeros(X.shape[1])
        self.bias = 0
        
        for epoch in range(self.epochs):
            for i in range(len(X)):
                # Suma ponderada: z = (x1*w1 + x2*w2 + ...) + b
                z = np.dot(X[i], self.weights) + self.bias
                
                # Función de activación (escalón -1 o 1)
                y_pred = 1 if z >= 0 else -1
                
                # Cálculo del error
                error = y[i] - y_pred
                
                # Actualización de pesos y sesgo si hay error
                self.weights += self.learning_rate * error * X[i]
                self.bias += self.learning_rate * error
    
    def predict(self, X):
        """Predice las etiquetas (-1 o 1) para los datos de entrada X."""
        z = np.dot(X, self.weights) + self.bias
        return np.where(z >= 0, 1, -1)

# --- Ejemplo de uso (Compuerta AND) ---
if __name__ == "__main__":
    X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([-1, -1, -1, 1])

    # Entrenar
    perceptron = Perceptron(learning_rate=0.1, epochs=10)
    perceptron.fit(X_train, y_train)

    # Predecir
    predictions = perceptron.predict(X_train)
    print("Predicciones:", predictions)
    