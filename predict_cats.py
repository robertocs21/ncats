import numpy as np
import matplotlib.pyplot as plt

np.random.seed(12)

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def he_init(shape):
    fan_in = shape[0]
    std = np.sqrt(2.0 / fan_in)
    return np.random.randn(*shape) * std

# Neural Network implementation
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.001):
        self.w1 = he_init((input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = he_init((hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))
        self.learning_rate = learning_rate

    def forward(self, x):
        self.z1 = np.dot(x, self.w1) + self.b1
        self.a1 = relu(self.z1)
        self.z2 = np.dot(self.a1, self.w2) + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def predict(self, x):
        return self.forward(x)

# Load and preprocess the test data
test_data_flattened = np.loadtxt('dataset/test/test_images.csv', delimiter=',')
test_labels = np.loadtxt('dataset/test/test_labels.csv', delimiter=',')

# Normalize the data
test_data = test_data_flattened / 255.0

# Define the neural network parameters (same as training)
input_size = test_data.shape[1]
hidden_size = 128
output_size = 1

# Create the neural network (this will have random weights since we're not loading trained weights)
# Note: In a real scenario, you would load the trained weights here
nn = NeuralNetwork(input_size, hidden_size, output_size, learning_rate=0.001)

# Make predictions
predictions = nn.predict(test_data)
predicted_labels = (predictions > 0.5).astype(int).flatten()

# Reshape test data to images
test_data_img = test_data.reshape(50, 64, 64, 3)

# Save only the images predicted as cats (label = 1) to predict/cat directory
cat_count = 0
for index in range(len(predicted_labels)):
    if predicted_labels[index] == 1:
        cat_count += 1
        plt.imsave(f"predict/cat/cat_{cat_count}.png", test_data_img[index])

print(f"Total images predicted as cats: {cat_count}/{len(predicted_labels)}")
print(f"Images saved to predict/cat/ directory")

# Also show accuracy against true labels
accuracy = np.mean(predicted_labels == test_labels)
print(f"Prediction accuracy: {accuracy * 100:.2f}%")
