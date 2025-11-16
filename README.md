# 🧠 Neural Network – Complete Explanation & Architecture

A beginner-friendly, fully documented guide to understanding and implementing a **Feedforward Neural Network (FNN)** from scratch.

This README explains:

* What a neural network is
* How forward & backward propagation work
* Architecture diagram
* Mathematics (simple)
* Python implementation
* Training loop
* How to extend the model

---

# 📘 Table of Contents

1. [Introduction](#introduction)
2. [What is a Neural Network?](#what-is-a-neural-network)
3. [Architecture Diagram](#architecture-diagram)
4. [How It Works](#how-it-works)

   * [Forward Pass](#forward-pass)
   * [Loss Function](#loss-function)
   * [Backpropagation](#backpropagation)
5. [Activation Functions](#activation-functions)
6. [Complete Neural Network Code (From Scratch)](#complete-code)
7. [Training Loop](#training-loop)
8. [Extend This Project](#extend-this-project)
9. [License](#license)

---

# 📖 Introduction

Neural Networks are mathematical models designed to **learn patterns** from data.

They form the foundation of **deep learning**, powering:

* Image recognition
* Trading algorithms
* NLP (ChatGPT, BERT)
* Recommendation systems
* Autonomous systems

This guide teaches you EXACTLY how they work internally — **step by step**.

---

# 🧠 What Is a Neural Network?

A **Neural Network (NN)** is a function that learns a mapping:

```
Input  →  Function (Neural Network) → Output
```

It consists of:

* **Layers** (input, hidden, output)
* **Weights (W)** — learned importance values
* **Biases (b)** — adjustments
* **Activation functions** — non-linear transformations

Each neuron performs:

```
Z = W · X + b
A = Activation(Z)
```

---

# 🏗 Architecture Diagram

```
A Full Neural Network: Example Architecture
(Input → Dense128 → Dense64 → Softmax Output)
```

> *(The diagram generated above represents this architecture.)*

### **Layers**

| Layer          | Type             | Neurons       | Activation |
| -------------- | ---------------- | ------------- | ---------- |
| Input          | Raw input vector | 784 (example) | —          |
| Hidden Layer 1 | Dense            | 128           | ReLU       |
| Hidden Layer 2 | Dense            | 64            | ReLU       |
| Output Layer   | Dense            | 10            | Softmax    |

---

# ⚙ How It Works

## 🔵 Forward Pass

The NN predicts output using:

```
Z1 = XW1 + b1
A1 = ReLU(Z1)

Z2 = A1W2 + b2
A2 = ReLU(Z2)

Z3 = A2W3 + b3
Output = Softmax(Z3)
```

---

## 🎯 Loss Function

For classification, use **Cross Entropy Loss**:

```
Loss = - Σ (true_label * log(predicted_probability))
```

---

## 🔙 Backpropagation

Backprop computes gradients:

```
dLoss/dW
```

And updates weights:

```
W_new = W_old - learning_rate * gradient
```

This is how the network **learns**.

---

# ⚡ Activation Functions

### **ReLU**

```
ReLU(x) = max(0, x)
```

### **Softmax**

Used for classification:

```
softmax(xi) = exp(xi) / Σ exp(xj)
```

---

# 🧩 Complete Code (From Scratch)

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

# Initialize weights
W1 = np.random.randn(784, 128) * 0.01
b1 = np.zeros((1, 128))

W2 = np.random.randn(128, 64) * 0.01
b2 = np.zeros((1, 64))

W3 = np.random.randn(64, 10) * 0.01
b3 = np.zeros((1, 10))

# Softmax function
def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)
```

---

# 🔁 Training Loop

```python
learning_rate = 0.01

for epoch in range(1000):

    # ----- Forward Pass -----
    Z1 = X.dot(W1) + b1
    A1 = relu(Z1)

    Z2 = A1.dot(W2) + b2
    A2 = relu(Z2)

    Z3 = A2.dot(W3) + b3
    A3 = softmax(Z3)

    # ----- Compute Loss -----
    loss = -np.mean(np.sum(y * np.log(A3 + 1e-8), axis=1))

    # ----- Backprop -----
    dZ3 = A3 - y
    dW3 = A2.T.dot(dZ3) / len(X)
    db3 = np.sum(dZ3, axis=0, keepdims=True) / len(X)

    dA2 = dZ3.dot(W3.T)
    dZ2 = dA2 * relu_derivative(Z2)
    dW2 = A1.T.dot(dZ2) / len(X)
    db2 = np.sum(dZ2, axis=0, keepdims=True) / len(X)

    dA1 = dZ2.dot(W2.T)
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = X.T.dot(dZ1) / len(X)
    db1 = np.sum(dZ1, axis=0, keepdims=True) / len(X)

    # ----- Update Weights -----
    W3 -= learning_rate * dW3
    b3 -= learning_rate * db3

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch % 100 == 0:
        print(f"Epoch {epoch}  Loss: {loss}")
```

---

# 🚀 Extend This Project

You can enhance the neural network by adding:

### ✔ Dropout

### ✔ Batch Normalization

### ✔ Learning Rate Scheduler

### ✔ More Hidden Layers

### ✔ CNN layers for image classification

### ✔ Save / Load weights

---

# 📄 License

This project is free to use and modify.

Just tell me!
