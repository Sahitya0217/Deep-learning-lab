
# ============================================================
# Deep Learning Lab
# Name : SAHITYA KOVURU
# ============================================================

# ============================================================
# EXPERIMENT 1
# Perceptron Learning Algorithm for AND Gate
# Name : SAHITYA KOVURU
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1])

def train_perceptron(X,y,lr=0.1,epochs=10):
    weights=np.zeros(X.shape[1])
    bias=0
    for epoch in range(epochs):
        for i in range(len(X)):
            linear_output=np.dot(X[i],weights)+bias
            y_pred=1 if linear_output>=0 else 0
            update=lr*(y[i]-y_pred)
            weights+=update*X[i]
            bias+=update
    return weights,bias

weights,bias=train_perceptron(X,y)

print("Experiment 1")
print("Final Weights:",weights)
print("Final Bias:",bias)

for sample in X:
    output=np.dot(sample,weights)+bias
    prediction=1 if output>=0 else 0
    print(sample,"->",prediction)

plot_weights=np.array([0.2,0.1])
plot_bias=-0.2

for i in range(len(X)):
    if y[i]==0:
        plt.scatter(X[i,0],X[i,1],color='blue',marker='o',s=100,label='Class 0' if i==0 else "")
    else:
        plt.scatter(X[i,0],X[i,1],color='red',marker='^',s=120,label='Class 1')

x1=np.linspace(-0.2,1.2,100)
x2=-(plot_weights[0]*x1+plot_bias)/plot_weights[1]
plt.plot(x1,x2,'k-',label='Decision Boundary')
plt.title("Perceptron Decision Boundary (AND Gate)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.grid(True)
plt.legend()
plt.show()

# ============================================================
# EXPERIMENT 2
# Multi Layer Perceptron for XOR Gate
# Name : SAHITYA KOVURU
# ============================================================

import tensorflow as tf
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

X=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=float)
y=np.array([0,1,1,0])

experiments=[("sigmoid",0.01),("sigmoid",0.1),("relu",0.01),("relu",0.1)]
results=[]

for activation,lr in experiments:
    model=tf.keras.Sequential([
        tf.keras.layers.Dense(4,input_shape=(2,),activation=activation),
        tf.keras.layers.Dense(1,activation='sigmoid')
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    history=model.fit(X,y,epochs=100,verbose=0)
    results.append([activation,lr,
                    history.history['loss'][-1],
                    history.history['accuracy'][-1]])

print("\nExperiment 2")
for r in results:
    print(r)

pred=model.predict(X,verbose=0)
pred=(pred>0.5).astype(int)

print("Accuracy :",accuracy_score(y,pred))
print("Precision:",precision_score(y,pred))
print("Recall   :",recall_score(y,pred))
print("F1 Score :",f1_score(y,pred))

# ============================================================
# EXPERIMENT 3
# Artificial Neural Network for Iris Classification
# Name : SAHITYA KOVURU
# ============================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris=load_iris()
X=iris.data
y=iris.target

scaler=StandardScaler()
X=scaler.fit_transform(X)

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42)

learning_rates=[0.001,0.01]
hidden_units=[8,16]
dropouts=[0.0,0.2]

trial=1

for lr in learning_rates:
    for hidden in hidden_units:
        for dropout in dropouts:
            model=tf.keras.Sequential([
                tf.keras.layers.Dense(hidden,activation='relu'),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(3,activation='softmax')
            ])

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'])

            history=model.fit(
                X_train,y_train,
                epochs=50,
                verbose=0,
                validation_data=(X_test,y_test))

            print("\nTrial",trial)
            print("Learning Rate:",lr)
            print("Hidden Units:",hidden)
            print("Dropout:",dropout)
            print("Training Loss:",history.history['loss'][-1])
            print("Validation Accuracy:",history.history['val_accuracy'][-1])
            trial+=1

pred=model.predict(X_test,verbose=0)
pred=np.argmax(pred,axis=1)

print("Accuracy :",accuracy_score(y_test,pred))
print("Precision:",precision_score(y_test,pred,average='weighted'))
print("Recall   :",recall_score(y_test,pred,average='weighted'))
print("F1 Score :",f1_score(y_test,pred,average='weighted'))

# ============================================================
# EXPERIMENT 4
# Deep Neural Network for MNIST Classification
# Name : SAHITYA KOVURU
# ============================================================

from tensorflow.keras import layers,models
from sklearn.metrics import confusion_matrix

(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()

x_train=x_train/255.0
x_test=x_test/255.0

model=models.Sequential([
    layers.Flatten(input_shape=(28,28)),
    layers.Dense(128,activation='relu'),
    layers.Dense(64,activation='relu'),
    layers.Dense(10,activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

history=model.fit(
    x_train,y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2)

loss,accuracy=model.evaluate(x_test,y_test)
print("Test Accuracy:",accuracy)

pred=model.predict(x_test,verbose=0)
pred=np.argmax(pred,axis=1)

cm=confusion_matrix(y_test,pred)

plt.figure(figsize=(8,8))
plt.imshow(cm,cmap='Blues')
plt.colorbar()
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

print("Accuracy :",accuracy_score(y_test,pred))
print("Precision:",precision_score(y_test,pred,average='weighted'))
print("Recall   :",recall_score(y_test,pred,average='weighted'))
print("F1 Score :",f1_score(y_test,pred,average='weighted'))

predictions=model.predict(x_test,verbose=0)
predicted_labels=np.argmax(predictions,axis=1)

misclassified=np.where(predicted_labels!=y_test)[0]

print("Total Misclassified Images:",len(misclassified))

for i in range(3):
    idx=misclassified[i]
    plt.figure(figsize=(2,2))
    plt.imshow(x_test[idx],cmap='gray')
    plt.title(f"Image ID: {idx}\nTrue: {y_test[idx]} Predicted: {predicted_labels[idx]}")
    plt.axis('off')
    plt.show()

    print("Image ID:",idx)
    print("True Label:",y_test[idx])
    print("Predicted Label:",predicted_labels[idx])
    print("-"*40)
