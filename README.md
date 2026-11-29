# 2 Layer Neural Network From Scrath With Pure Numpy

# Theory
We describe 2 moons in a flat 2D surface. So all points are scattered in (x1,x2). These points can belong to any one of two different binary classes. However, there is no simple linear classifier that we can make to separate the points, as they overlap on a 2D plane.  
So instead, we create a 2 layer Neural Network from scratch, no existing Machine Learning Libraries, only Python with Numpy, to be able to classify these points. It works as follows;
<ul>
<li> Layer 1: Takes the flat 2D plane and transforms it to a higher dimension (size 16 in the current implementation).
<li> Layer 2: In this higher dimension, it is possible to separate the points to classify them into their distinctive sets.
</ul>

## Step 1: The Forward Pass
Raw co ordinates (x1,x2) enter the network, the network outputs a probability between 0 and 1.  

## First Linear Transformation
Z1 = X.W1 + b1  
W1 is of size (2,16). 2 is the number of features we have, 16 is the number of hidden dimensions.  
b1 is the bias.  
Z is of size (N,16), for each co ordinate in the train set, a new 16 dim representation

## Adding Non Linearity
A1 = ReLU(Z1)  
This is simply the max of 0, Z1.  
Essentially, if a value is negative it turns to 0, if positive it remains untouched

## Second Linear Transformation
Z2 = A1.W2 + b2  
Takes the A1 16 dim representation, and combined it into one raw score prediction, known as a logit.  
W2 has shape (16,1)
b2 has shape (1,1)
Z2 is of shape (N,1), for each data point in train set, a prediction.

## Squashing Probability
Y_hat = Sigmoid(Z2)  
This is simply 1 / 1 + e^-Z2
This is to normalize the logits to produce a value between 0 and 1.  
Makes the sum of all probabilities of all classes to 1 too.  
Also biases the classes, in such a way that the distribution shifts to favor the more likely class. This may make the predictions a bit overconfident, see my thesis on Uncertainty Aware NeSy for more about detecting and dealing with this phenomenon in NeSy architectures =)  

## The loss function
The network weights are initialized randomly. It makes a prediction. Then it consults the ground truth from the train set, and uses this to improve its prediction via backpropagation.  
The loss function we use for this is Binary Cross Entropy (BCE)
L = (- 1/N) * (Sum over all data points (y.log(y_hat) + (1-yi)log(1-y_hat))) where y hat is the prediction and yi is the ground truth for that particular data point.  

## Backpropagation: 
dZ2 is simply 1/N (Y_hat - Y).  
So we simply sum the different between each prediction and its ground truth, and get the average of it.  
dW2 is A1^TdZ2
db2 is the sum of dZ2
dA1 is dZ2.(W2)^T
dZ1 is dA1 CONCAT (Z1 > 0)
dW1 is X^T.dZ1
db1 is the sum of dZ1

## Each step
New weight is Old Weight - learning rate . the derivative of old weight
New bias is old bias - learning rate . derivative of old bias

# Quickstart
pip install -r requirements.txt
python main.py

