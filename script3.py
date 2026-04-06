## Part 3
# imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import argparse
from sklearn.preprocessing import LabelEncoder
import pickle
from Multiclass import Multiclass

# I can use the code structure from the previous scripts to load the data and prepare it for training. 
# I will use the same argparse structure to specify the input and output files.
# python3 script3.py --input train.tsv --embeddings train_embeddings.npy --output model.pt --epochs 50 --batch_size 32
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--embeddings", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=32) # adding batch size, number of samples processed before the model is updated
args = parser.parse_args()

# Load data and model
data = pd.read_csv(args.input, sep="\t", header=None, skiprows=1)
embeddings = np.load(args.embeddings)

# The cetegory is on the second column
encoder = LabelEncoder()
numeric_labels = encoder.fit_transform(data[1]) 

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)
X = torch.tensor(embeddings, dtype=torch.float32)
y = torch.tensor(numeric_labels, dtype=torch.long)

dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

# Now I can define a model, but I have to adapt from the iris example to dimensiopns of my data
# Requirement was 1 -2 non-linear hidden layers, I will use 2 hidden layers and ReLU as activation function 
# The output layer will have the same number of neurons as the number of classes.
# When doing the evaluating I noticed that I should have put the model in a seperate file 
# So I saved the model in a file called Multiclass.py and imported it here

# choosig the dimensions for the model, 
# input dimension is the same as the embedding dimension, output dimension is the number of classes.    
input_dim = embeddings.shape[1]       
num_classes = len(encoder.classes_)   

# Using CrossEntropyLoss for multi-class classification and Adam optimizer
model = Multiclass(input_dim, num_classes)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
for epoch in range(args.epochs):
    total_loss = 0
    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = loss_fn(predictions, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        loss_avg = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{args.epochs} - Loss: {total_loss:.4f}")
    print(f"Epoch {epoch+1}/{args.epochs} - Average Loss: {loss_avg:.4f}")

# Saving the model
torch.save(model, args.output)
print(f"Model saved: {args.output}")