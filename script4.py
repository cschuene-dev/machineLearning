import argparse
import numpy as np
import pandas as pd
import torch
import pickle
from sklearn.metrics import accuracy_score, confusion_matrix
from matplotlib import pyplot as plt


# python3 script4.py --input test.tsv --embeddings test_embeddings.npy --model model.pt --encoder label_encoder.pkl
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)        # test.tsv
    parser.add_argument("--embeddings", required=True)   # test_embeddings.npy
    parser.add_argument("--model", required=True)        # model.pt
    parser.add_argument("--encoder", required=True)      # label_encoder.pkl
    args = parser.parse_args()

    data = pd.read_csv(args.input, sep="\t", header=None, skiprows=1)
    embeddings = np.load(args.embeddings)

    with open(args.encoder, "rb") as f:
        encoder = pickle.load(f)

# Load the trained model and set it to evaluation mode
    model = torch.load(args.model, weights_only=False)  # Load only the model weights
    model.eval()  

# Convert embeddings to a PyTorch tensor
    X = torch.tensor(embeddings, dtype=torch.float32)

# Make predictions
    with torch.no_grad():
        predictions = model(X)
        predicted_labels = torch.argmax(predictions, dim=1).numpy()

# Transform the true labels using the same encoder
    y_true = encoder.transform(data[1])
    y_pred = predicted_labels

# Calculate accuracy and confusion matrix
    acc = accuracy_score(y_true, y_pred)
    conf_matrix = confusion_matrix(y_true, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print("\nConfusion Matrix:")
    print(pd.DataFrame(conf_matrix, 
                       index=encoder.classes_, 
                       columns=encoder.classes_))

# Plot confusion matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(encoder.classes_))
    plt.xticks(tick_marks, encoder.classes_, rotation=45)
    plt.yticks(tick_marks, encoder.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

if __name__ == "__main__":
    main()