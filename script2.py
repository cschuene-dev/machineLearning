# Imports
import pandas as pd
import argparse
import numpy as np
from gensim.models import FastText

# python3 script2.py --input train.tsv --model fasttext.model --output train_embeddings.npy
# python3 script2.py --input dev.tsv --model fasttext.model --output dev_embeddings.npy
# python3 script2.py --input test.tsv --model fasttext.model --output test_embeddings.npy
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

data = pd.read_csv(args.input, sep="\t", header=None, skiprows=1)
model = FastText.load(args.model)

embeddings = [] #saving the embeddings in a list and then convert it to a numpy array at the end
for text in data[2]:
    chars = list(str(text))
    vectors = [model.wv[c] for c in chars if c in model.wv]
    if vectors:
        embeddings.append(np.mean(vectors, axis=0))
    else:
        embeddings.append(np.zeros(model.vector_size))

np.save(args.output, np.array(embeddings))
print(f"Embeddings: {args.output}")


