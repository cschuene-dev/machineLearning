# Imports
import pandas as pd
import argparse
from sklearn.preprocessing import LabelEncoder
from gensim.models import FastText

## Part 1
# Setting um argparse
# adding the arguments so I don't need hardvoded values and can use args.input for example instead
# how to run: python3 script1.py --input train.tsv dev.tsv test.tsv --output fasttext.model --dim 100 --window 10 --epochs 50 --min_count 1
parser = argparse.ArgumentParser()
parser.add_argument("--input", nargs="+", required=True)  # user can spcify input
parser.add_argument("--dim", type=int, default=100)    # user can specify dimensionality
parser.add_argument("--output", required=True) # user can specify output
parser.add_argument("--window", type=int, default=10) # adding more specifications, contextwindow for the training
parser.add_argument("--epochs", type=int, default=50) # epoch stands for the amount of times the algorithm goes through the data set
parser.add_argument("--min_count", type=int, default=1) # min count is setting up a threshhold for rare signs. Setting it to 1 here is rather low but I chose it becasue of the mix of languages. 
args = parser.parse_args()

# loading data
dataframes = [pd.read_csv(f, sep="\t", header=None, skiprows=1) for f in args.input] # I have to add the tsv files together
data = pd.concat(dataframes, ignore_index=True)

# saving the sentences 'word' for 'word'
sentences = []
for text in data[2]:  # the chinese text is on the third row
    sentences.append(list(str(text)))  # append every character on its one

# train
model = FastText(sentences=sentences, vector_size=args.dim, window=args.window, epochs=args.epochs, min_count=args.min_count)

# save
model.save(args.output)
print(f"Model: {args.output}")



