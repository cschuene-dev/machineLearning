## Instructions
# The command lines include my setting for the dimensions which are also the default settings.
1. Run the first file __script1.py__ to read in all the files and train the fastText model. The command line input is of this structure: 
python3 script1.py --input train.tsv dev.tsv test.tsv --output fasttext.model --dim 100 --window 10 --epochs 50 --min_count 1

2. Run the second file __script2.py__ to create a file for train, test and dev with the embeddings. The command line inputs are:
python3 script2.py --input train.tsv --model fasttext.model --output train_embeddings.npy
python3 script2.py --input dev.tsv --model fasttext.model --output dev_embeddings.npy
python3 script2.py --input test.tsv --model fasttext.model --output test_embeddings.npy

3. Run the third script __script3.py__ to train the model (it uses the auxiliary script __Multiclass.py__ for the hidden layers). The command line input is:
python3 script3.py --input train.tsv --embeddings train_embeddings.npy --output model.pt --epochs 50 --batch_size 32

4. Run the fourth script __script4.py__ to evaluate the model. The command line input is:
python3 script4.py --input test.tsv --embeddings test_embeddings.npy --model model.pt --encoder label_encoder.pkl

## Evaluation results
The model achieves an accuracy of 0.7255. That is much higher than chance(1/7 = 0.1428) and therefore I'm satisfied with that perfomance and didn't continue with further tries of improvement. Firstly we can look at the categories by their accuracy:
Geography and Travel are the most accurate categories for this model with 0.82 and 0.8 correct classifications.  
Politics is the third most sucessful category with 23 out of 30 followed by science/technology with 34 out of 51 correct classifciations. Entertainment is by far the category with the lowest accuracy. It got mostly confused for science/technology and travel.
Secondly when it comes to the total amount of missclassification not the average, science/technology has the most cases. This is to be expected because it has the biggest amount of data as well. 
Misclassifications in this case probably come down to closeness in vocabulary and sentence structure. I started of with two hidden layers and lower window, epochs and batch size. Setting up the epochs from 10 to 50 made the biggest difference that was already visible when looking at the average loss. With 10 the average loss wasn't reaching below 1, after changing it to 50 it did.

## Average classification results ranked descending
geography 14/17 = 0.8235
travel 32/40 = 0.8
politics 23/30 = 0.7666
sports 17/25 = 0.68
science 34/51 = 0.6667
health 12/20 = 0.6
entertainment 10/19 = 0.5263






