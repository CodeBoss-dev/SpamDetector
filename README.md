# SpamDetector

A minimal spam classifier built from scratch using PyTorch and a Bag of Words (BoW) model.

## How it works

Each sentence is encoded as a binary vector where each position represents a word in the vocabulary. A single linear layer followed by a sigmoid activation outputs a probability, and binary cross-entropy loss is used to train the weights via manual gradient descent.

## Run

```bash
pip install torch
python main.py
```

## Example output

```
'Can you meet me tomorrow for the assignment' -> Not Spam
'Claim your free gift card now!' -> Spam
```

## Notes

- Trained on 10 sentences (6 spam, 4 not spam)
- No train/test split, this is a learning exercise
- Vocabulary size: 72 words
