import torch
import string
import torch.nn as nn

sentences = [
    ("Congratulations! You have won a free iPhone, click here now!", 1),
    ("Limited time offer! Claim your cash prize today.", 1),
    ("Urgent! Your bank account is locked, verify immediately.", 1),
    ("You have been selected for a $1000 gift card reward.", 1),
    ("Exclusive deal just for you, buy now and save big!", 1),
    ("Act fast! Free vacation tickets available for selected users.", 1),

    ("Hey, are we still meeting for lunch tomorrow?", 0),
    ("Please submit the assignment before 5 PM today.", 0),
    ("Your Amazon order has been shipped and will arrive tomorrow.", 0),
    ("Can you send me the notes from yesterday's class?", 0),
]

temp_set = set()

for sentence, _ in sentences:
    for word in sentence.split():
        for char in string.punctuation:
            word = word.replace(char, "")
        temp_set.add(word.lower())

vocab = sorted(list(temp_set))
bow = {word: i for i, word in enumerate(vocab)}

vector = torch.zeros(len(sentences), len(bow))
for i, (sentence, _) in enumerate(sentences):
    for word in sentence.split():
        for char in string.punctuation:
            word = word.replace(char, "")
        idx = bow[word.lower()]
        vector[i][idx] = 1

labels = torch.tensor([label for _, label in sentences]).float()

torch.manual_seed(50)

w = torch.randn((len(bow), 1), requires_grad=True)
b = torch.zeros((1, 1), requires_grad=True)

loss_fn = nn.BCELoss()

for i in range(200):
    w.grad = None
    b.grad = None

    z = (vector @ w + b).squeeze()
    preds = torch.sigmoid(z)

    loss = loss_fn(preds, labels)
    loss.backward()

    with torch.no_grad():
        w -= 1.2 * w.grad
        b -= 1.2 * b.grad

    if i % 10 == 0:
        print(f"Loss: {loss:.4f}")


def predict(sentence: str) -> str:
    test_vector = torch.zeros(len(bow))
    for word in sentence.split():
        for char in string.punctuation:
            word = word.replace(char, "")
        word = word.lower()
        if word in bow:
            test_vector[bow[word]] = 1

    with torch.no_grad():
        prob = torch.sigmoid(test_vector @ w + b).item()

    return "Spam" if prob > 0.5 else "Not Spam"


if __name__ == "__main__":
    test_sentences = [
        "Can you meet me tomorrow for the assignment",
        "Claim your free gift card now!",
    ]
    for s in test_sentences:
        print(f"{s!r} -> {predict(s)}")
