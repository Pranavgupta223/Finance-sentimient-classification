import pandas as pd
df = pd.read_csv("data.csv")
df.head()
df.columns
df['Sentiment'].value_counts(normalize=True)*100
df['Sentiment'].unique()
import re
def clean_text(text):
    text = str(text).strip().lower()
    text = re.sub(r"\s+"," ",text)
    return text

df['clean_text'] = df['Sentence'].apply(clean_text)

from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['Sentiment'])
import numpy as np
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader , Dataset
from sklearn.metrics import confusion_matrix , classification_report
# vocab creation 
def tokenizer(text):
    return text.split()

counter = Counter()

for sentence in df['clean_text']:
   counter.update(tokenizer(sentence))

most_common_word = counter.most_common(10000-2)

word2idx = {
    "PAD":0,
    "UNK":1
}

for word , _ in most_common_word:
    word2idx[word] = len(word2idx)

# Numerization 
def to_num(texts,word2idx):
    return [word2idx.get(text,word2idx["UNK"]) for text in texts]
# Padding 
max_pad = 40
def add_pad(seq,max_pad):
    if len(seq) < max_pad:
        seq = seq + [0]*(max_pad - len(seq))
    else:
        seq = seq[:max_pad]
    return seq       
# converting 
from sklearn.model_selection import train_test_split
X = df['clean_text']
y = df['label']
X_train , X_tem , y_train ,y_tem = train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
X_val , X_test , y_val , y_test = train_test_split(X_tem , y_tem , test_size=0.5,random_state=42,stratify=y_tem)

X_train_pad = [add_pad(to_num(text,word2idx),max_pad)for text in X_train]
X_test_pad = [add_pad(to_num(text,word2idx),max_pad)for text in X_test]
X_val_pad = [add_pad(to_num(text,word2idx),max_pad)for text in X_val]
class FinalDataset(Dataset):
    def __init__(self,texts,labels):
        self.texts = torch.tensor(texts , dtype=torch.long)
        self.labels = torch.tensor(labels.values,dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index],self.labels[index]    
train_dataset = FinalDataset(X_train_pad,y_train)
val_dataset = FinalDataset(X_val_pad,y_val)
test_dataset = FinalDataset(X_test_pad,y_test)
train_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=32,shuffle=False)
val_loader = DataLoader(val_dataset,batch_size=32,shuffle=False)
class LSTMClassifier(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_dim,output_dim):
        super().__init__()
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim,output_dim)

    def forward(self,x):
        embedd = self.embedding(x)
        _ , (hidden,_) = self.lstm(embedd)
        hidden = hidden[-1]
        output = self.fc(hidden)    
        return output
vocab_size = len(word2idx)
hidden_dim = 128
embedding_dim = 128
output_dim = 3
model = LSTMClassifier(
    vocab_size,
    embedding_dim,
    hidden_dim, 
    output_dim,
)
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
loss_function = nn.CrossEntropyLoss()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def train_one_epoch(model,loader,loss_function,optimizer,device):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for X , y  in loader:
        X = X.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        output = model(X)
        loss = loss_function(output,y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(output,dim=1)
        correct += (preds==y).sum().item()
        total += y.size(0)

    return correct/total , total_loss/len(loader)    
def val_one_epoch(model,loader,loss_function,optimizer,device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
     for X , y  in loader:
        X = X.to(device)
        y = y.to(device)

        output = model(X)
        loss = loss_function(output,y)

        total_loss += loss.item()
        preds = torch.argmax(output,dim=1)
        correct += (preds==y).sum().item()
        total += y.size(0)

    return correct/total , total_loss/len(loader)    
# for epoch in range(10):
#     accuracy , loss = train_one_epoch(model,train_loader,loss_function=loss_function,optimizer=optimizer,device=device)
#     print(epoch , ': accuracy:' , accuracy , ": loss :" , loss)
#     accuracy_val , loss_val = val_one_epoch(model,val_loader,loss_function=loss_function,optimizer=optimizer,device=device)
#     print(epoch ,": accuracy :", accuracy_val , ": loss :", loss_val)
# Improve LSTM
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weight = compute_class_weight(
    class_weight='balanced',
    classes = np.unique(y_train),
    y=y_train
)

class_weight = torch.tensor(class_weight,dtype=torch.float).to(device)
print(class_weight)
loss_function = nn.CrossEntropyLoss(weight=class_weight)
class LSTMClassifier2(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_dim,output_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            embedding_dim=embedding_dim,
            num_embeddings=vocab_size,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.fc = nn.Linear(hidden_dim*2 , output_dim)

    def forward(self,x):
        embed = self.embedding(x)
        _,(hidden,_)   = self.lstm(embed)
        # concat forward + backward
        hidden = torch.cat((hidden[-2,:,:],hidden[-1,:,:]),dim=1)

        output = self.fc(hidden)
        return output 
vocab_size = len(word2idx)
hidden_dim = 128
embedding_dim = 128
output_dim = 3
model2 = LSTMClassifier2(
    vocab_size,
    embedding_dim,
    hidden_dim, 
    output_dim,
)
optimizer = torch.optim.Adam(model2.parameters(),lr=0.001)
loss_function = nn.CrossEntropyLoss()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# num_epochs = 20
# patience = 3

# best_val_loss = float('inf')
# best_model_state = None
# counter = 0

# for epoch in range(8):
#     train_acc , train_loss = train_one_epoch(model2,optimizer=optimizer,loss_function=loss_function,device=device,loader=train_loader)
#     val_acc , val_loss = val_one_epoch(model2,val_loader,optimizer=optimizer,loss_function=loss_function,device=device)

#     print(f"Number of epoch {epoch+1}")
#     print('train_loss :',train_loss , ': train_acc: ',train_acc )
#     print('val_loss: ',val_loss , ": val_acc :" , val_acc)

#     if val_loss < best_val_loss:
#         best_val_loss = val_loss
#         best_model_state = model2.state_dict()
#         counter = 0
#     else:
#         counter += 1
#         print(f"❌ No improvement ({counter}/{patience})")
#     if counter >= patience:
#         print("🛑 Early stopping triggered")   
#         break 
# 💡 What your results prove (this is GOLD for interviews)

# You can now say:

# The LSTM model showed early overfitting and achieved around 60% validation accuracy. It did not outperform the TF-IDF + Logistic Regression baseline (~69%). This is likely because the dataset is relatively small and consists of short financial text, where classical methods can be more effective than sequence models trained from scratch.
# # ❓ Why did LSTM struggle?

# You already saw:

# small dataset ❌

# embeddings learned from scratch ❌

# subtle finance language ❌

# So LSTM had to:

# learn language + learn sentiment at the same time

# That’s too hard with 5k samples.
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
'''base = smaller model (good for learning)
uncased = ignores uppercase (simplifies vocab)'''
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
class BERTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts.tolist()
        self.labels = labels.values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,   # ✅ FIXED
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),  # ✅ FIXED
            "label": torch.tensor(label, dtype=torch.long)
        }
train_dataset2 = BertDataset(X_train , y_train , tokenizer)
val_dataset2 = BertDataset(X_val , y_val , tokenizer)
test_dataset2 = BertDataset(X_test , y_test , tokenizer)
train_loader = DataLoader(train_dataset2, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset2, batch_size=16)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=3
)

model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5)

def train_epoch(model, loader, optimizer, device):
    model.train()
    
    total_loss = 0
    
    for batch in loader:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()

    return total_loss / len(loader)


def eval_model(model, loader, device):
    model.eval()
    
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return all_labels, all_preds

epochs = 3  # very important (don’t increase yet)

for epoch in range(epochs):
    train_loss = train_epoch(model, train_loader, optimizer, device)
    
    y_true, y_pred = eval_model(model, val_loader, device)
    
    acc = accuracy_score(y_true, y_pred)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Accuracy: {acc:.4f}")
    print("-" * 40)
