import pandas as pd
df = pd.read_csv('data/data.csv')
df.head()
from transformers import BertTokenizer , BertForSequenceClassification
from torch.optim import AdamW
import torch
from torch.utils.data import Dataset , DataLoader
import torch.nn as nn
import numpy as np
import re 
def clean_text(texts):
    texts = str(texts).strip().lower()
    texts = re.sub(r'\s+'," ",texts)
    return texts 

df['clean_text'] = df['Sentence'].apply(clean_text)

from sklearn.preprocessing import LabelEncoder
df['label'] = LabelEncoder().fit_transform(df['Sentiment'])
from sklearn.model_selection import train_test_split
X = df['clean_text']
y = df['label']
X_train , X_tem , y_train , y_tem = train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
X_test , X_val , y_test , y_val = train_test_split(X_tem,y_tem,test_size=0.5,stratify=y_tem)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
class BERTDataset(Dataset):
    def __init__(self,texts,labels,tokenizer):
        self.texts = texts.tolist()
        self.labels = labels.values
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
            text = str(self.texts[index])
            label = self.labels[index]

            encoding = self.tokenizer(
                 text,
                 add_special_tokens = True,
                 max_length = 128,
                 padding = "max_length",
                 truncation = True,
                 return_tensor = 'pt'
            ) 
            
            return {
                 "input_ids":encoding['input_ids'].flatten(),
                 "attention_mask":encoding['attention_mask'].flatten(),
                 "label":torch.tensor(label , dtype=torch.long)
            }
