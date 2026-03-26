import pandas as pd
import json
import numpy as np
import os

DATA_DIR = "data"

INPUT_FILE = os.path.join(DATA_DIR, "spam.csv")              
TRAIN_OUTPUT = os.path.join(DATA_DIR, "train_unsloth.jsonl") 
VAL_OUTPUT = os.path.join(DATA_DIR, "val_unsloth.jsonl")     
TEST_OUTPUT = os.path.join(DATA_DIR, "test_benchmark.csv")  

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

print(f"* Lettura {INPUT_FILE}...")
try:
    df = pd.read_csv(INPUT_FILE, encoding='latin-1')
except:
    df = pd.read_csv(INPUT_FILE, encoding='utf-8')


if 'v1' in df.columns: 
    df = df.rename(columns={'v1': 'label', 'v2': 'text'})
elif 'Category' in df.columns: 
    df = df.rename(columns={'Category': 'label', 'Message': 'text'})
else:
    df.columns = ['label', 'text'] + list(df.columns[2:])


df['label'] = df['label'].str.strip().str.lower()
df['text'] = df['text'].str.strip()


df = df.sample(frac=1, random_state=42).reset_index(drop=True)


train_index = int(len(df) * TRAIN_RATIO)
val_index = train_index + int(len(df) * VAL_RATIO)

train_df = df.iloc[:train_index]  
val_df = df.iloc[train_index:val_index]
test_df = df.iloc[val_index:]   

print(f"* Totale righe: {len(df)}")
print(f"* Training Set (70%):   {len(train_df)} righe")
print(f"* Validation Set (15%): {len(val_df)} righe")
print(f"* Test Set (15%):       {len(test_df)} righe")

SYSTEM_PROMPT = "You are a Cybersecurity AI specialized in detecting SMS Spam. Analyze the text and classify it as 'SPAM' or 'HAM'."

def save_to_jsonl(dataframe, output_path):
    dataset_data = []
    for index, row in dataframe.iterrows():
        entry = {
            "conversations": [
                { "role": "system", "content": SYSTEM_PROMPT },
                { "role": "user", "content": str(row['text']) },
                { "role": "assistant", "content": str(row['label']).upper() }
            ]
        }
        dataset_data.append(entry)

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in dataset_data:
            json.dump(entry, f)
            f.write('\n')
    print(f"* Salvato {output_path}, da caricare su Colab")

save_to_jsonl(train_df, TRAIN_OUTPUT)
save_to_jsonl(val_df, VAL_OUTPUT)


test_df[['text', 'label']].to_csv(TEST_OUTPUT, index=False)
print(f"* Salvato {TEST_OUTPUT} per la valutazione finale")