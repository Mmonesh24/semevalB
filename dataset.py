import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import RobertaTokenizer

class CodeDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512, sample_size=None):
        """
        Args:
            file_path (str): Path to the parquet file.
            tokenizer (RobertaTokenizer): The tokenizer to use.
            max_length (int): Maximum sequence length.
            sample_size (int, optional): If provided, only load this many samples (for debugging).
        """
        self.data = pd.read_parquet(file_path)
        if sample_size:
            self.data = self.data.head(sample_size)
        
        self.code = self.data['code'].tolist()
        # If 'label' exists (train/val), load it. usage for test set might not have labels if blind
        self.labels = self.data['label'].tolist() if 'label' in self.data.columns else None
        
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        code_text = str(self.code[idx])
        
        # Tokenize
        encoding = self.tokenizer.encode_plus(
            code_text,
            add_special_tokens=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }

        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            
        return item

if __name__ == "__main__":
    # Test block
    print("Testing CodeDataset...")
    try:
        tokenizer = RobertaTokenizer.from_pretrained('microsoft/codebert-base')
        dataset = CodeDataset(
            file_path="task_b_test_set_sample.parquet", 
            tokenizer=tokenizer, 
            sample_size=5
        )
        print(f"Dataset length: {len(dataset)}")
        sample = dataset[0]
        print("Sample keys:", sample.keys())
        print("Input IDs shape:", sample['input_ids'].shape)
        print("Label:", sample['labels'])
        print("Test passed!")
    except Exception as e:
        print(f"Test failed: {e}")
