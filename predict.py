import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import RobertaForSequenceClassification, RobertaTokenizer
from dataset import CodeDataset
from tqdm import tqdm

def predict(args):
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model and Tokenizer
    print(f"Loading model from {args.model_path}")
    tokenizer = RobertaTokenizer.from_pretrained(args.model_path)
    model = RobertaForSequenceClassification.from_pretrained(args.model_path)
    model.to(device)
    model.eval()

    # Load Dataset
    print(f"Loading test data from {args.test_file}")
    test_dataset = CodeDataset(args.test_file, tokenizer, max_length=args.max_length)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Inference
    preds = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            batch_preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            preds.extend(batch_preds)

    # Save Results
    df_test = pd.read_parquet(args.test_file)
    # Use the original index or a specific ID column if available
    # For SemEval Task B, usually just the predictions in order or with an ID
    df_results = pd.DataFrame({
        'prediction': preds
    })
    
    # If the original test file has an ID, we should include it
    if 'id' in df_test.columns:
        df_results['id'] = df_test['id'].values
        df_results = df_results[['id', 'prediction']]

    output_path = os.path.join(os.getcwd(), args.output_file)
    df_results.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", default="task_b_test_set_sample.parquet", type=str)
    parser.add_argument("--model_path", default="saved_model", type=str)
    parser.add_argument("--output_file", default="submission.csv", type=str)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--max_length", default=512, type=int)

    args = parser.parse_args()
    predict(args)
