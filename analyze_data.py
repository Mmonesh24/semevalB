import pandas as pd
import os

data_dir = r"c:\project\Sem_eval"
files = [
    "task_b_training_set.parquet",
    "task_b_validation_set.parquet",
    "task_b_test_set_sample.parquet"
]

report_path = "data_analysis_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    for file in files:
        file_path = os.path.join(data_dir, file)
        f.write(f"=== Analysis for {file} ===\n")
        if not os.path.exists(file_path):
            f.write(f"File not found: {file_path}\n\n")
            continue
            
        try:
            df = pd.read_parquet(file_path)
            f.write(f"Shape: {df.shape}\n")
            f.write(f"Columns: {df.columns.tolist()}\n")
            f.write("First 3 rows:\n")
            f.write(df.head(3).to_string() + "\n")
            f.write("\nInfo:\n")
            df.info(buf=f)
            
            if 'label' in df.columns:
                f.write("\nLabel Distribution:\n")
                f.write(df['label'].value_counts().to_string() + "\n")
            
            # Check text length statistics if a content column exists
            content_col = None
            if 'content' in df.columns:
                content_col = 'content'
            elif 'text' in df.columns:
                content_col = 'text'
            
            if content_col:
                df['length'] = df[content_col].astype(str).apply(len)
                f.write(f"\nText Length Stats ({content_col}):\n")
                f.write(df['length'].describe().to_string() + "\n")

        except Exception as e:
            f.write(f"Error reading file: {e}\n")
        
        f.write("\n" + "="*30 + "\n\n")

print(f"Analysis complete. Written to {report_path}")
