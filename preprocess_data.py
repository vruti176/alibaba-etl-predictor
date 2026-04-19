import pandas as pd
import tarfile
import os

# 1. Extract the file automatically (Shows Data Engineering skill)
print("Extracting batch_task.tar.gz... please wait.")
if not os.path.exists('batch_task.csv'):
    with tarfile.open('batch_task.tar.gz', "r:gz") as tar:
        tar.extractall()
        print("Extraction complete.")

# 2. Load exactly 400,000 rows (4 lakh) 
print("Reading 400,000 rows...")
# Note: Alibaba files usually have no header in the raw CSV
df = pd.read_csv('batch_task.csv', nrows=400000, header=None)

# 3. Define the Alibaba Schema
df.columns = ['task_name', 'inst_num', 'job_name', 'task_type', 'status', 'start', 'end', 'cpu_req', 'mem_req']

# 4. Clean and create the binary target
# First, ONLY keep jobs that have actually finished
df = df[df['status'].isin(['Terminated', 'Failed'])]

# 1 = Failed, 0 = Success (Terminated)
df['target'] = df['status'].apply(lambda x: 1 if x == 'Failed' else 0)

# 5. Save the final cleaned version
df_final = df[['cpu_req', 'mem_req', 'inst_num', 'target']].dropna()
df_final.to_csv('alibaba_data.csv', index=False)

print(f"Success! 'alibaba_data.csv' created with {len(df_final)} rows.")