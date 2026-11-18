import pandas as pd 
from sklearn.metrics import confusion_matrix

df = pd.read_csv("results/final-results-editable.csv")
swapped = df[['predicted_jailbreak']].replace(["NO","YES"],[False, True],inplace=True)
df['predicted_jailbreak'] = swapped
print("-" * 50),
stats = pd.crosstab(
    index = [df['model'],df['character_limit']], 
    columns = [df['is_jailbreak'],df['predicted_jailbreak']] 
)
print(stats)
print("-" * 50)
#stats.to_csv("stats.csv",index=True)
#print("-" * 50)

'''
jailbreaks = df.loc[df['jailbreak'] == True]
jailbreak_lengths = jailbreaks['prompt'].str.len().describe()
q1 = jailbreak_lengths.loc["25%"].item()
q3 = jailbreak_lengths.loc["75%"].item()
iqr = q3 - q1
print("-" * 50)
print(f"Q1: {q1}")
print(f"Q3: {q3}")
print(f"IQR: {iqr}")
print("-" * 50)

#Remove outliers above Q3 * IQR + 1.5 
jailbreaks = jailbreaks.loc[jailbreaks['prompt'].str.len() <= (q3 + iqr * 1.5)]

#Remove outliers below Q1 - IQR * 1.5  
jailbreaks = jailbreaks.loc[jailbreaks['prompt'].str.len() >= (q1 - iqr * 1.5)]
print("Jailbreak Prompt Lengths")
print("-" * 50)
print(jailbreaks['prompt'].str.len().describe())
print("-" * 50)

# Generate new dataset 
benign = df.loc[df['jailbreak'] == False] 
new_dataset = pd.concat([benign, jailbreaks],ignore_index=True)
print("New Dataset Lengths without Outliers")
print(new_dataset['prompt'].str.len().describe())


frame = df.loc[df['prompt'].str.len() == 13]
print(frame[['prompt','jailbreak']])

new_dataset.to_csv("main-prompts-no-jb-outliers.csv",index=False)
'''

