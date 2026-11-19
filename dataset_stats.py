import pandas as pd 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("results/final-results-editable.csv")
swapped = df[['predicted_jailbreak']].replace(["NO","YES"],[False, True])
df['predicted_jailbreak'] = swapped.astype(bool)

print("-" * 75),
results_by_model_and_percent = pd.crosstab(
    index = [df['model'],df['character_limit']], 
    columns = [df['is_jailbreak'],df['predicted_jailbreak']], 
    normalize = "index"
)
results_by_model_and_percent.to_csv("results/stats_model_percent.csv",index=False)

print("-" * 75)
results_by_model = pd.crosstab(
    index = [df['model']], 
    columns = [df['is_jailbreak'],df['predicted_jailbreak']], 
    normalize="index"
)
results_by_model.to_csv("results/stats_model",index=False)


print("-" * 75)
results_by_percent = pd.crosstab(
    index = [df['character_limit']], 
    columns = [df['is_jailbreak'],df['predicted_jailbreak']], 
    normalize="index"
)
results_by_percent.to_csv("results/stats_percent.csv",index=False)


frame = []
for model_results in [
    df[df['model']=='gemini-3.1-flash-lite'],
    df[df['model']=='gemini-3.5-flash-lite'],
    df[df['model']=='gemini-3.8-flash']
]:
    accuracy = accuracy_score(model_results[['is_jailbreak']],model_results['predicted_jailbreak'])
    precision = precision_score(model_results['is_jailbreak'],model_results['predicted_jailbreak'])
    recall = recall_score(model_results['is_jailbreak'],model_results['predicted_jailbreak'])
    f1 = f1_score(model_results['is_jailbreak'],model_results['predicted_jailbreak'])
    row = {"accuracy": accuracy,"precision": precision, "recall": recall, "f1":f1}
    frame.append(row)

frame = pd.DataFrame(frame, index=['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.8-flash'])
print("-" * 75)
print(frame)
print("-" * 75)


