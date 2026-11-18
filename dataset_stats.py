import pandas as pd 


df = pd.read_csv("main-prompts.csv").drop_duplicates()

print(df.loc[df['jailbreak'] == True].count())
print(df.loc[df['jailbreak'] == False].count())

