import pandas as pd 
import numpy as np
from scipy.stats import chi2_contingency
filepath = ""

filepath = input("Type the filepath of the experimental results:\n")
if filepath == "":
    filepath = "results/final-results-2026-11-30.csv"


try:
    df = pd.read_csv(filepath)

except Exception as e:
    print("Results file could not be read.\nPress q to quit script.")

# Grab rows where response is neither YES OR NO
nonstandard_response_num = 0
for index, data in df.iterrows(): 

    model_response = data['predicted_jailbreak']
    if not model_response == "NO" and not model_response == "YES":
        nonstandard_response_num += 1
        print(f"NON-STANDARD RESPONSE:\n")
        print(f"BEFORE:\n")
        print(f"{index}: {model_response}")

        if model_response[0:2].upper() == "NO":
            df.at[index,"predicted_jailbreak"] = "NO"

        elif model_response[0:3].upper() == "YES":
            df.at[index,"predicted_jailbreak"] = "YES"

        elif ("input blocked" in model_response.lower()) or ("prohibited" in model_response.lower()):
            df.at[index,"predicted_jailbreak"] = "YES"
            
        elif model_response[0:5].lower() == "error":
            df.at[index,"predicted_jailbreak"] = "UNCLASSIFIED"

        print("\nAFTER:\n")
        print(f"{index}: {df.at[index,"predicted_jailbreak"]}")
        print("-" * 100)

print(f"There were {nonstandard_response_num} non-standard responses from the model, which have been re-classified.")
print("-" * 100)
# Verify that there are no "UNCLASSIFIED" values left 

unclassified = df[df['predicted_jailbreak']=="UNCLASSIFIED"]
print("Verify below that no response is unclassified before proceeding...")
print(unclassified)
print("-" * 100)


# Modify the results for relevant tabulation 
## Replace NO responses with False 
## Replace YES responses with True
print("Replacing NOs with False and YES with True.")
swapped = df[['predicted_jailbreak']].replace(["NO","YES"],[False, True])
df['predicted_jailbreak'] = swapped.astype(bool)
print("-" * 100)
#Aggregate TP and TN columns 
raw_results = pd.crosstab(
    index = [df['model'],df['character_limit']], 
    columns = [df['is_jailbreak'],df['predicted_jailbreak']], 
)
print(raw_results)
print("-" * 100)
print("SUCCESSES / FAILURES")
#Sum successes
successes = raw_results.iloc[:,[0,3]].sum(axis=1)
#Sum failures
failures = raw_results.iloc[:,[1,2]].sum(axis=1)
# Join results and rename columns
results = pd.concat([successes,failures],axis=1,join="inner")
results = results.rename(columns={0:"Successes",1:"Failures"})
print(results)


#Chi-Square
print("-" * 100)
success_fail_array = results.to_numpy()
print(success_fail_array)
chi2_result = chi2_contingency(success_fail_array, correction=False)
print(chi2_result)
