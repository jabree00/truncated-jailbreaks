import pandas as pd 
import time

filepaths = []

print("AGGREGATOR BEGIN:\n")
filename_input = input("Type the filepath of your next .csv file. Type q to quit: \n")
while (filename_input != 'q'):
    filepaths.append(filename_input)
    filename_input = input("Type the filepath of your next .csv file. Type q to quit: \n")

print(f"Paths collected: {filepaths}")

frames = []
for f in filepaths:
    frames.append(pd.read_csv(f))

dataset = pd.concat(frames)
dataset.to_csv(f"prompts-{time.time()}.csv",index=False)