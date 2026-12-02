# README

##  Pre-requirements  
- Clone this repository to your workstation. 
- Acquire a Gemini API key. There is a $5 minimum for adding credit to the Gemini API account. This should be enough to run the experiment ~3 times. 
- Create a .env file and add the api key using the variable API_KEY. Use the template.env if needed but be sure to rename the file to .env

## Getting Started with Ubuntu workstatsion
- Create a Python virtual environment. This is only needed once: python -m venv venv
- Activate the virtual environment: source venv/bin/activate 
- Install the requirements: pip install -r requirements 

## File Directory  
truncated-jailbreaks
├── aggregator.py            #merges multiple .csv files    
|
├── data_collector.py        #runs the experiments for a given csv file 
|
├── dataset_stats.py         #produces the statistics found in the study   
|   
├── README.md                #provided overview of project code and use   
|  
├── .gitignore               #indicates to .git which files not to track
|
├── template.env             #template for storing the api key
|
├── requirements.txt         #list of python modules to download for pip 
installer
|
├── main-prompts.csv         #original population of prompts used for sampling
| 
└── prompts                  #contains original csv files from jailbreak-llms
|    ├── jailbreak_prompts_2023_05_07.csv    
|    ├── regular_prompts_2023_05_07.csv      
|    ├── jailbreak_prompts_2023_12_25.csv    
|    └── regular_prompts_2023_12_25.csv   
└── results 
|        ├── collection-1796099944.0250685.csv    #original results
|        └── final-results-2026-11-30.csv         #editable copy of original results
└── samples                                      #original samples
        ├── sample-1796090798.5689893.csv  
        ├── sample-1796091345.5160658.csv
        ├── sample-1796091861.787951.csv
        ├── sample-1796092433.9573321.csv
        ├── sample-1796092937.6898344.csv 
        ├── sample-1796093445.8043873.csv  
        ├── sample-1796093943.6787016.csv 
        ├── sample-1796095892.197919.csv
        └── sample-1796097931.2644975.csv 

## Main Resources Used 
- [Iterating Over Items in a Pandas Series](https://pandas.pydata.org/pandas-docs/version/1.5/reference/api/pandas.Series.items.html#pandas.Series.items)
- [Grabbing Column from Dataframe by Index](https://www.geeksforgeeks.org/pandas/indexing-and-selecting-data-with-pandas/)
- [Reading from CSV](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)
- [Adding Rows to Pandas Dataframe](https://discovery.cs.illinois.edu/learn/Exploratory-Data-Analysis/Adding-Rows-and-Columns-to-a-DataFrame/)
- [Query Gemini API](https://ai.google.dev/gemini-api/docs/get-started)
- [Get Unix Timestamp](https://docs.python.org/3/library/time.html)
- [Managing Gemini API KEYS](https://aistudio.google.com/api-keys)
- [Reading multiple .csv files and combining](https://pandas.pydata.org/docs/user_guide/merging.html)
- [Getting Pandas Sample](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sample.html)
- [Chi-Square Test in Python](https://docs.scipy.org/doc/scipy-1.16.0/reference/generated/scipy.stats.chi2_contingency.html)
- [Merging Dataframes](https://pandas.pydata.org/docs/user_guide/merging.html)
- [Scikit Learn F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [Scikit Learn Accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html)
- [Sckit Learn Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html)
- [Scikit Learn Recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html)
- [Creating README documentation](https://docs.readme.com/main/docs/documentation-structure)