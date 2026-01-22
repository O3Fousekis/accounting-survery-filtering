import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import f_oneway
import os

os.chdir(r"/path") # use the same root folder for the .py and .csv files 
df = pd.read_csv("csv_responses_nostrings_translated.csv", # relevant file name
                encoding='utf-8',
                sep=';')

print(df.columns.tolist())

numericFeatures = [
    'ease_of_use','technical_issues','importance_financial_access','importance_24h_availability',
    'importance_reports_real_time','AI_RPA_positive'
]

X = df[numericFeatures].values

# -- grouping answers based on centroids, just like k-means --
centroids = np.array([
    [3.9076,2.7846,4.1331,4.4435,4.3871,3.6061], #group1
    [3.5902,3.3934,4.1639,4.3607,4.3443,3.6066]  #group2

])

distance = cdist(X,centroids,metric='euclidean')
df['cluster'] = np.argmin(distance,axis=1)

satisfactionVars = [
    'servqual_personalization', 'servqual_promises', 'servqual_organization',
    'servqual_responses', 'servqual_updates', 'servqual_professionalism',
    'servqual_explains_decisions', 'servqual_understands_needs', 'servqual_cares',
    'overall_experience_modern_image', 'overall_experience_reports_design',
    'overall_experience_satisfaction'
]

# -- ANOVA --
dependentVar = 'continuation_probability'
anovaResults = {}

for var in satisfactionVars:
    group1 = df[df['cluster'] == 0][var].dropna()
    group2 = df[df['cluster'] == 1][var].dropna()
    fStat, pVal = f_oneway(group1,group2)
    anovaResults[var] = {'F': fStat, 'p':pVal}

# -- ANOVA export --
anovaDF = pd.DataFrame(anovaResults).T


# -- correlation --
correlations = {}

for var in satisfactionVars:
    correlations[var] = df[[var,dependentVar]].dropna().corr().iloc[0,1]

corrDF = pd.DataFrame.from_dict(correlations, orient='index',columns=['Correlation'])
corrDF = corrDF.round(4)

print(corrDF)