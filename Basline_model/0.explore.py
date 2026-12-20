#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 11 06:19:35 2024

@author: nk
"""

import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import LinearLocator
pd.options.display.max_columns = None
pd.options.display.max_rows = None

df = pd.read_csv('COMPILED_AIRFOIL_DATA.csv', header = 0)


df.rename(columns= {'CST Coeff 1':'c1', 'CST Coeff 2': 'c2', 'CST Coeff 3': 'c3',
                    'CST Coeff 4':'c4', 'CST Coeff 5': 'c5', 'CST Coeff 6': 'c6',
                    'CST Coeff 7':'c7', 'CST Coeff 8': 'c8',
                    'AoA':'aoa', 'Cl': 'c_l', 'Cd': 'c_d'}, inplace = True)


#'Filename', 'aoa', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8',
#       'c_l', 'c_d'


'''
# Separating out the features
x = df[['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8']].values

# Separating out the target
#y = df.loc[:,['target']].values



# Standardizing the features
from sklearn.preprocessing import StandardScaler
x = StandardScaler().fit_transform(x)

from sklearn.decomposition import PCA
pca = PCA(n_components=8)
PCs = pca.fit_transform(x)
df_pc = pd.DataFrame(data = PCs,
             columns = ['pc1', 'pc2', 'pc3', 'pc4', 'pc5', 'pc6', 'pc7', 'pc8'])

print(pca.explained_variance_ratio_)
'''

