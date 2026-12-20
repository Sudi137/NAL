#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Sep 15 17:21:30 2024

@author: nk
"""

import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib
import matplotlib.pyplot as plt


df_16021 = pd.read_csv('airfoils_data/naca16021.dat',  delimiter='\s+', header = None)
df_16021.rename(columns = {0: 'x', 1: 'y'},inplace=True)
sns.histplot(data = df_16021, y = df_16021.y).set(title='naca16021')
plt.show()
plt.close()


df_e864 = pd.read_csv('airfoils_data/e864.dat',  delimiter='\s+', header = None)
df_e864.rename(columns = {0: 'x', 1: 'y'},inplace=True)
sns.histplot(data = df_e864, y = df_e864.y).set(title='e864')
plt.show()
plt.close()

df_16018 = pd.read_csv('airfoils_data/naca16018.dat',  delimiter='\s+', header = None)
df_16018.rename(columns = {0: 'x', 1: 'y'},inplace=True)
sns.histplot(data = df_16018, y = df_16018.y).set(title='naca16018')
plt.show()
plt.close()









df_kenmar = pd.read_csv('airfoils_data/kenmar.dat',  delimiter='\s+', header = None)
df_kenmar.rename(columns = {0: 'x', 1: 'y'},inplace=True)
sns.histplot(data = df_kenmar, y = df_kenmar.y).set(title='kenmar')
plt.show()
plt.close()




df_goe525 = pd.read_csv('airfoils_data/goe525.dat',  delimiter='\s+', header = None)
df_goe525.rename(columns = {0: 'x', 1: 'y'},inplace=True)
sns.histplot(data = df_goe525, y = df_goe525.y).set(title='goe525')
plt.show()
plt.close()

df_s1223 = pd.read_csv('airfoils_data/s1223.dat',  delimiter='\s+', header = None)
df_s1223.rename(columns = {0: 'x', 1: 'y'},inplace=True)
sns.histplot(data = df_s1223, y = df_s1223.y).set(title='s1223')
plt.show()
plt.close()




