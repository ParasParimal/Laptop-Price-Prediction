#!/usr/bin/env python
# coding: utf-8

# In[192]:


import numpy as np
import pandas as pd


# In[193]:


df = pd.read_csv('laptop_data.csv')


# In[194]:


df.head()


# In[195]:


df.shape


# In[196]:


df.info()


# In[197]:


df.duplicated().sum()


# In[198]:


df.isnull().sum()


# In[199]:


df.drop(columns=['Unnamed: 0'], inplace=True)
df.head()


# In[200]:


df['Ram']=df['Ram'].str.replace('GB', '')
df['Weight']=df['Weight'].str.replace('kg', '')
df.head()


# In[201]:


df['Ram']=df['Ram'].astype('int32')
df['Weight']=df['Weight'].astype('float32')
df.info()


# In[202]:


#univariate analysis
import seaborn as sns
import matplotlib.pyplot as plt
sns.distplot(df['Price'])


# In[203]:


df['Company'].value_counts().plot(kind='bar')


# In[204]:


sns.barplot(x=df['Company'], y=df['Price'])
plt.xticks(rotation='vertical')
plt.show()


# In[205]:


df['TypeName'].value_counts().plot(kind='bar')


# In[206]:


sns.barplot(x=df['TypeName'], y=df['Price'])
plt.xticks(rotation='vertical')
plt.show()


# In[207]:


sns.scatterplot(y=df['Inches'], x=df['Price'])


# In[208]:


df['ScreenResolution'].value_counts()


# In[209]:


df['Touchscreen']=df['ScreenResolution'].apply(lambda x:1 if 'Touchscreen' in x else 0)
df['Touchscreen']
df.sample(5)


# In[210]:


df['Touchscreen'].value_counts().plot(kind='bar')


# In[211]:


sns.barplot(x=df['Touchscreen'],y=df['Price'])


# In[212]:


df['IPS Panel']=df['ScreenResolution'].apply (lambda x:1 if 'IPS Panel' in x else 0)
df['IPS Panel']
df.head()


# In[213]:


df['IPS Panel'].value_counts().plot(kind='bar')


# In[214]:


sns.barplot(x=df['IPS Panel'], y=df['Price'])


# In[215]:


new=df['ScreenResolution'].str.split('x', n=1,expand=True)
new


# In[216]:


df['X_resolution'] = new[0]
df['Y_resolution'] = new[1]
df.head()


# In[217]:


df['X_resolution']=df['X_resolution'].str.replace(',','').str.findall(r'(\d+\.?\d+)').apply(lambda x:x[0]) # Applied regular Expression (regEx)
df.head()


# In[218]:


df['X_resolution']=df['X_resolution'].astype('int')
df['Y_resolution']=df['Y_resolution'].astype('int')
df.info()


# In[219]:


df['PPI']=(((df['X_resolution']**2) + (df['Y_resolution']**2))**0.5/(df['Inches'])).astype('float')
df['PPI']


# In[220]:


#df.drop(columns=['ScreenResolution'], inplace=True) # delete ho gya h
df.drop(columns=['X_resolution','Y_resolution'], inplace=True) # delete kr rhe qki PPI sabka measure baat de rha easily
df.head()


# In[221]:


#df.drop(columns=['Inches'], inplace=True) ye v already delete ho chuka h bs show nhi kr rha 
df.head()


# In[222]:


df['Cpu'].value_counts()


# In[223]:


df['Cpu Name']=df['Cpu'].apply(lambda x:" ".join(x.split()[0:3]))
df.sample(10)


# In[224]:


def fetch_processor(text):
    if text == 'Intel Core i7' or text == 'Intel Core i3' or text == 'Intel Core i5':
        return text
    else:
        if text.split()[0] == 'Intel':
            return 'Other Intel Processor'
        else:
            return 'AMD Processor'


# In[225]:


df['Cpu brand']=df['Cpu Name'].apply(fetch_processor)
df.head()
df.sample(10)


# In[226]:


df['Cpu brand'].value_counts().plot(kind='bar')


# In[227]:


sns.barplot(x=df['Cpu brand'], y=df['Price'])
plt.xticks(rotation='vertical')
plt.show()


# In[228]:


#df.drop(columns=['Cpu', 'Cpu Name'], inplace=True) Already delete kr dite h bs yaha show nhi kr rha
df. head()


# In[229]:


df['Ram'].value_counts().plot(kind='bar')


# In[230]:


sns.barplot(x=df['Ram'], y=df['Price'])
plt.xticks(rotation='vertical')
plt.show()


# In[231]:


df['Memory'].value_counts()


# In[232]:


df['Memory'] = df['Memory'].astype(str).replace('\.0', '', regex=True)
df['Memory'] = df['Memory'].str.replace('GB', '')
df['Memory'] = df['Memory'].str.replace('TB', '000')
new = df['Memory'].str.split("+", n=1, expand=True)

df["first"] = new[0].str.strip()
df["second"] = new[1]

df["Layer1HDD"] = df["first"].apply(lambda x: 1 if "HDD" in x else 0)
df["Layer1SSD"] = df["first"].apply(lambda x: 1 if "SSD" in x else 0)
df["Layer1Hybrid"] = df["first"].apply(lambda x: 1 if "Hybrid" in x else 0)
df["Layer1Flash_Storage"] = df["first"].apply(lambda x: 1 if "Flash Storage" in x else 0)

df['first'] = df['first'].str.replace(r'\D', '', regex=True)

df["second"].fillna("0", inplace=True)

df["Layer2HDD"] = df["second"].apply(lambda x: 1 if "HDD" in x else 0)
df["Layer2SSD"] = df["second"].apply(lambda x: 1 if "SSD" in x else 0)
df["Layer2Hybrid"] = df["second"].apply(lambda x: 1 if "Hybrid" in x else 0)
df["Layer2Flash_Storage"] = df["second"].apply(lambda x: 1 if "Flash Storage" in x else 0)

df['second'] = df['second'].str.replace(r'\D', '', regex=True)

df["first"] = df["first"].astype(int)
df["second"] = df["second"].astype(int)

df["HDD"] = (df["first"] * df["Layer1HDD"] + df["second"] * df["Layer2HDD"])
df["SSD"] = (df["first"] * df["Layer1SSD"] + df["second"] * df["Layer2SSD"])
df["Hybrid"] = (df["first"] * df["Layer1Hybrid"] + df["second"] * df["Layer2Hybrid"])
df["Flash_Storage"] = (df["first"] * df["Layer1Flash_Storage"] + df["second"] * df["Layer2Flash_Storage"])

#Understand carefully


# In[233]:


df.head()


# In[234]:


df.drop(columns=['first', 'second','Layer1HDD', 'Layer1SSD', 'Layer1Hybrid', 'Layer1Flash_Storage', 'Layer2HDD', 'Layer2SSD', 'Layer2Hybrid', 'Layer2Flash_Storage'], inplace=True)


# In[235]:


df.head()


# In[236]:


df.sample(10)


# In[237]:


#df.drop(columns=df['Memory'],inplace=True)  already memory wala column hata diye h
df.head()


# In[238]:


df.drop(columns=['Hybrid','Flash_Storage'], inplace=True)
df.head()


# In[239]:


df['Gpu'].value_counts()


# In[240]:


df['Gpu brand']=df['Gpu'].apply(lambda x:x.split()[0])
df.head()


# In[241]:


df['Gpu brand'].value_counts()


# In[242]:


df=df[df['Gpu brand']!='ARM'] # ARM naam ka GPU ek hi hai tomodel pejyada affect nhi krega to isko chorr ke baaki sab chiz ko df bana le rhe
df


# In[243]:


df['Gpu brand'].value_counts()


# In[244]:


df.drop(columns=['Gpu'], inplace=True)
df.head()


# In[245]:


df.drop(columns=['Memory'], inplace=True)
df.head()


# In[246]:


df.drop(columns=['Inches', 'ScreenResolution', 'Cpu', 'Cpu Name'], inplace=True)
df.head()


# In[248]:


df['OpSys'].value_counts()


# In[251]:


sns.barplot(x=df['OpSys'], y=df['Price'])
plt.xticks(rotation='vertical')
plt.show()


# In[252]:


# combining windows 7, 10, 10S in windows
def cat_os(inp):
    if inp == 'Windows 10' or inp=='Windows 7' or inp=='Windows 10 S':
        return 'Windows'
    elif inp == 'macOS' or inp == 'Mac OS X':
        return 'Mac'
    else:
        return 'Others/No OS/Linus'


# In[253]:


df['OS']=df['OpSys'].apply(cat_os)
df.head()


# In[254]:


df.drop(columns=['OpSys'], inplace=True)
df.head()


# In[255]:


sns.barplot(x=df['OS'], y=df['Price'])
plt.xticks(rotation='vertical')
plt.show()


# In[256]:


sns.distplot(df['Weight'])


# In[257]:


sns.scatterplot(x=df['Weight'], y=df['Price'])


# In[259]:


sns.heatmap(df.select_dtypes(include=['int', 'float']).corr())


# In[260]:


df.dtypes


# In[261]:


sns.distplot(df['Price']) # is is very much skewwed so we use log with price


# In[262]:


sns.distplot(np.log(df['Price']))


# In[265]:


X = df.drop(columns=['Price'])
y=np.log(df['Price'])
X


# In[266]:


y


# In[295]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.15,random_state=2)


# In[268]:


X_train


# In[297]:


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error


# In[298]:


get_ipython().system('pip install xgboost')


# In[299]:


from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor,AdaBoostRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor


# In[301]:


#LINEAR REGRESSION
step1=ColumnTransformer(transformers=[
    ('col_tnf', OneHotEncoder(sparse_output=False, drop='first'),[0,1,7,10,11]) 
],remainder='passthrough')

step2=LinearRegression()

pipe=Pipeline([
    ('step1', step1),
    ('step2',step2)
])

pipe.fit(X_train, y_train)

y_pred=pipe.predict(X_test)

print('R2 score', r2_score(y_test,y_pred))
print('MAE', mean_absolute_error(y_test,y_pred))


# In[283]:


df.head()


# In[342]:


#XG BOOST
step1=ColumnTransformer(transformers=[
    ('col_tnf', OneHotEncoder(sparse_output=False, drop='first'),[0,1,7,10,11]) 
],remainder='passthrough')

step2=XGBRegressor(n_estimators=40, max_depth=5, learning_rate=0.6)

pipe=Pipeline([
    ('step1', step1),
    ('step2',step2)
])

pipe.fit(X_train, y_train)

y_pred=pipe.predict(X_test)

print('R2 score', r2_score(y_test,y_pred))
print('MAE', mean_absolute_error(y_test,y_pred))


# In[329]:


#RANDOM FOREST
step1=ColumnTransformer(transformers=[
    ('col_tnf', OneHotEncoder(sparse_output=False, drop='first'),[0,1,7,10,11]) 
],remainder='passthrough')

step2=RandomForestRegressor(n_estimators=350, 
                            random_state=3,
                            max_samples=0.5,
                            max_features=0.75,
                            max_depth=15)

pipe=Pipeline([
    ('step1', step1),
    ('step2',step2)
])

pipe.fit(X_train, y_train)

y_pred=pipe.predict(X_test)

print('R2 score', r2_score(y_test,y_pred))
print('MAE', mean_absolute_error(y_test,y_pred))


# In[343]:


### EXPORTING THE MODel
#import pickle


# In[351]:


import pickle

with open('pipe.pkl', 'wb') as f:
    pickle.dump(pipe, f)


# In[352]:


df


# In[ ]:




