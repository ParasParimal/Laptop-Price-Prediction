import streamlit as st
import pickle
import numpy as np

#import the model
pipe=pickle.load(open('pipe.pkl','rb'))
df=pickle.load(open('df.pkl','rb'))


st.title("Laptop Predictor")


#Brand
company=st.selectbox('Brand',df['Company'].unique())

#type of laptop
type=st.selectbox('Type', df['TypeName'].unique())

#Ram
ram=st.selectbox('RAM(in GB)', [2,4,6,8,12,16,24,32,64])

#Weight
weight = st.number_input('weight of the Laptop in KG')

#touchscreen
touchscreen=st.selectbox('Touchscreen',['No','Yes'])

#IPS
ips=st.selectbox('IPS',['No','Yes']) 

#screen size
screen_size=st.number_input('Screen Size in cm')

#Resolution
resolution=st.selectbox('Screen resolution',['1920x1080','1366x768','1600x900','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'])

#CPU
cpu=st.selectbox('Brand',df['Cpu brand'].unique())

hdd=st.selectbox('HDD(in GB)',[0,128,256,512,1024,2048])

ssd=st.selectbox('SSD(in GB)',[0,128,256,512,1024])

Gpu = st.selectbox('GPU',df['Gpu brand'].unique())

os=st.selectbox('OS',df['OS'].unique())

if st.button('Predict Price'):
    ppi=None
    if touchscreen == 'Yes':
        touchsreen=1
    else:
        touchscreen=0
        
    if ips =='Yes':
        ips=1
    else:
        ips=0
     
    X_res= int(resolution.split('x')[0])
    Y_res= int(resolution.split('x')[1])
    ppi=((X_res**2)+(Y_res)**2)**0.5/screen_size
    query=np.array([company,type,ram,weight,touchscreen,ips,ppi,cpu,hdd,ssd,Gpu,os])
    
    
    query=query.reshape(1,12)
    st.title(np.exp(pipe.predict(query)))
