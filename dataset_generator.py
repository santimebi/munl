from sklearn import datasets
import numpy as np
import os
import pickle
import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def data_loader(path, dtype='train'):
    ''' 
    load data from a path

    path: where data is 
    
    '''

    x_name = 'X_'+dtype
    y_name = 'y_'+dtype

    with open(os.path.join(path,x_name+'.pickle'), 'rb') as f:  
        X = pickle.load(f)
    with open(os.path.join(path,y_name+'.pickle'), 'rb') as f:  
        Y = pickle.load(f)

    return X,Y

def moons(n_samples):
  X, y =  datasets.make_moons(n_samples=n_samples, noise=0.05)
  return X,y,'moons_dataset'

def yin_yang(n_samples):
    """
     Returns the yin-yang dataset.
    """

    r_max = 1
    r = np.random.uniform(low=0, high=r_max**2, size=n_samples)
    theta = np.random.uniform(low=0, high=1, size=n_samples) * 2 * np.pi
    x = np.sqrt(r) * np.cos(theta)
    y = np.sqrt(r) * np.sin(theta)
    X = np.dstack([x, y])[0]
    y = np.empty((len(X),))

    # Upper circle
    center_x_u = 0
    center_y_u = 0.5
    radius_u = 0.5

    # Upper circle
    center_x_l = 0
    center_y_l = -0.5
    radius_l = 0.5

    i = 0
    for xi, yi in X:
        if ((xi > 0) & ((xi - center_x_u)**2 + (yi - center_y_u)**2 >= radius_u**2)) or ((xi < 0) & ((xi - center_x_l)**2 + (yi - center_y_l)**2 < radius_l**2)):
            y[i] = 1
        else:
            y[i] = 0

        if (xi - 0)**2 + (yi - 0.5)**2 < 0.15**2:
            y[i] = 1

        if (xi - 0)**2 + (yi - (-0.5))**2 < 0.15**2:
            y[i] = 0

        i += 1

    return X, y, 'yinyang_dataset'

def two_spirals(n_samples, noise=.5):
    """
     Returns the two spirals dataset.
    """
    n = np.sqrt(np.random.rand(n_samples,1)) * 780 * (2*np.pi)/360
    d1x = -np.cos(n)*n + np.random.rand(n_samples,1) * noise
    d1y = np.sin(n)*n + np.random.rand(n_samples,1) * noise
    return (np.vstack((np.hstack((d1x,d1y)),np.hstack((-d1x,-d1y)))),
            np.hstack((np.zeros(n_samples),np.ones(n_samples))))

if __name__ == "__main__":

    datapoints = 1000
    params={}
    params['data_points']=datapoints
    params['others']='r1=0,r2=0.8 with noise 0.8'

    
    X,y = two_spirals(datapoints,noise = 0.8)
    #X,y,dataset_name=dt.yin_yang(10000)
    #X,y,dataset_name=dt.moons(10000)
    
    test_size = 0.3
    X_train, X_test, y_train, y_test = train_test_split(X, y.astype(int), test_size=test_size, random_state=42)
    scaler = StandardScaler(copy=True)
    scaler.fit(X_train)
    X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)
    
    val_size = 0.20
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train.astype(int), test_size=val_size, random_state=42)  

    x = datetime.datetime.now()
    data_id = '05122400'#x.strftime("%d%m%y%S")
    path = 'data/spirals/'+data_id

    os.makedirs(path)

    with open(os.path.join(path,'params.pickle'), 'wb') as f:  
        pickle.dump(params, f)
    with open(os.path.join(path,'X_train.pickle'), 'wb') as f:  
        pickle.dump(X_train, f)
    with open(os.path.join(path,'y_train.pickle'), 'wb') as f:  
        pickle.dump(y_train, f)
    with open(os.path.join(path,'X_val.pickle'), 'wb') as f:  
        pickle.dump(X_val, f)
    with open(os.path.join(path,'y_val.pickle'), 'wb') as f:  
        pickle.dump(y_val, f)
    with open(os.path.join(path,'X_test.pickle'), 'wb') as f:  
        pickle.dump(X_test, f)
    with open(os.path.join(path,'y_test.pickle'), 'wb') as f:  
        pickle.dump(y_test, f)