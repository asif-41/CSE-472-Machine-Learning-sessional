import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D
from keras.optimizers import Adam

import cv2

import pickle

import os
import time
import math

import json
# !pip install --upgrade google-api-python-client google-auth-httplib2 google-auth-oauthlib

import io
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

csv_files_train = ['Numta/training-a.csv', 'Numta/training-b.csv', 'Numta/training-c.csv']
csv_files_test = ['Numta/training-d.csv']

bangla_train_paths = []
bangla_train_labels = []

for csv_file in csv_files_train:
  df = pd.read_csv(csv_file)
  fl_name = df[:]['filename'].to_numpy()
  lbl = df[:]['digit'].to_numpy()

  bangla_train_paths.extend([ csv_file.split('.')[0] + '/' + f for f in fl_name ])
  bangla_train_labels.extend(lbl)


bangla_test_paths = []
bangla_test_labels = []

df = pd.read_csv(csv_files_test[0])
fl_name = df[:]['filename'].to_numpy()
lbl = df[:]['digit'].to_numpy()

bangla_test_paths.extend([ csv_files_test[0].split('.')[0] + '/' + f for f in fl_name ])
bangla_test_labels.extend(lbl)


print('train: ', len(bangla_train_paths))
print('train: ', len(bangla_train_labels))
print('test: ', len(bangla_test_paths))
print('test: ', len(bangla_test_labels))

data_read_time = time.time()

bangla_images_train = []
bangla_images_test = []

for p in bangla_train_paths: 
  img = np.array(cv2.imread(p))
  if img.shape != (180,180,3): continue
  bangla_images_train.append(cv2.resize(img, 
                                  (28,28), 
                                  interpolation = cv2.INTER_AREA))

for p in bangla_test_paths:
  img = np.array(cv2.imread(p))
  if img.shape != (180,180,3): continue
  bangla_images_test.append(cv2.resize(img, 
                                  (28,28), 
                                  interpolation = cv2.INTER_AREA))

bangla_images_train = np.array(bangla_images_train)
bangla_images_test = np.array(bangla_images_test)
bangla_train_labels = np.array(bangla_train_labels)
bangla_test_labels = np.array(bangla_test_labels)

print('bangla data read time: ', time.time() - data_read_time)
print('train:', bangla_images_train.shape, 'test:', bangla_images_test.shape)

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

eng_image_preprocess_time = time.time()

IMG_SIZE = 28
x_train = tf.keras.utils.normalize(x_train, axis=1)
x_train = np.where(x_train>0.15, 1, 0)              #   comment

x_test = tf.keras.utils.normalize(x_test, axis=1)
x_test = np.where(x_test>0.15, 1, 0)                #   comment

x_trainr =  np.array(x_train).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
x_testr = np.array(x_test).reshape(-1, IMG_SIZE, IMG_SIZE, 1)

print(x_trainr.shape)
print(x_testr.shape)
print('english image preprocess time: ', time.time() - eng_image_preprocess_time)


from abc import ABC, abstractmethod

class Layer(ABC):
  @abstractmethod
  def __init__(self, param_dic):
    pass

  @abstractmethod
  def __str__(self):
    pass

  @abstractmethod
  def forward(self, param_dic):
    pass

  @abstractmethod
  def backward(self, param_dic):
    pass

  @abstractmethod
  def update_lr_parameters(self, param_dic):
    pass

  @abstractmethod
  def save_lr_paramteres(self):
    pass

  @abstractmethod
  def set_lr_parameters(self):
    pass

  class Relu_Activation_Layer(Layer):
    def __init__(self, param_dic):
      self.param_dic = param_dic

    def __str__(self):
      return 'Relu Activation Layer:\n\t' + str(self.param_dic)

    def forward(self, param_dic):
      pass

    def backward(self, param_dic):
      pass

    def update_lr_parameters(self, param_dic):
      pass

    def save_lr_paramteres(self):
      pass

    def set_lr_parameters(self):
      pass

  class Softmax_Activation_Layer(Layer):
    def __init__(self, param_dic):
      self.param_dic = param_dic

    def __str__(self):
      return 'Softmax Activation Layer:\n\t' + str(self.param_dic)

    def forward(self, param_dic):
      pass

    def backward(self, param_dic):
      pass

    def update_lr_parameters(self, param_dic):
      pass

    def save_lr_paramteres(self):
      pass

    def set_lr_parameters(self):
      pass


class Maxpool_Layer(Layer):
  def __init__(self, param_dic):
    self.param_dic = param_dic

  def __str__(self):
    return 'Maxpool Layer:\n\t' + str(self.param_dic)

  def forward(self, param_dic):
    pass

  def backward(self, param_dic):
    pass

  def update_lr_parameters(self, param_dic):
    pass

  def save_lr_paramteres(self):
    pass

  def set_lr_parameters(self):
    pass

class Flattening_Layer(Layer):
  def __init__(self, param_dic):
    self.param_dic = param_dic

  def __str__(self):
    return 'Flattening Layer:\n\t' + str(self.param_dic)

  def forward(self, param_dic):
    pass

  def backward(self, param_dic):
    pass

  def update_lr_parameters(self, param_dic):
    pass

  def save_lr_paramteres(self):
    pass

  def set_lr_parameters(self):
    pass

  class Dense_Layer(Layer):
    def __init__(self, param_dic):
      self.param_dic = param_dic

    def __str__(self):
      return 'Dense Layer:\n\t' + str(self.param_dic)

    def forward(self, param_dic):
      pass

    def backward(self, param_dic):
      pass

    def update_lr_parameters(self, param_dic):
      pass

    def save_lr_paramteres(self):
      pass

    def set_lr_parameters(self):
      pass

class Conv_Layer(Layer):
  def __init__(self, param_dic):
    self.param_dic = param_dic
    self.filter_num = param_dic['filter_num']
    self.filter_shape = param_dic['filter_shape']
    self.stride = param_dic['stride']
    self.padding = param_dic['padding']

    self.weights = []
    self.bias = []
    self.saved_weights = []
    self.saved_bias = []
    
    self.input_data = []
    self.data_padded = []
    
    self.set_lr_parameters(renew=True)



  def __str__(self):
    st = 'Convolution Layer:\n\t' + str(self.param_dic) + '\n'
    st += 'shape weight, bias: ' + str(self.weights.shape) + ' ' + str(self.bias.shape) + '\n'
    st += 'weights: ' + str(self.weights) + '\n'
    st += 'bias: ' + str(self.bias) + '\n'
    st += 'saved_weights: ' + str(self.saved_weights) + '\n'
    st += 'saved_bias: ' + str(self.saved_bias) + '\n'
    st += 'data_padded: ' + str(self.data_padded) + '\n'
    return st




  def forward(self, param_dic):
    self.input_data = param_dic['input_data']
    self.data_padded = np.pad(self.input_data, ((0,0),(0,0),
                                                (self.padding,self.padding),(self.padding,self.padding)), 
                                                'constant', constant_values=(3))
    padded_shape = self.data_padded.shape
    
    (output_dim_y, output_dim_x) = (math.floor((padded_shape[2]-self.filter_shape[1])/self.stride[0] + 1), 
                                    math.floor((padded_shape[3]-self.filter_shape[2])/self.stride[1] + 1) )
    # print(padded_shape)
    # print(self.filter_shape)
    # print(self.stride)
    # print((output_dim_y, output_dim_x))

    tmp = []    
    for i in range(output_dim_y):
      for j in range(output_dim_x):
        r = i * self.stride[0]
        c = j * self.stride[1]
        tmp.append(self.data_padded[:, :, r:r+self.filter_shape[1], c:c+self.filter_shape[2]].flatten())

    tmp = np.array(tmp)
    tmp = np.reshape(tmp, (padded_shape[0]*output_dim_x*output_dim_y, 
                          self.filter_shape[0]*self.filter_shape[1]*self.filter_shape[2]))
    # print(tmp.shape)
    kk = np.array(np.reshape(np.array(self.weights).flatten(), 
                            (self.filter_num, self.filter_shape[0]*self.filter_shape[1]*self.filter_shape[2])), 
                            dtype='float32').T
    # print(kk.shape)
                            
    tmp = np.reshape(np.dot(tmp, kk).flatten(), (padded_shape[0], self.filter_num, output_dim_y, output_dim_x))
    # print(ret.shape)

    tmp = tmp + np.reshape(self.bias, (self.filter_num, 1,1))    
    return tmp


  def backward(self, param_dic):
    pass

  def update_lr_parameters(self, param_dic):
    pass




  def save_lr_paramteres(self):
    self.saved_weights = np.copy(self.weights)
    self.saved_bias = np.copy(self.bias)

  def set_lr_parameters(self, renew):
    if renew == True or self.saved_weights == [] or self.saved_bias == []:
      self.bias = np.zeros(self.filter_num)
      self.weights = np.random.randn(self.filter_num, self.filter_shape[0], self.filter_shape[1], self.filter_shape[2]) * math.sqrt(2 / (self.filter_shape[0] * self.filter_shape[1]))
      # print(self.bias.shape, self.weights.shape)
    else: 
      self.weights = self.saved_weights
      self.bias = self.saved_bias

class Model:
  def __init__(self, param_dic):
    self.param_dic = param_dic
    self.layers = []
    self.intermediate_data = []

  def __str__(self):
    st = 'Model:\n\t' + str(self.param_dic) + '\n'
    for layer in self.layers:
      st += str(layer)
    return st

  def add(self, a_layer):
    self.layers.append(a_layer)

  def summary(self):
    print('Layer count: ', len(self.layers))
    for layer in self.layers:
      print(layer)
      print('\n')



  def train(self, train_data, train_label, learning_rate):    
    self.intermediate_data = train_data
    for layer in self.layers:
      self.intermediate_data = layer.forward({'input_data': self.intermediate_data})
    
    # del_op = 
    # for i in range(self.layers-1, -1, -1):
    #   layer = self.layers[i]
    #   del_op = layer.backward({'del_next': del_op, 'learning_rate': learning_rate})

  def predict(self, test_data):
    # intermediate_data = test_data
    # for layer in self.layers:
    #   intermediate_data = layer.forward({'input_data': intermediate_data})
    
    # return intermediate_data
    pass




  def save_model(self):
    for layer in self.layers:
      layer.save_lr_paramteres()
    pass
  
  def set_model(self):
    # for layer in self.layers:
    #   layer.set_lr_parameters()
    pass
model = Model({})

model.add(Conv_Layer({'filter_num': 6, 'filter_shape': (3,3,3), 'stride': (1,1), 'padding': 2}))
# print(model) 

# x_trainr = np.moveaxis(np.array(x_train).reshape(-1, 28, 28, 1),-1, 1)
# x_testr = np.moveaxis(np.array(x_testr).reshape(-1, 28, 28, 1),-1, 1)

# print(x_trainr.shape)
# print(x_testr.shape)

conv_time = time.time()

model.train(np.moveaxis(bangla_images_train, -1, 1), bangla_train_labels, learning_rate=0.001)
# model.train(x_trainr[:, :, :, :], y_train[:], learning_rate=0.001)
# model.train(x_trainr[:3, :, 10:17, 10:15], y_train[:3], learning_rate=0.001)    #  (3, (5,4), 6)
# # loop time: full 786, (60000, 32, 32), (15,15) each, (60000, 15, 15, 6) after 
# # boss time: 4.11s
# bangla all time: 

print(model.intermediate_data.shape)
# print(model.intermediate_data)
# # for y in model.layers[0].data_padded:
# #   for x in y:
# #     print(x)
# #   print('\n')
print(time.time() - conv_time)
