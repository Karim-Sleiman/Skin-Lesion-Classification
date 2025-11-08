import os
import numpy as np
import torch
import monai
from monai.data import Dataset, DataLoader
import random
from Conventional.Preprocessing import transforms
from monai.data import pad_list_data_collate

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    monai.utils.set_determinism(seed=seed)
import os

def get_data(Data_path, mode):
    Data_path = os.path.join(Data_path, mode)  
    Dataset = []  
    for class_file in os.listdir(Data_path): 
        class_path = os.path.join(Data_path, class_file)
        if not os.path.isdir(class_path):  
            continue       
        for image_path in os.listdir(class_path):  
            full_image_path = os.path.join(class_path, image_path)
            if not os.path.isfile(full_image_path):  
                continue
            if class_file == "mel":
                label = 0
            elif class_file == "bcc":
                label = 1
            elif class_file == "scc":
                label = 2
            Dataset.append({
                "image_path": full_image_path,
                "image": full_image_path,
                "label": label
            })
    return Dataset

def get_data_test(Dataset_path):
    test_Dataset=[]
    for image_file in os.listdir(Dataset_path):
      image_path=os.path.join(Dataset_path,image_file)
      test_Dataset.append({"image":image_path})
    return test_Dataset

def get_loader(Data_path,transforms=transforms,mode = 'train',shuffle=True,batch_size=8,seed=42):
    set_seed(seed)
    data=get_data(Data_path,mode)
    Data_set=Dataset(data,transforms)
    Data_loader=DataLoader(Data_set,batch_size=batch_size,shuffle=shuffle)
    return Data_loader

def get_loader_test(Data_path,transforms=transforms,mode = 'train',shuffle=True,batch_size=8,seed=42):
    set_seed(seed)
    test_data=get_data_test(Data_path)
    Data_set_test=Dataset(test_data,transforms)
    Data_loader_test=DataLoader(Data_set_test,batch_size=batch_size,shuffle=shuffle)
    return Data_loader_test