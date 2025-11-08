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

def get_data(Data_path,mode):
    Data_path = os.path.join(Data_path,mode)
    Dataset=[]
    for class_file in os.listdir(Data_path):
        for image_path in os.listdir(os.path.join(Data_path,class_file)):
            Dataset.append({"image_path":os.path.join(Data_path,class_file,image_path),"image":os.path.join(Data_path,class_file,image_path),"label":1 if class_file=="nevus" else 0})
    return Dataset

def get_data_test(Dataset_path):

    # def natural_sort_key(key):
    #     """Generate a sorting key that handles numbers naturally."""
    #     return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', key)]

    # # Get the list of files in the specified directory (ignore subdirectories and hidden files)
    # entries = [f for f in os.listdir(Dataset_path) if os.path.isfile(os.path.join(Dataset_path, f)) and not f.startswith('.')]

    # # Sort the list using the natural_sort_key
    # sorted_entries = sorted(entries, key=natural_sort_key)

    # print(sorted_entries)

    # Build the test dataset list
    test_Dataset = []
    for image_file in sorted(os.listdir(Dataset_path)):
        image_path = os.path.join(Dataset_path, image_file)
        test_Dataset.append({"image": image_path, 'image_path':image_path})
    return test_Dataset

def get_loader(Data_path,transforms=transforms,mode = 'train',shuffle=True,batch_size=8,seed=42):
    set_seed(seed)
    data=get_data(Data_path,mode)
    Data_set=Dataset(data,transforms)
    Data_loader=DataLoader(Data_set,batch_size=batch_size,shuffle=shuffle)
    return Data_loader

def get_loader_test(Data_path,transforms=transforms,mode = 'val',shuffle=False,batch_size=32,seed=42):
    set_seed(seed)
    test_data=get_data_test(Data_path)
    Data_set_test=Dataset(test_data,transforms)
    Data_loader_test=DataLoader(Data_set_test,batch_size=batch_size,shuffle=shuffle)
    return Data_loader_test