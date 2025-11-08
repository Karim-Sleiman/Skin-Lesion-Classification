from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import torch, random, numpy as np, monai
from sklearn.metrics import cohen_kappa_score



def evaluate(labels, preds):
  accuracy = accuracy_score(labels, preds)
  f1 = f1_score(labels, preds, average=None, labels=[0,1], zero_division=0)    
  cm = confusion_matrix(labels, preds)  
  return accuracy, f1, cm

def evaluate_mc(preds,labels):
  accuracy = accuracy_score(labels,preds)
  f1 = f1_score(labels,preds, average=None, labels=[0,1,2], zero_division=0)    
  cm = confusion_matrix(labels,preds)
  kappa = cohen_kappa_score(labels, preds, weights=None)  
  return accuracy, f1, cm,kappa


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    monai.utils.set_determinism(seed=seed)