import torch
import tqdm
from monai.networks.utils import one_hot
import matplotlib.pyplot as plt
from torch.nn.functional import softmax
import seaborn as sns
from utils import evaluate_mc, set_seed

class Engine:
    def __init__(self, model, loss, optimizer, train_loader, val_loader,test_loader, schedular, schedular_step="epoch",device=None):
        self.device=device
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model= model.to(self.device)
        self.optimizer= optimizer
        self.loss=loss.to(self.device)
        self.val_loader=val_loader
        self.train_loader=train_loader
        self.schedular=schedular
        self.schedular_step=schedular_step
        self.test_loader=test_loader
    def train(self,start_epoch=0, epochs=1, results=None,  verbosity = True):
        results = {
        "best_epoch":-1,
        "train": {"loss":[],"accuracy":[],"f1score":[],"conf_matrix":[],"kappa":[]},
        "val": {"loss":[],"accuracy":[],"f1score":[],"conf_matrix":[],"kappa":[]}
        }
        best_accuracy = 0
        best_kappa=0
        for epoch in range(start_epoch,epochs):
            print(f"================== Epoch {epoch} / {epochs} ==================")
            epoch_loss, accuracy, f1, kappa = 0, 0, 0,0
            all_labels = []
            all_preds = []
            self.model.train()
            for i, batch in enumerate(tqdm.tqdm(self.train_loader)):
                images=batch["image"].to(self.device)
                labels=batch["label"].to(self.device)
                preds=self.model(images)
                preds=softmax(preds,dim=1)
                loss=self.loss(preds,one_hot(labels,3))
                preds = torch.argmax(preds, 1).detach().cpu().numpy()
                labels = labels.cpu().numpy()
                all_labels.extend(labels)
                all_preds.extend(preds)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
                if self.schedular is not None and self.schedular_step=='batch':
                    self.schedular.step()
            epoch_loss /= len(self.train_loader)
            accuracy, f1, cm, kappa = evaluate_mc(all_preds,all_labels)
            val_loss, val_accuracy, val_f1, val_cm ,val_kappa= self.test()
            if val_kappa > best_kappa:
                best_kappa = val_kappa
                results["best_epoch"] = epoch + 1
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_kappa': best_kappa,
                    'results': results
                    }, f"best_checkpoint_mc{epoch+1}.pth")
            print(f"\nTraining: Loss = {epoch_loss:.4f}, Accuracy = {accuracy:.4f}, F1 Score = {sum(f1)/len(f1):.4f} : {f1}, Kappa = {kappa:.4f},")
            print(f"Validation: Loss = {val_loss:.4f}, Accuracy = {val_accuracy:.4f}, F1 Score = {sum(val_f1)/len(val_f1):.4f} : {val_f1},kappa = {val_kappa:.4f},")



            if verbosity:
                plt.figure(figsize=(7, 3))
                plt.subplot(1,2,1)
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
                plt.xlabel('Predicted Labels')
                plt.ylabel('True Labels')
                plt.title('Training Confusion Matrix')
                plt.subplot(1,2,2)
                sns.heatmap(val_cm, annot=True, fmt="d", cmap="Blues", cbar=False)
                plt.xlabel('Predicted Labels')
                plt.ylabel('True Labels')
                plt.title('Validation Confusion Matrix')
                plt.show()
            results['train']['loss'].append(epoch_loss)
            results['train']['accuracy'].append(accuracy)
            results['train']['f1score'].append(f1)
            results['train']['conf_matrix'].append(cm)
            results['train']['kappa'].append(kappa)
            results['val']['loss'].append(val_loss)
            results['val']['accuracy'].append(val_accuracy)
            results['val']['f1score'].append(val_f1)
            results['val']['conf_matrix'].append(val_cm)
            results['val']['kappa'].append(val_kappa)

            if self.schedular is not None and self.schedular_step=='epoch':
                self.schedular.step()
            print(f"==============================================================")
        return results
    @torch.no_grad    
    def test(self, data_loader=None):
        if data_loader==None:
            data_loader=self.val_loader
        self.model.eval()
        loss, accuracy, f1, kappa = 0, 0, 0,0
        all_labels = []
        all_preds = []
        for i, batch in enumerate(tqdm.tqdm(self.val_loader)):
            images=batch["image"].to(self.device)
            labels=batch["label"].to(self.device)
            preds=self.model(images)
            preds=softmax(preds,dim=1)
            loss+=self.loss(preds,one_hot(labels,3))
            preds = torch.argmax(preds, 1).detach().cpu().numpy()
            labels = labels.cpu().numpy()
            all_labels.extend(labels)
            all_preds.extend(preds)
        loss/=len(self.val_loader)
        accuracy, f1, cm ,kappa= evaluate_mc( all_preds,all_labels)
        return loss, accuracy, f1, cm, kappa

    @torch.no_grad()
    def inference(self, data_loader=None):
        if data_loader is None:
            data_loader = self.test_loader

        self.model.eval()  # Set model to evaluation mode
        all_preds = []  # To store probabilities
        all_preds_argmaxed = []  # To store class indices

        for i, batch in enumerate(tqdm.tqdm(data_loader)):
            images = batch["image"].to(self.device) 
            preds = self.model(images)  
            preds_probabilities = softmax(preds, dim=1)  
            all_preds.append(preds_probabilities.cpu())  
            preds_classes = torch.argmax(preds_probabilities, dim=1).cpu() 
            all_preds_argmaxed.append(preds_classes) 
            if i==2:
              break
        all_preds = torch.cat(all_preds, dim=0)  
        all_preds_argmaxed = torch.cat(all_preds_argmaxed, dim=0) 
        
        return all_preds, all_preds_argmaxed




        


        