import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.models.base_model import Classifier_base
import numpy as np
from scipy.special import softmax

class Simple(Classifier_base):
   
    n_cpf_candidates = 4  
    n_vtx_candidates = 1  

    
    classes = {
        "signal": ["label_signal"],       
        "background": ["label_background"] 
    }

    def __init__(self, config, hidden_dim = 100, **kwargs):
        super().__init__(config, **kwargs)
        self.num_classes = len(self.classes) 
        
        
        global_dim, cpf_dim, _, vtx_dim, _ = self.all_model_features_length()  

        
       
        input_dim = global_dim + (self.n_cpf_candidates * cpf_dim) + (self.n_vtx_candidates * vtx_dim)
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        
        self.output_layer = nn.Linear(hidden_dim, self.num_classes)
        self.bn = nn.BatchNorm1d(input_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, inpt):
        global_features, cpf_features, _, vtx_features = inpt[0], inpt[1], inpt[2], inpt[3]
        
        
        cpf_flat = cpf_features.view(cpf_features.size(0), -1)
        vtx_flat = vtx_features.view(vtx_features.size(0), -1)
        
        
        x = torch.cat((global_features, cpf_flat, vtx_flat), dim=1)
        
        x = self.bn(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        
        output = self.output_layer(x)
        return output

    def calculate_roc_list(self, predictions, truth):
        """
        Calculates standard performance curves (ROC) for separating your 
        B decay signal from background.
        """
        if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:
            predictions = softmax(predictions, axis=-1)

        signal_truth = (truth == 0)
        signal_prediction = predictions[:, 0] 

        
        no_veto = np.ones(signal_truth.shape, dtype=bool)

        labels = ["signal_vs_background"]
        discs = [signal_prediction]
        vetos = [no_veto]
        truths = [signal_truth]
        
        xlabels = ["signal"]
        ylabels = ["Background"]

        return discs, truths, vetos, labels, xlabels, ylabels